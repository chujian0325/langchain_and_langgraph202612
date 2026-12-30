from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

# ================Agentic RAG===================
# ==================================1.准备文档 ==================================
from langchain_text_splitters import MarkdownHeaderTextSplitter

with open("./resources/评估.md", "r", encoding="utf-8") as f:
    doc = f.read()
# 切分依据，这里是按照三级标题
headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

# 创建切分器
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on,
    strip_headers=False,  # 在正文中是否去除标题，False，不去除
)

# 切分文档, 返回的是 list[Document]
docs = markdown_splitter.split_text(doc)
# 遍历文档，为每个文档设置id，方便后续使用，不添加也行，会自动生成id
for i, doc in enumerate(docs, start=1):  # start=1，从1开始，默认从0开始
    doc.id = f"doc_{i}"
# ==================================2.准备知识库 ==================================
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

# 1.初始化向量模型
ollama_embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b",  # 性价比高的模型
    dimensions=1024,  # 可选：减少维度以节省存储
)

# 2.初始化向量数据库
vector_store = InMemoryVectorStore(embedding=ollama_embeddings)

# 保存文档到向量数据库
ids = vector_store.add_documents(docs)
# 1.加载环境变量
from dotenv import load_dotenv

load_dotenv()
import os

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")


# 2. 初始化模型

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)


# 3.定义工具
@tool
def retrieve_docs(query: str):
    """检索知识库，获取与用户提问相关的知识片段"""

    # 1.根据问题检索知识片段
    documents = vector_store.similarity_search(query)

    # 2.拼接知识片段
    context = "\n".join([doc.page_content for doc in documents])

    return context


# 4.定义Agent，绑定model和Tool
agent = create_agent(
    model,
    tools=[retrieve_docs],
    system_prompt="你是一个教资考试专家，回答与教资相关问题时，必须调用工具检索文档，根据文档回答用户的问题，不能自己编造答案。答案要简短，直接引用原文。",
)

# 测试
from langchain_core.messages import HumanMessage

response = agent.invoke(
    {"messages": [HumanMessage("论语中教育的目的是什么？")]} # 查询重写
)
# 第二次调用的时候，不会执行工具
response = agent.invoke(
    {"messages": [HumanMessage("你好，你是谁")]} # 查询重写
)
for message in response['messages']:
    message.pretty_print()