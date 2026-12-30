"""
2-Step架构非常简单，就是严格遵循RAG流程：
把RAG的流程固化为两步：
1. Retrieve：检索知识库，返回知识片段
2. Generate：增强生成，基于知识片段增强Prompt和用户问题，调用模型生成答案
简单来说：就是每次发送请求给LLM之前，都修改提示词，拼接检索到的知识片段。
# 在LangChain中，提供了一个@dynamic_prompt装饰器，用来实现动态修改提示词。
"""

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

# ==================================3.2-Step模式 ==================================


from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()
import os

api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")

# 2. 初始化模型
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)


# 定义动态提示词中间件
@dynamic_prompt
def rag_prompt(request: ModelRequest):
    # 1.拿到用户问题，也就是消息列表中的最后一条消息
    print("================User Message================")
    user_input = request.state["messages"][-1].text
    print(user_input, "\n")

    # 2.检索知识片段, list[Document], 拼接为字符串
    docs = vector_store.similarity_search(user_input, k=2)
    context = "\n\n".join(doc.page_content for doc in docs)
    print("=============== Context ====================")
    print(context, "\n")

    # 3.拼接新系统提示词
    return f"""
    你是一个教资考试专家，你根据上下文回答用户问题，不能自己编造答案。答案要简短，直接引用原文。
    Context: {context}
    """


from langchain.agents import create_agent

# 2.定义Agent
agent = create_agent(
    model,
    middleware=[rag_prompt],
)
# ==================================4. 测试 ==================================

from langchain.messages import HumanMessage

# 测试
response = agent.invoke({"messages": [HumanMessage("论语中教育的目的是什么？")]})
print("==============AI Message================")
print(response["messages"][-1].text)
