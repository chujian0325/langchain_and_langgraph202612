"""
安装依赖
pip3.15 install langgraph-checkpoint-postgres "psycopg[binary,pool]"
"""


# 1.加载环境变量
from dotenv import load_dotenv
import os

load_dotenv()  # 读取同目录 .env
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
# 3. 定义工具

# 4. 创建Agent，绑定model和tools，并指定Checkpointer
from langchain.agents import create_agent

# langchain提供的checkpointer的默认实现，基于内存存储
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=InMemorySaver(),  # 创建智能体时指定checkpointer，LangChain会自动帮我们管理历史会话记忆
)


# 5. 调用Agent，要能查询记忆，必须携带thread_id，作为会话标识
from langchain.messages import HumanMessage

# 设定thread_id，作为会话标识
config = {"configurable": {"thread_id": "thread_1"}}

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="12个苹果，分给4个人，每个人分几个"),
        ]
    },
    config,  # 调用时添加thread_id，区分不同会话
)

print(response["messages"][-1].content)
