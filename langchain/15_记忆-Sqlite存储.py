"""
pip3.15 install langgraph-checkpoint-sqlite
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

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# 初始化checkpointer，存储在checkpoint.db文件中
checkpointer = SqliteSaver(sqlite3.connect("checkpoint.db", check_same_thread=False))
# 自动建表
checkpointer.setup()

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer, # 指定checkpointer
)


# 5. 调用Agent，要能查询记忆，必须携带thread_id，作为会话标识
from langchain.messages import HumanMessage

# 设定thread_id，作为会话标识
config = {"configurable": {"thread_id": "thread_2"}}

response = agent.invoke(
    {
        "messages": [
            # HumanMessage(content="你好，我是孙悟空"),
            HumanMessage(content="我平常做哪些事"),
        ]
    },
    config,  # 调用时添加thread_id，区分不同会话
)

print(response["messages"][-1].content)
