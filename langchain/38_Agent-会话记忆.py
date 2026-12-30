from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph, MessagesState
from dotenv import load_dotenv

# =================1.先初始化一个模型================

import os

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")

llm = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
)


# ===============2.定义Node，实现LLM调用===============
def call_llm(state: MessagesState):
    # 调用llm，得到结果
    response = llm.invoke(state["messages"])
    # 更新state
    return {"messages": [response]}


# =================3.创建Graph===============
builder = StateGraph(MessagesState)
builder.add_node("llm", call_llm)

builder.add_edge(START, "llm")
builder.add_edge("llm", END)
graph = builder.compile(checkpointer=InMemorySaver())

# ================4.调用Graph===================
config = {"configurable": {"thread_id": "1"}}

result = graph.invoke({"messages": [HumanMessage(content="你好，我是孙悟空")]}, config)
print(result)
result2 = graph.invoke({"messages": [HumanMessage(content="记得我是谁吗?")]}, config)
print(result2)
