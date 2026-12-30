# 记录Agent消息的场景非常常见，所以LangGraph中还提供了一个默认的State，专门用来记录消息历史，叫做MessageState：
# 如果只是为了记录消息历史，我们可以直接用MessageState：

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model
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
graph = builder.compile()

# ================4.调用Graph===================
messages = [
    SystemMessage(content="你扮演火箭队的武藏，以她的口吻回答问题"),
    HumanMessage(content="你是谁？"),
]
result = graph.invoke({"messages": messages})
print(result)
