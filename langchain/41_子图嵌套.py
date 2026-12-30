from typing import Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain.tools import tool


# =============== 一、 准备父子的State ===============
# 父State
class IntentState(MessagesState):
    intent: str


# 子State
class WeatherState(MessagesState):
    val: str


# =============== 二、 定义Subgraph===============


# 1.工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    weather_data = {"北京": "晴 25度", "上海": "多云 28度", "杭州": "阴 22度"}
    return weather_data.get(city, f"未找到{city}的天气信息")


# 2. 模型
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")
# 子图可以使用不同的模型
model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
)
# 3. 使用langchain的create_agent来创建子图，用langgraph也可以
from langchain.agents import create_agent

weather_agent = create_agent(
    model=model,
    tools=[get_weather],
    state_schema=WeatherState,
)
# ===============父图: 初始化chat模型===============
# import os
# from dotenv import load_dotenv

# load_dotenv()
# api_key = os.getenv("DASHSCOPE_API_KEY")
# base_url = os.getenv("ALI_BASE_URL")

llm = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
)


# ===============Step 4: 定义Node===============
def intent_node(state: IntentState):
    intent = llm.invoke(f"""
    根据用户的请求判断用户意图，可选意图：weather、translate或chat。
    user_query: {state["messages"][-1].content}
    """)
    return {"intent": intent.text}


def translate_node(state: IntentState):
    result = llm.invoke(f"""
    按照用户要求翻译，只输出翻译结果，不要任何解释。
    user_query:{state["messages"][-1].content}
    """)
    return {"messages": [result]}


def chat_node(state: IntentState):
    result = llm.invoke(state["messages"])
    return {"messages": [result]}


def intent_router(state: IntentState) -> Literal["weather", "translate", "chat"]:
    """根据意图路由到不同处理器"""
    return state["intent"]


# ===============Step 5: 创建Graph===============
builder = StateGraph(IntentState)
builder.add_node("intent", intent_node)
builder.add_node("weather", weather_agent) # 子图作为节点嵌入
builder.add_node("chat", chat_node)
builder.add_node("translate", translate_node)

builder.add_edge(START, "intent")
builder.add_conditional_edges("intent", intent_router)
builder.add_edge("weather", END)
builder.add_edge("chat", END)
builder.add_edge("translate", END)

routing_graph = builder.compile()

for q in ["今天北京天气如何？", "倍儿爽用英文怎么说", "你好"]:
    r = routing_graph.invoke({"messages": [HumanMessage(content=q)]})
    print(f"'{q}' -> intent={r['intent']} -> {r['messages'][-1].content}")
