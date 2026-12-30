import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 输入阿里云的sk
_set_env("OPENAI_API_KEY")

from langchain_openai import ChatOpenAI


# 定义3个计算工具
def multiply(a: int, b: int) -> int:
    """将a和b相乘
    参数：
        a: int 第一个数
        b: int 第二个数
    返回：int a和b的乘积
    """
    return a * b


def add(a: int, b: int) -> int:
    """将a和b相加。
    参数:
        a:第一个整数
        b:第二个整数
    """
    return a + b


def divide(a: int, b: int) -> float:
    """将a除以b。
    参数:
        a:第一个整数
        b:第二个整数
    """
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)
# 绑定工具给大模型
llm_with_tools = llm.bind_tools(tools)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage


# 系统消息
sys_msg = SystemMessage(content="你是一个负责对一组输入执行算术运算的助手。")


# 应该在其上中断的无操作节点
def human_feedback(state: MessagesState):
    pass


# 助手节点
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


# 图
builder = StateGraph(MessagesState)

# 定义节点:这些节点执行工作
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_node("human_feedback", human_feedback)

# 定义边:这些边决定控制流
builder.add_edge(START, "human_feedback")
builder.add_edge("human_feedback", "assistant")
builder.add_conditional_edges(
    "assistant",
    # 如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具
    # 如果来自助手的最新消息(结果)不是工具调用->tools_condition 路由到END
    tools_condition,
)

builder.add_edge("tools", "human_feedback")

memory = MemorySaver()

graph = builder.compile(interrupt_before=["human_feedback"], checkpointer=memory)

# 我们将从用户那里获得反馈。
# 我们使用`.update_state`来更新图的状态，并使用我们得到的人工响应，就像以前一样。
# 我们使用 `as_node="humanfeedback"`参数将此状态更新应用为指定节点 `humanfeedback`。

# 输入
initial_input = {"messages": "2和3相乘等于多少?"}

# 线程
thread = {"configurable": {"thread_id": "5"}}

# 运行图直到第一次中断
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

# 获取用户输入
user_input = input("告诉我你想如何更新状态:")

# 我们现在更新状态，就像我们是human_feedback 节点一样
graph.update_state(thread, {"messages": user_input}, as_node="human_feedback")


# 继续图的执行
for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()
# 会根据用户输入来执行
