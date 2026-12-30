import os, getpass


# def _set_env(var: str):
#     if not os.environ.get(var):
#         os.environ[var] = getpass.getpass(f"{var}: ")


# # 输入阿里云的sk
# _set_env("OPENAI_API_KEY")

# 假设我们关心工具的使用:我们想批准Agent使用其任何工具。
# 我们需要做的只是使用 `interrupt_before=["tools"]`编译图，其中 `tools` 是我们的工具节点。
# 这意味着执行将在执行工具调用的节点 `tools`之前中断。


def multiply(a: int, b: int) -> int:
    """乘以a和b。
    参数:
    a:第一个整数
    b:第二个整数
    """
    return a * b


# 这将是一个工具
def add(a: int, b: int) -> int:
    """加上a和b。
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


from langchain_openai import ChatOpenAI


tools = [add, multiply, divide]

llm = ChatOpenAI(
    api_key="a",
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)
# 绑定工具给大模型
llm_with_tools = llm.bind_tools(tools)


from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


# 系统消息
sys_msg = SystemMessage(content="您是一名有帮助的助手，负责对一组输入执行算术运算。")


# 节点
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


# 图
builder = StateGraph(MessagesState)

# 定义节点:这些节点执行工作
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 定义边:这些边确定控制流
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # 如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具
    # 如果来自助手的最新消息(结果)不是工具调用->tools_condition 路由到END
    tools_condition,
)
builder.add_edge("tools", "assistant")

memory = MemorySaver()

# 在tools节点之前中断
graph = builder.compile(interrupt_before=["tools"], checkpointer=memory)


initial_input = {"messages": HumanMessage(content="7和8相乘等于多少? ")}
# 线程
thread = {"configurable": {"thread_id": "1"}}
# 运行图直到第一次中断
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

# 可以看到没有进行下一步的执行
"""
================================ Human Message =================================

7和8相乘等于多少? 
================================== Ai Message ==================================
Tool Calls:
  multiply (call_6a5aebe020cd44ed809e3451)
 Call ID: call_6a5aebe020cd44ed809e3451
  Args:
    a: 7
    b: 8
"""

# 通过get_state可以查看下一个被调用的节点
state = graph.get_state(thread)
print("state.next", state.next)  # {'tools'}

# 当我们使用”None”调用图表时，它将从最后一个状态检查点继续!
# 为了清楚起见，LangGraph将重新发出当前状态，其中包含带有工具调用的”AIMessage”。
# 然后它将继续执行图中的以下步骤，从工具节点开始。
# 我们看到工具节点使用此工具调用运行，并将其传回聊天模型以获得我们的最终答案。

for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

# 现在，让我们将这些与接受用户输入的特定用户批准步骤结合起来。
# 输入
initial_input = {"messages": HumanMessage(content="7和8相乘等于多少? ")}

# 线程
thread = {"configurable": {"thread_id": "2"}}

# 运行图直到第一次中断
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()


# 获取用户反馈
user_approval = input("您想调用工具吗?(是/否):")

# 检查批准
if user_approval.lower() == "是":
    # 如果获得批准，则继续图形执行
    for event in graph.stream(None, thread, stream_mode="values"):
        event["messages"][-1].pretty_print()
else:
    print("操作已被用户取消")

"""
================================ Human Message =================================

7和8相乘等于多少? 
================================== Ai Message ==================================
Tool Calls:
  multiply (call_0e32e9a279ce46c199a7c54f)
 Call ID: call_0e32e9a279ce46c199a7c54f
  Args:
    a: 7
    b: 8
您想调用工具吗?(是/否):是
================================== Ai Message ==================================
Tool Calls:
  multiply (call_0e32e9a279ce46c199a7c54f)
 Call ID: call_0e32e9a279ce46c199a7c54f
  Args:
    a: 7
    b: 8
================================= Tool Message =================================
Name: multiply

56
================================== Ai Message ==================================

7 和 8 相乘等于 **56**。
"""

# 这样，我们可以像之前一样通过'thread_id'和'None'作为输入从断点继续
