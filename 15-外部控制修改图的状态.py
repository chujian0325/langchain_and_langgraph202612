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

# 系统提示词
sys_msg = SystemMessage(content="你是一个负责对一组输入执行算术运算的助手。")


# assistant节点：调用LLM
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


# 构建图
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 边
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
builder.add_edge("tools", "assistant")

# 重点：interrupt_before=["assistant"]
# 👉 在进入assistant节点【之前】暂停，静态断点，每次到这里必停
memory = MemorySaver()
graph = builder.compile(interrupt_before=["assistant"], checkpointer=memory)

# 输入
initial_input = {"messages": [HumanMessage("7和8相乘等于多少?")]}
# 线程ID，保存状态
thread = {"configurable": {"thread_id": "1"}}

# 流式执行
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()
"""
================================ Human Message =================================

7和8相乘等于多少?
"""

state = graph.get_state(thread)
print(state)
"""
StateSnapshot(values={'messages': [HumanMessage(content='7和8相乘等于多少?', additional_kwargs={}, response_metadata={}, id='24bcce42-b876-4ce5-b53e-630a50c095be')]}, next=('assistant',), config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1f1ea0a8-bce4-623a-8000-611b798df794'}}, metadata={'source': 'loop', 'step': 0, 'parents': {}}, created_at='2026-11-27T02:30:44.131891+00:00', parent_config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1f1ea0a8-bce2-6426-bfff-55d4f936acdb'}}, tasks=(PregelTask(id='05f5d6df-f6ee-7349-ae09-9ac1921baa0a', name='assistant', path=('__pregel_pull', 'assistant'), error=None, interrupts=(), state=None, result=None),), interrupts=())
"""

# 现在，我们可以直接应用状态更新。
# 请记住，对 messages键的更新将使用 `add_messages`缩减器:
# 如果我们想覆盖现有消息，我们可以提供消息 `id`。
# 如果我们只是想将其附加到消息列表中，那么我们可以传递一条未指定id的消息，如下所示。

graph.update_state(
    thread, {"messages": [HumanMessage(content="啊不,我想说的是把9乘以10")]}
)

# {'configurable': {'thread_id': '1','checkpoint_ns':'',checkpoint_id': '1efef4c0-fad1-6ffe-8001-4ca059560524' }}


# 让我们看一下。
# 我们用一条新消息调用了 `update_state`。
# `add_messages`化简器将其附加我们的状态键 `messages`
new_state = graph.get_state(thread).values
for m in new_state["messages"]:
    m.pretty_print()
"""
================================ Human Message =================================

7和8相乘等于多少?
================================ Human Message =================================

啊不,我想说的是把9乘以10

"""
# 现在，让我们继续执行Agent，只需传递”None”并允许它从当前状态继续。
# 我们发出当前节点，然后继续执行剩余节点。
for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

"""
================================ Human Message =================================

啊不,我想说的是把9乘以10
================================== Ai Message ==================================
Tool Calls:
  multiply (call_4163b7895a2447cb80321a86)
 Call ID: call_4163b7895a2447cb80321a86
  Args:
    a: 9
    b: 10
================================= Tool Message =================================
Name: multiply

90
"""
