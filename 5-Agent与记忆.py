import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 大模型密钥（必填）
_set_env("OPENAI_API_KEY")
# LangSmith追踪密钥（可选，不填只是看不到日志，程序照样跑）
_set_env("LANGSMITH_API_KEY")

# LangSmith追踪配置（老版本写法，兼容）
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "react-agent"

from langchain_openai import ChatOpenAI


# 乘法工具
def multiply(a: int, b: int) -> int:
    """将a和b相乘.
    Args:
        a: first int
        b: second int
    """
    return a * b


# 加法工具
def add(a: int, b: int) -> int:
    """将a和b相加.
    Args:
        a: first int
        b: second int
    """
    return a + b


# 除法工具
def divide(a: int, b: int) -> float:
    """将a和b相除.
    Args:
        a: first int
        b: second int
    """
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 关闭并行工具调用，数学顺序计算
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)


from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage, SystemMessage

# 系统提示词
sys_msg = SystemMessage(content="您是一位乐于助人的助手，负责对一组输入执行算术运算。")


# assistant节点：调用带工具的大模型
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.prebuilt import ToolNode

# 初始化图
builder = StateGraph(MessagesState)

# 添加节点
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 定义边，这些决定了节点之间如何链接
builder.add_edge(START, "assistant")
# 条件边：内置工具路由判断
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
# 工具执行完回到assistant，循环
builder.add_edge("tools", "assistant")

react_graph = builder.compile()

# 提问：3+4 → 结果*2 → 结果/5
# messages = [HumanMessage(content="3加4等于多少")]
# result = react_graph.invoke({"messages": messages})

# # 打印全部对话消息
# for m in result["messages"]:
#     m.pretty_print()

"""
因为状态是瞬态的对于单个图形执行。这限制了我们进行多轮中断对话的能力。我们可以使用持久性来解决这个问题!
LangGraph可以使用检查点在每个步骤后自动保存图形状态。
这个内置的持久层为我们提供了内存，允许LangGraph从上次状态更新中获取信息。
最容易使用的检查点之一是`MemorySaver`，它是用于图形状态的内存键值存储。
"""

from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
react_graph_memory = builder.compile(checkpointer=memory)
"""

当我们使用记忆时，我们需要指定一个 thread_id。
这个 thread_id 将存储我们的图形状态集合。
下面是一张示意图:
- 检查点在图形的每一步写入状态
- 这些检查点保存在一个线程中
- 我们可以使用thread_id在未来访问该线程
"""

# 定义一个线程
config = {"configurable": {"thread_id": "1"}}

# 问题输入
messages = [HumanMessage(content="3和4相加等于多少")]
messages = react_graph_memory.invoke({"messages": messages}, config)
for m in messages["messages"]:
    m.pretty_print()


messages = [HumanMessage(content="把结果再乘以3")]
messages = react_graph_memory.invoke({"messages": messages}, config)
for m in messages["messages"]:
    m.pretty_print()
