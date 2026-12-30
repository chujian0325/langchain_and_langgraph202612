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

# 流转边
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
messages = [HumanMessage(content="将3和4相加。将输出乘以2。再将输出除以5")]
result = react_graph.invoke({"messages": messages})

# 打印全部对话消息
for m in result["messages"]:
    m.pretty_print()


"""


================================ Human Message =================================

将3和4相加。将输出乘以2。再将输出除以5
================================== Ai Message ==================================

我将分步执行这些运算。首先将3和4相加：
Tool Calls:
  add (call_ba11dcd88ca046a99b228451)
 Call ID: call_ba11dcd88ca046a99b228451
  Args:
    a: 3
    b: 4
================================= Tool Message =================================
Name: add

7
================================== Ai Message ==================================

得到7。接下来将7乘以2：
Tool Calls:
  multiply (call_5d7013c4e1a14912ae3b45d3)
 Call ID: call_5d7013c4e1a14912ae3b45d3
  Args:
    a: 7
    b: 2
================================= Tool Message =================================
Name: multiply

14
================================== Ai Message ==================================

得到14。最后将14除以5：
Tool Calls:
  divide (call_febecc34bcf543d4abee64c6)
 Call ID: call_febecc34bcf543d4abee64c6
  Args:
    a: 14
    b: 5
================================= Tool Message =================================
Name: divide

2.8
================================== Ai Message ==================================

运算过程如下：

1. **3 + 4 = 7**
2. **7 × 2 = 14**
3. **14 ÷ 5 = 2.8**

最终结果为 **2.8**
"""
