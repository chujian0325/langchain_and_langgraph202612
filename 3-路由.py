import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 输入key
_set_env("OPENAI_API_KEY")


from langchain_openai import ChatOpenAI


def multiply(a: int, b: int) -> int:
    """Multiply a and b.
    Args:
    a: first int
    b:second int
    """
    return a * b


llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)
llm_with_tools = llm.bind_tools([multiply])


from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition

# 节点
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


#搭建图
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge (START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    #如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具
    #如果来自助手的最新消息(结果)不是工具调用 ->tools_condition 路由到END
    tools_condition,
)
builder.add_edge("tools", END)
graph = builder.compile()


from langchain_core.messages import HumanMessage
messages =[HumanMessage(content="请问10*9等于多少?")]
messages = graph.invoke({"messages": messages})
for m in messages['messages']:
    m.pretty_print()
