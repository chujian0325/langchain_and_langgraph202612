from operator import add
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


def reduce_list(left: list | None, right: list | None) -> list:
    """安全地组合两个列表，处理其中一个或两个输入可能为 None 的情况。
    参数:
        left: 要组合的第一个列表，或None。
        right: 要组合的第二个列表，或None。
    返回:
        列表:包含两个输入列表中所有元素的新列表。
        如果输入为 None，则将其视为空列表。
    """
    if not left:
        left = []
    if not right:
        right = []
    return left + right


class DefaultState(TypedDict):
    foo: Annotated[list[int], add]

class CustomReducerState(TypedDict):
    foo: Annotated[list[int], reduce_list]


def node_1(state):
    print("---Node 1---")
    return {"foo": [2]}


# ========== 测试1：使用 operator.add 作为reducer（会报错） ==========
builder = StateGraph(DefaultState)
builder.add_node("node_1", node_1)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)
graph = builder.compile()

try:
    print("测试 add reducer，初始 foo=None：")
    print(graph.invoke({"foo": None}))
except TypeError as e:
    print(f'TypeError occurres: {e}\n')


# ========== 测试2：使用我们自定义 reduce_list（不会报错） ==========
builder2 = StateGraph(CustomReducerState)
builder2.add_node("node_1", node_1)
builder2.add_edge(START, "node_1")
builder2.add_edge("node_1", END)
graph2 = builder2.compile()

print("测试自定义 reduce_list，初始 foo=None：")
res2 = graph2.invoke({"foo": None})
print(res2)
