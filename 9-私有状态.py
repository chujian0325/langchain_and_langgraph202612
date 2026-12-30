from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class OverallState(TypedDict):  # 公有状态
    foo: int


class PrivateState(TypedDict):  # 私有状态
    baz: int


def node_1(state: OverallState) -> PrivateState:
    print("-------Node 1-------")
    return {"baz": state["foo"] + 1}


def node_2(state: PrivateState) -> OverallState:
    print("-------Node 2-------")
    return {"foo": state["baz"] + 1}


# 建立公有状态的图
builder = StateGraph(OverallState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

res = graph.invoke({"foo": 2})
print(res)
"""
-------Node 1-------
-------Node 2-------
{'foo': 4}
"""
