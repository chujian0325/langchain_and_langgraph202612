from operator import add
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class State(TypedDict):
    foo: Annotated[list[int], add]


# def node_1(state):
#     print("---Node 1---")
#     return {"foo": [state["foo"][0] + 1]}


# # 建立图
# builder = StateGraph(State)
# builder.add_node("node_1", node_1)

# # 逻辑
# builder.add_edge(START, "node_1")
# builder.add_edge("node_1", END)
# # 编译
# graph = builder.compile()
# # 调用
# res = graph.invoke({"foo": [1]})
# print(res)

# """
# ---Node 1---
# {'foo': [1, 2]}
# """


def node_1(state):
    print("---Node 1---")
    return {"foo": [state["foo"][-1] + 1]}

def node_2(state):
    print("---Node 2---")
    return {"foo": [state["foo"][-1] + 1]}

def node_3(state):
    print("---Node 3---")
    return {"foo": [state["foo"][-1] + 1]}


builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_1", "node_3")
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

graph = builder.compile()
res = graph.invoke({"foo": [1]})
print(res)
"""
---Node 1---
---Node 2---
---Node 3---
{'foo': [1, 2, 3, 3]}
"""