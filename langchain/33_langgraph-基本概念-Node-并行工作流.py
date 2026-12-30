"""
Edge定义节点的执行顺序。LangGraph提供两种Edge：
普通边（Normal Edge）          add_edge(node_a, node_b)                             固定流向：A执行完一定到B
条件边（Conditional Edge）     add_conditional_edges(node_a, router, mapping)       router的返回值决定下一节点

- 并行的两个节点会拿到相同的输入State，各自处理，再汇总结果
- 如果并行节点同时修改了State的同一个字段，那么这个字段就必须有自定义的Reducer来处理，否则就会出现冲突，会报错！因为不能同时接收两个值，必须有一个Reducer来处理

并行的工作流：两个节点会同时执行，拿到相同的数据分别处理，再汇总，执行的时候是并行的，汇总的时候会等待所有的节点都处理完成后再汇总，汇总的时候不按执行顺序汇总，而是按照每个节点名称的字典顺序汇总。
"""

from operator import add
from typing import Annotated, TypedDict
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from datetime import datetime


# =================1. 定义State数据结构和Reducer=================
class ParallelState(TypedDict):
    nodes: Annotated[list[str], add]


# =================2. Node: 定义处理逻辑=================
def node_a(state: ParallelState):
    print(f"node_a is running, nodes: {state['nodes']}")
    return {"nodes": ["a"]}


def node_b(state: ParallelState):
    print(f"node_b is running, nodes: {state['nodes']},time:{datetime.now()}")
    return {"nodes": ["b"]}


def node_c(state: ParallelState):
    print(f"node_c is running, nodes: {state['nodes']}, time:{datetime.now()}")
    return {"nodes": ["c"]}


def node_d(state: ParallelState):
    print(f"node_d is running, nodes: {state['nodes']}")
    return {"nodes": ["d"]}


# ===================3. 创建Graph===================
builder = StateGraph(ParallelState)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_node("c", node_c)
builder.add_node("d", node_d)
builder.add_edge(START, "a")  # start -> a
builder.add_edge("a", "b")  # a -> b
builder.add_edge("a", "c")  # a -> c
builder.add_edge("b", "d")  # b -> d
builder.add_edge("c", "d")  # c -> d
builder.add_edge("d", END)  # d -> end
parallel_graph = builder.compile()

# =================4.调用Graph，传入默认State值=================
result = parallel_graph.invoke({})
print(result)  # {'nodes': ['a', 'b', 'c', 'd']}
