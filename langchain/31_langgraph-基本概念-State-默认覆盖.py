from typing import TypedDict
from langgraph.constants import START, END
from langgraph.graph import StateGraph
"""
如果字段没有指定Reducer，那默认的Reducer行为就是覆盖。
"""

# =================1. 定义State数据结构，默认Reducer=================
class DefaultReducerState(TypedDict):
    val: str


# =================2. Node: 定义处理逻辑=================
# node1 覆盖State中的val值为node_1
def node_1(state: DefaultReducerState):
    print(f"node_1 is receiving val: {state['val']}")
    return {"val": "node_1"}


# node2 覆盖State中的val值为node_2
def node_2(state: DefaultReducerState):
    print(f"node_2 is receiving val: {state['val']}")
    return {"val": "node_2"}


# ===================3. 创建Graph===================
graph_builder = StateGraph(DefaultReducerState)  # 3.1.注册State，初始化图Builder
graph_builder.add_node("node_1", node_1)  # 3.2.注册Node
graph_builder.add_node("node_2", node_2)
# 3.3.注册Edge，定义Node执行顺序
graph_builder.add_edge(START, "node_1")  # START -> greet
graph_builder.add_edge("node_1", "node_2")  # greet -> uppercase
graph_builder.add_edge("node_2", END)  # uppercase -> END

graph = graph_builder.compile()  # 3.4.编译成可执行图

# =================4.调用Graph，传入默认State值=================
result = graph.invoke({"val": "default"})
print(result) # {'val': 'node_2'}
