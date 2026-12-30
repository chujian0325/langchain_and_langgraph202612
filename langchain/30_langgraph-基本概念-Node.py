from typing import TypedDict

from langgraph.constants import START, END

from langgraph.graph import StateGraph


# 1.State定义共享数据结构
class SimpleState(TypedDict):
    name: str
    greeting: str


# 2.Node:定义处理逻辑
# node1 生成问候语句
def greet_node(state: SimpleState):
    print(f"greet_node 接收到了 name 属性 {state['name']}")
    return {"greeting": f"Hello, {state['name']}!"}


# node2 转大写
def uppercase_node(state: SimpleState):
    print(f"uppercase_node 接收到了 greeting 属性 {state['greeting']}")
    return {"greeting": state["greeting"].upper()}


# 3. 创建Graph

graph_builder = StateGraph(SimpleState)
# 添加节点
graph_builder.add_node("greet", greet_node)
graph_builder.add_node("uppercase", uppercase_node)
# 添加边
graph_builder.add_edge(START, "greet")
graph_builder.add_edge("greet", "uppercase")
graph_builder.add_edge("uppercase", END)
# 编译
graph = graph_builder.compile()

# 4.调用Graph
result = graph.invoke({"name": "Alice"})
print(result)