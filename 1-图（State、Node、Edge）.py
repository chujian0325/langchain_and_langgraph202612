# from dotenv import load_dotenv
# import os
# load_dotenv() # 自动读取.env文件

# api_key = os.getenv("OPENAI_API_KEY")
# print(api_key)


from typing_extensions import TypedDict

class State(TypedDict):
    graph_state: str #  定义属性，类型为str

def node1(state: State):
    print('--------Node1----------')
    return{
        "graph_state": state["graph_state"] + "我很",
    }
def node2(state: State):
    print('--------Node2----------')
    return{
        "graph_state": state["graph_state"] + "高兴",
    }
def node3(state: State):
    print('--------Node3----------')
    return{
        "graph_state": state["graph_state"] + "悲伤",
    }

import random
# `Literal` 是类型注解工具。
# `Literal["node2", "node3"]` 的意思：这个函数返回值只能是字符串 `"node2"` 或者 `"node3"`，不能是别的内容
from typing import Literal

def decide_mode(state: State) -> Literal["node2", "node3"]: # Literal["node2", "node3"]： 声明函数返回值只能是 `node2` / `node3`

    # 通常我们会使用状态来决定下一个要访问的节点
    user_input = state["graph_state"]

    # 在这里我们在节点2,3之间随机选择一个节点
    if random.random() < 0.5:
        # 50%的概率返回node2，下一步流转到名字叫 `node2` 的节点
        return "node2"

    else:
        # 50%的概率返回node3
        return "node3"


# from IPython.display import Image, display #jupyter环境
from langgraph.graph import StateGraph, START, END

#搭建图
builder = StateGraph(State)

# 添加节点
builder.add_node("node1", node1)
builder.add_node("node2", node2)
builder.add_node("node3", node3)

#添加边，逻辑
builder.add_edge(START, "node1") # 从START节点到node1节点
# 添加条件边
builder.add_conditional_edges("node1", decide_mode) # 从node1节点到node2或node3节点
builder.add_edge("node2", END) # 从node2节点到END节点
builder.add_edge("node3", END) # 从node3节点到END节点

#编译图形
graph = builder.compile()
# View jupyter环境才写下方代码，其他环境注释掉
# display(Image(graph.get_graph().draw_mermaid_png()))

result= graph.invoke({"graph_state": "你好"})
print(result)

# 随机输出
"""
--------Node1----------
--------Node3----------
{'graph_state': '你好我很悲伤'}
或者
--------Node1----------
--------Node2----------
{'graph_state': '你好我很高兴'}
"""
