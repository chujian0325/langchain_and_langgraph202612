import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


_set_env("OPENAI_API_KEY")


from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)


from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from langchain_core.messages import RemoveMessage


# 过滤节点
def filter_messages(state: MessagesState):
    # 删除所有消息，只留下最近的2条
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"messages": delete_messages}


def chat_model_node(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(MessagesState)

builder.add_node("filter", filter_messages)
builder.add_node("chat_model", chat_model_node)

builder.add_edge(START, "filter")
builder.add_edge("filter", "chat_model")
builder.add_edge("chat_model", END)

graph = builder.compile()

from pprint import pprint
from langchain_core.messages import AIMessage, HumanMessage


messages = [AIMessage("你好啊，我是特朗普", id="1")]
messages.append(HumanMessage("你好", id="2"))
messages.append(AIMessage("所以你说你在研究神经网络?", id="3"))
messages.append(HumanMessage("是的，我知道神经网络。", id="4"))


output = graph.invoke({"messages": messages})
for m in output["messages"]:
    m.pretty_print()


# 只保留了最后两条消息
"""

================================== Ai Message ==================================

所以你说你在研究神经网络?
================================ Human Message =================================

是的，我知道神经网络。
================================== Ai Message ==================================

很好。你想从哪个角度聊？

比如：

1. **基础概念**：感知机、激活函数、前向传播、反向传播  
2. **训练过程**：损失函数、梯度下降、优化器、过拟合  
3. **常见网络结构**：CNN、RNN、Transformer  
4. **实际项目**：分类、回归、图像识别、文本处理  
5. **框架实现**：PyTorch、TensorFlow、Keras  

如果你愿意，我也可以用一个简单例子解释：神经网络是怎么“学习”的。
"""
