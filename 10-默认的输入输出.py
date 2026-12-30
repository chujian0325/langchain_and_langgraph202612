from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class OverallState(TypedDict):
    question: str
    answer: str
    notes: str


def thinking_node(state: OverallState):
    return {"answer": "再见", "notes": "...他的名字叫Ronnie"}


def answer_node(state: OverallState):
    return {"answer": "再见Ronnie"}


builder = StateGraph(OverallState)

builder.add_node("answer_node", answer_node)
builder.add_node("thinking_node", thinking_node)

builder.add_edge(START, "thinking_node")
builder.add_edge("thinking_node", "answer_node")
builder.add_edge("answer_node", END)

graph = builder.compile()

res = graph.invoke({"question": "你好，Ronnie"})
print(res)

# {'question': '你好，Ronnie', 'answer': '再见Ronnie', 'notes': '...他的名字叫Ronnie'}