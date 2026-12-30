from typing_extensions import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt
from langgraph.graph import START, END, StateGraph


class State(TypedDict):
    input: str


def step_1(state: State) -> State:
    print("---第一步---")
    return state


def step_2(state: State) -> State:
    # 如果输入的长度超过5个字符，触发 NodeInterrupt
    if len(state["input"]) > 5:
        raise NodeInterrupt(f"收到的长度超过 5 个字符的输入: {state['input']}")
    print("---Step 2---")
    return state


def step_3(state: State) -> State:
    print("---Step 3---")
    return state


builder = StateGraph(State)
builder.add_node("step_1", step_1)
builder.add_node("step_2", step_2)
builder.add_node("step_3", step_3)

# 边：必须写节点名字字符串
builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
builder.add_edge("step_3", END)

# 记忆检查点
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# 线程ID，用来保存状态
thread_config = {"configurable": {"thread_id": "1"}}

# 初始输入
initial_input = {"input": "你好今天天气怎么样？"}

# 流式运行
for event in graph.stream(initial_input, thread_config, stream_mode="values"):
    print(event)

# 我们此时检查图形的状态，将设置节点以执行下一步step_2

state = graph.get_state(thread_config)  # 获取状态
print(state.next)  # ('step_2',)
# 我们可以看到‘中断’已记录到状态
print(
    state.tasks
)  # (PregelTask(id='b0a12fc9-020d-64d0-07ff-a84c73ecb7e0', name='step_2', path=('__pregel_pull', 'step_2'), error=None, interrupts=(Interrupt(value='收到的长度超过 5 个字符的输入: 你好今天天气怎么样？', id='placeholder-id', response_schema=None),), state=None, result=None),)

print("====" * 20)
# 我们可以尝试从断点恢复，但是这只是重新运行同一个节点，除非状态改变，否则我们将被困在这里
for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)
# {'input': '你好今天天气怎么样？'}
state = graph.get_state(thread_config)
print(state.next)  # ('step_2',)

# 现在我们可以更新状态
graph.update_state(thread_config, {"input": "你好"})

for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)
"""
{'input': '你好'}
---Step 2---
{'input': '你好'}
---Step 3---
{'input': '你好'}
"""
# 我们可以看到，我们成功地从断点恢复了，并且继续执行