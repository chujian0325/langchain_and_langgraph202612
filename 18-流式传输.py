# ReAct 工具 Agent + LLM 流式输出
import os, getpass
from langchain_openai import ChatOpenAI


# def _set_env(var: str):
#     if not os.environ.get(var):
#         os.environ[var] = getpass.getpass(f"{var}: ")


# _set_env("OPENAI_API_KEY")


# 工具定义
def multiply(a: int, b: int) -> int:
    """将a和b相乘"""
    return a * b


def add(a: int, b: int) -> int:
    """将a和b相加"""
    return a + b


def divide(a: int, b: int) -> float:
    """将a除以b"""
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    api_key="q",
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)
llm_with_tools = llm.bind_tools(tools)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage

sys_msg = SystemMessage(content="你是负责算术运算的助手。")


# 节点：改用 llm.stream 实现token流式
def assistant(state: MessagesState):
    full_response = ""
    # 流式拿到LLM输出
    for chunk in llm_with_tools.stream([sys_msg] + state["messages"]):
        full_response += chunk.content
        # 实时打印文字
        print(chunk.content, end="", flush=True)
    return {"messages": [full_response]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

memory = MemorySaver()
# 断点，列表写法，避免之前的报错
graph = builder.compile(interrupt_before=["assistant"], checkpointer=memory)

thread = {"configurable": {"thread_id": "1"}}
initial_input = {"messages": [HumanMessage("9乘以9再加10等于多少？")]}

print("\n==== Graph事件流（图流转） ====")
# graph.stream：监听图的节点流转事件
for event in graph.stream(initial_input, thread, stream_mode="values"):
    print("\n【状态更新】", event["messages"][-1])

## 区分两个 Stream，非常容易混淆

# 1. ✅ `llm.stream()`：**模型 token 流**
# 作用：一个字一个字吐出 LLM 的回复，打字机效果，适合前端展示
# 只控制 LLM 输出，**不感知 LangGraph 节点、工具调用**
# 2. ✅ `graph.stream(..., stream_mode="values")`：**Graph 工作流事件流**
# 作用：每跑完一个节点，返回整个 state 快照
# 可以看到：进入 assistant → 调用 tools → 回到 assistant，完整 Agent 流转链路

### stream_mode 三个常用值

# - `stream_mode="values"`：返回完整 state（最常用，看全部状态）
# - `stream_mode="updates"`：只返回节点新增的字段，增量数据
# - `stream_mode="debug"`：调试模式，输出最详细内部信息（开发排错）

## 进阶：直接在 graph.stream 拿到 LLM chunk（官方推荐）

# LangGraph 原生支持把 LLM 的 chunk 放进 graph 流，不用在节点里面循环 stream：

# 调用的时候加 stream_mode="messages"
for chunk, metadata in graph.stream(
    {"messages": [HumanMessage("3*5+7等于多少")]}, thread, stream_mode="messages"
):
    if hasattr(chunk, "content"):
        print(chunk.content, end="", flush=True)

# `stream_mode="messages"` 专门用来同时拿到消息流 + 图流转，做聊天界面首选。

## 运行现象

# 提问：`9乘以9再加10等于多少？`

# 1. 触发断点停下（interrupt_before）
# 2. 恢复运行后，LLM 逐字输出，识别工具调用
# 3. 执行 multiply 工具，返回结果
# 4. 再次进入 assistant，LLM 拿到计算结果，继续流式输出最终答案
