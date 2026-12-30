from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph, MessagesState
from dotenv import load_dotenv
import os

load_dotenv()


# ====== Step 1: 定义各种工具 ======
@tool
def check_inbox() -> str:
    """Read an email from the given address."""
    # 模拟收件箱邮件
    return str([
        {
            "subject": "周末见个面？",
            "content": """
                嗨 虎哥，
                我下周会去城里，不知道我们有没有机会一起喝杯咖啡？

                祝好，简
            """,
            "from": "653510854@qq.com",
            "status": "unread"
        },
        {
            "subject": "周五会议",
            "content": """
                嗨 虎哥，
                非常抱歉，我周五的会议无法准时参加了，能不能重新安排个时间？

                祝好，小李
            """,
            "from": "lixiaolong@itcast.cn",
            "status": "checked"
        }
    ])


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an response email"""
    human_decision = interrupt({
        "args": {
            "to": to,
            "subject": subject,
            "body": body,
        },
        "confirm": "这是我帮你写的邮件，你觉得如何？",
        "actions": ["reject", "approve", "edit"]
    })
    decision = human_decision.get("action")
    if decision == "approve":
        return f"邮件已发送至 {to} , 主题： {subject} , 内容： {body}"
    elif decision == "reject":
        return f"用户拒绝发送：{human_decision.get("reason")}"
    else:  # 修改邮件了，需要读取邮件内容
        body = human_decision['args']['body']
        return f"邮件已发送至 {to} , 主题： {subject} , 内容： {body}"


# 组成工具数组
tools = [check_inbox, send_email]

# ====== Step 2: 定义模型，绑定工具 ======
# 定义模型
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")
# 子图可以使用不同的模型
model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
)
# 绑定工具到模型
model_with_tools = model.bind_tools(tools)


# ====== Step 3: 定义Node ======
def llm_node(state: MessagesState):
    """LLM节点：调用模型，可以选择调用工具"""
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


# ====== Step 4: 构建图 ======
builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)
builder.add_edge("tools", "llm")  # 工具执行后回到LLM，形成循环
hitl_graph = builder.compile(checkpointer=InMemorySaver())


# 测试

# ====== Step 4: 测试 ======
config = {"configurable": {"thread_id": "1"}}
# response = hitl_graph.invoke(
#     {"messages": [HumanMessage("帮我查看下邮件")]},
#     config=config,
# )

# print(response['messages'][-1].text)
# 测试2
response = hitl_graph.invoke(
    {"messages": [HumanMessage("帮我回复Jane，告诉她很高兴她能来，问问具体时间")]},
    config=config,
)

print(response['messages'][-1].text)

# 会发现运行后没有输出：
# 我来帮您回复Jane。
# 然后就没了，这是因为调用发邮件工具时被interrupt中止了。

# 我们可以通过response['__interrupt__']来获取中断信息：
# interrupt_info = response['__interrupt__'][0].value
# print(interrupt_info)
# 假如用户选择了拒绝，可以这样：
from langgraph.types import Command

# 拒绝
# response = hitl_graph.invoke(
#     Command(resume={"action": "reject", "reason": "太正式了！Jane是我的女友"}),
#     config=config,
# )
# print(response['messages'][-1].text)
# if response.get('__interrupt__'):
#     interrupt_info = response['__interrupt__'][0].value
#     print(interrupt_info)


# 同意
response = hitl_graph.invoke(
    Command(resume={"action": "approve"}),
    config=config,
)
print(response['messages'][-1].text)
if response.get('__interrupt__'):
    interrupt_info = response['__interrupt__'][0].value
    print(interrupt_info)