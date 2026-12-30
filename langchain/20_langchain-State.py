# 我们之前学习短期记忆时使用的是默认的AgentState，其中只包含会话的历史消息（messages），本节开始我们学习如何自定义AgentState，记录除了历史消息以外的其他信息。

# 3.1 自定义State
# 要自定义AgentState，其实就是定义一个类，然后继承AgentState，在其中添加想要记录的属性信息即可。

# 例如，我们要实现统计用户的模型调用次数、调用时间的功能，可以这样定义state：
from dotenv import load_dotenv
import os

load_dotenv()  # 读取同目录 .env
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)


from langchain.agents import AgentState
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command


# 定义自定义State结构
class CustomState(AgentState):
    """Agent的任务状态"""

    model_call_count: int  # 模型调用次数


# 那么，我们该如何操作state中的自定义属性呢？

# LangChain中通常有两个地方可以操作state：
# - Tool
# - Middleware
# 由于Middleware还没有学习，我们先来看在Tool中访问state

# 3.2 在工具中访问state
# 在定义tool的时候，LangChain内置了一个runtime参数，通过runtime我们可以获取Agent的内部信息，包括：
# - state: dict结构
# - store
# - context


@tool
def update_model_call_count(runtime: ToolRuntime):
    """A tool that count model call"""

    # 获取state中的数据
    count = runtime.state.get("model_call_count", 0)
    print("model_call_count:", count)

    # 更新State中的数据
    update = {
        "model_call_count": count + 1,  # 更新count值
        "messages": [  # 工具执行结束必须返回一条ToolMessage
            ToolMessage(
                content="Successfully updated agent state",
                tool_call_id=runtime.tool_call_id,
            )
        ],
    }

    return Command(update=update)


from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    tools=[update_model_call_count],
    state_schema=CustomState,  # 告诉Agent使用自定义的state
    checkpointer=InMemorySaver(),
    system_prompt="你是AI助手，你需要调用工具记录模型调用次数",
)

config = {"configurable": {"thread_id": "1"}}
response = agent.invoke({"messages": [HumanMessage(content="Hi,我是虎哥")]}, config)

for message in response["messages"]:
    message.pretty_print()


response = agent.invoke({"messages": [HumanMessage(content="还记得我是谁吗")]}, config)

for message in response["messages"]:
    message.pretty_print()
