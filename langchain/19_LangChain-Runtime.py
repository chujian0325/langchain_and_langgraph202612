# 1.加载环境变量
from dotenv import load_dotenv
import os

load_dotenv()  # 读取同目录 .env
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")

# 2.准备数据
# 字典key是租户tenant_id，字典value是租户对应的user信息，也是字典。user字典的key是user_id
USER_DATABASE = {
    "school_a": {
        "u001": {"name": "虎哥", "course": "LangChain 开发指南"},
        "u002": {"name": "小明", "course": "Java开发入门"},
    },
    "school_b": {
        "u001": {"name": "涛哥", "course": "Python 入门"},
        "u002": {"name": "阿伟", "course": "VibeCoding 实战"},
    },
}

# 3. 首先，我们需要约定Context的数据结构，这里要使用@dataclass来定义，省去定义__init__等魔法函数
from dataclasses import dataclass


# 定义UserContext类就是一个context_schema ，作用是给 Context 提供明确的数据结构。frozen=True 不是 LangChain 的硬性要求，但能表达“运行内不可修改”的设计意图。
@dataclass(frozen=True)
class UserContext:
    """Agent运行时上下文"""

    user_id: str
    tenant_id: str


# 4.在Tool中使用Context
# 在tool中，我们可以添加runtime参数，然后利用runtime.context来访问Context：
from langchain.tools import tool, ToolRuntime


@tool
def get_current_user_profile(runtime: ToolRuntime[UserContext]):
    """查询当前登录用户的资料。"""

    # 获取context
    ctx = runtime.context

    # 根据user_id和tenant_id获取用户信息
    profile = USER_DATABASE.get(ctx.tenant_id, {}).get(ctx.user_id)

    return f"姓名：{profile['name']}，课程：{profile['course']}，"


# 5. 给Agent添加Context
# 在定义Agent时，需要指定我们创建好的Context：

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)
# 创建Agent时指定context_schema
agent = create_agent(
    model=model,
    tools=[get_current_user_profile],
    context_schema=UserContext,  # 指定Context类型
    system_prompt="你是课程平台助手。需要用户资料时调用工具。",
)


from langchain.messages import HumanMessage

# 调用时通过Context传递用户信息
response = agent.invoke(
    {"messages": [HumanMessage("Hello, 帮我查询我正在学习的课程")]},
    context=UserContext(user_id="u001", tenant_id="school_a"),
)

for message in response["messages"]:
    message.pretty_print()
