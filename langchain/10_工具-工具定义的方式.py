""" """

# 1.加载环境变量
from dotenv import load_dotenv
import os

load_dotenv()  # 读取同目录 .env
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")

# 2. 初始化模型
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)
# 3. 定义工具


from langchain_core.tools import tool


# -------------------- 描述方式一：tool装饰器属性描述工具 --------------------
@tool("get_sum", description="计算两个整数相加")
def get_sum(x: int, y: int) -> int:
    return x + y


# -------------------- 描述方式二：用文档注释来描述 --------------------
# 当参数比较多的时候，可以使用文档注释来描述工具
@tool
def get_weather(
    location: str, units: str = "celsius", include_forecast: bool = False
) -> str:
    """
    获取当前天气和可选天气预报。
    Args:
        location: 城市名称或坐标
        units: 温度单位，可选值["celsius", "fahrenheit"]
        include_forecast: 是否包含天气预报

    """
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result


# -------------------- 描述方式三：用BaseModel来描述 --------------------
# 参数比较多，并且有类型校验的时候，可以使用BaseModel来描述工具(不常用)


# ==================方式三：基于BaseModel描述工具参数=================
from pydantic import BaseModel, Field
from typing import Literal
from langchain.tools import tool


# 例如一个查询天气的tool
class WeatherInput(BaseModel):
    """查询天气的输入参数."""

    location: str = Field(description="City name or coordinates")
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius", description="Temperature unit preference"
    ) # Literal 类型约束
    include_forecast: bool = Field(default=False, description="Include 5-day forecast")


# 定义一个查询天气的tool
@tool(args_schema=WeatherInput)
def get_weather2(
    location: str, units: str = "celsius", include_forecast: bool = False
) -> str:
    """Get current weather and optional forecast."""
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result


# 4. 创建Agent，绑定model和tools
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[get_sum, get_weather, get_weather2],
)


# 5. 调用Agent
from langchain.messages import HumanMessage

response = agent.invoke(
    {
        "messages": [
            # HumanMessage(content="帮我计算999加234等于多少"),
            HumanMessage(content="杭州接下来几天的天气如何"),
        ]
    },
)

print(response["messages"][-1].content)
