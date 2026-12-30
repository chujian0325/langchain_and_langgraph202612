# 1. 加载环境变量
# pip3.15 install python-dotenv langchain langchain-openai langchain-core langgraph
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
load_dotenv()  # 读取同目录 .env
api_key = os.getenv("OPENAI_API_KEY")

# 初始化阿里云百炼兼容模式
llm = ChatOpenAI(
    model="qwen3.8-max",
    api_key=api_key,
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 2. 定义工具
@tool
def get_weather(location: str) -> str:
    """查询指定 location 的天气"""
    return f"当前{location}的天气为：晴天"

@tool
def get_sum(x: int, y: int) -> int:
    """计算两个整数相加"""
    return x + y

# 3. 使用 create_agent 定义Agent, 传入llm和工具列表
agent = create_agent(llm, [get_weather, get_sum])

# 4. 调用Agent,用invoke函数，传入一个Dict，包含messages字段，messages值是一个list，包含一个dict，包含role和content字段
result = agent.invoke({
    "messages": [{"role": "user", "content": "杭州天气怎么样？"}]
})

# print("result：", result)
print("result：", result['messages'][-1].content) # -1表示取最后一个元素，content表示取字典中的content字段

