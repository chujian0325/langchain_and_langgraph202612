# 某些模型提供商并不兼容OpenAI规范，也不被init_chat_model默认初始化支持，就必须使用专用的Model类来初始化了。例如：Ollama
# 首先，需要安装Ollama依赖：
# 先安装依赖
# pip3.15 install langchain-ollama langchain langgraph langchain-core

# 前提：**本地已经启动 Ollama，并且已经拉取 `qwen3.5:0.8b`**
from langchain_ollama import ChatOllama

# 初始化模型
from dotenv import load_dotenv
import os

# 1.加载环境变量
load_dotenv()  # 读取同目录 .env
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")


# 2. 定义工具
from langchain_core.tools import tool


@tool
def sum(a: int, b: int) -> int:
    """计算两个数的和"""
    return a + b


# 初始化Ollama平台的模型
model = ChatOllama(
    model="qwen3.5:0.8b",
    temperature=1.0,
)


# 4.定义Agent，传入模型和工具
from langchain.agents import create_agent

agent = create_agent(model, tools=[sum])

# 5. 调用Agent
resp = agent.invoke({"messages": [{"role": "user", "content": "你是谁"}]})

print(resp["messages"][-1].content)
