"""
4.1 调用Agent
创建Agent的基本流程是这样的：
- 1.准备并加载环境变量
- 2.初始化模型
- 3.利用@tool定义工具
- 4.定义Agent，绑定model和tools
- 5.调用Agent

而调用Agent也分为两种模式：
- invoke：阻塞式调用，要等模型把所有的结果都输出完了，才会返回结果，等待时间比较长
- stream_events：流式调用，当返回第一个token时，就立刻输出，它是按token一个一个返回的，响应速度快
"""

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

tools = []

# 4. 创建Agent，绑定model和tools
from langchain.agents import create_agent

agent = create_agent(model=model, tools=tools)

# 5. 调用Agent，传入的是Dict，里面有messages字段

from langchain.messages import HumanMessage

result = agent.invoke(
    {
        "messages": [
            HumanMessage(content="你好，你是谁？"),
        ]
    }
)
print(result['messages'][-1].content)
