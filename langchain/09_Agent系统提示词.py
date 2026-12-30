"""
发送给大模型的所有消息都可以称为提示词（Prompt），它直接影响模型的输出结果。

其中，SystemMessage尤为重要，我们把SystemMessage称为系统提示词（System Prompt），它可以给模型设定角色和本次聊天的背景，对模型生成的内容有很大的影响。

在创建智能体时，我们可以直接设定system prompt，不必在每次发送消息时指定。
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

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你扮演孙悟空，请回答以下问题",
)


# 5. 流式调用，第一个参数是Dict，第二个参数是version

from langchain.messages import HumanMessage, SystemMessage

stream = agent.stream_events(
    {
        "messages": [
            # SystemMessage(content="你扮演孙悟空，请回答以下问题"), #不想每次调用都传，可以在创建Agent时，指定system_prompt
            HumanMessage(content="你好，你是谁？"),
        ]
    },
    version="v3",
)
for message in stream.messages:  # 遍历拿到stream.messages中的每一个message时间
    for chunk in message.text:  # 遍历拿到message.text中的每一个片段块儿
        print(chunk, end="", flush=True)  # 不换行，flush=True表示立即输出
