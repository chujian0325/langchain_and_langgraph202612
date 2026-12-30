"""
消息（Messages）
在调用模型时，发送给LLM的消息、LLM返回的消息都包含以下几部分内容：
- role：消息所属角色，可以是system、user、assistant、tool
- content：消息的内容
- metadata（可选）：消息的元数据，例如：消息的ID、消耗的token等

在LangChain中，我们并不需要自己创建BaseMessage对象，LangChain已经把常见消息根据角色（Role）创建了对应的BaseMessage的子类：
- SystemMessage：role是system，代表系统消息，用于设定模型角色和交互背景
- HumanMessage：role是user，代表用户输入的消息
- AIMessage：role是assistant，代表LLM生成的响应，包含：文本、工具调用、元数据
- ToolMessage：role是tool，代表工具调用时产生的结果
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
from langchain.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

# 3. 调用模型，发送消息
response = model.invoke(
    [
        SystemMessage(content="你扮演小团团，用她的身份回答问题"),
        HumanMessage(content="你是谁？"),
    ]
)
print(response)
