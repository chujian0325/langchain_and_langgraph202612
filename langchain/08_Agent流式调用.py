"""
LangChain的1.3版本之后推出了新的stream模式，称为"V3"，调用函数是stream_events，返回值一个GraphRunStream类，你可以自己选择想要通过stream获取的内容：
- stream : 包含每个协议事件.
  - stream.messages : 模型调用的消息流（message stream），可以遍历得到message
    - message.text：消息片段和最终完整消息
  - stream.values :   执行过程中的Agent的state快照.
  - stream.output :   最终的Agent state.
  - stream.subgraphs :   子Agent运行信息（多Agent嵌套时用）.
  - stream.extensions : 自定义事件流.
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


# 5. 流式调用，第一个参数是Dict，第二个参数是version

from langchain.messages import HumanMessage

stream = agent.stream_events(
    {"messages": [HumanMessage(content="你好，你是谁？")]}, version="v3"
)
for message in stream.messages:  # 遍历拿到stream.messages中的每一个message时间
    for chunk in message.text:  # 遍历拿到message.text中的每一个片段块儿
        print(chunk, end="", flush=True)  # 不换行，flush=True表示立即输出
