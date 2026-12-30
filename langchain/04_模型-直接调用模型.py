# 对于简单的业务，没有必要创建Agent，直接调用模型也能达成目的。
# LangChain提供了两个不同的方法来调用模型：
# - invoke：阻塞式访问
# - stream：流式访问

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
# 3. 调用模型, invoke()，参数如果是str，返回的就是AIMessage
# 调用Agent，invoke()，参数是Dict，里面有messages列表，返回值是Dict，里面有messages列表
resp = model.invoke("你是谁？")
print(resp.content)

# 如果传多条消息，使用list
result = model.invoke(
    [
        {"role": "user", "content": "你是谁？"},
        {"role": "system", "content": "你扮演小团团来回答问题"},
    ]
)
print(result)
