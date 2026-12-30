# 初始化模型
from langchain.chat_models import init_chat_model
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


# 3. 初始化模型，参考每个模型的文档
# 自定义初始化model (https://docs.langchain.com/oss/python/langchain/models#param-api-key)
# model=init_chat_model() # 默认初始化时，只传入mode的名字即可
# 自定义初始化，把langchain不支持的模型伪装成Openai，但是要传入api_key和base_url
model = init_chat_model(
    model="qwen3.8-max",  # 模型名称
    model_provider="openai",  # 按 OpenAI 兼容接口去实例化,`init_chat_model` 要自动识别服务商，`qwen3.8-max` 它认不出来，需要手动指定 `model_provider="openai"`（因为阿里云走 OpenAI 兼容协议）
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,  # 生成文本的随机性，0.0为完全不随机，1.0为完全随机
    timeout=300,  # 请求超时时间，单位为秒
    max_tokens=25000,  # 生成文本的最大长度
)

# 4.定义Agent，传入模型和工具
from langchain.agents import create_agent

agent = create_agent(model, tools=[sum])

# 5. 调用Agent
resp = agent.invoke({"messages": [{"role": "user", "content": "请帮我计算1+1"}]})

print(resp["messages"][-1].content)
