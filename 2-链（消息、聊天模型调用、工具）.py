print("==================================消息=================================")
from pprint import pprint
from langchain_core.messages import AIMessage, HumanMessage

messages = [AIMessage(content=f"所以你说你在研究 FPV 无人机?", name="Model")]
messages.append(HumanMessage(content=f"是的,没错。", name="Ronnie"))
messages.append(AIMessage(content=f"太好了，你想了解什么?", name="Model"))
messages.append(HumanMessage(content=f"我想了解如何驾驶 FPV 无人机", name="Ronnie"))

for m in messages:
    m.pretty_print()

# 输出
"""

================================== Ai Message ==================================
Name: Model

所以你说你在研究 FPV 无人机?
================================ Human Message =================================
Name: Ronnie

是的,没错。
================================== Ai Message ==================================
Name: Model

太好了，你想了解什么?
================================ Human Message =================================
Name: Ronnie

我想了解如何驾驶 FPV 无人机

"""
print("==================================调用聊天模型=================================")

# 消息
import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 1. 设置环境变量名，运行后在弹窗输入你的sk密钥
_set_env("OPENAI_API_KEY")


from langchain_openai import ChatOpenAI

# 初始化模型，带上base_url
llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 定义messages
messages = [("human", "你好，介绍一下自己")]
result = llm.invoke(messages)  # 调用模型
# type(result)
print(result)


"""
response_metadata是厂商给我们的消息，我们不需要关注
{'token_usage': {'completion_tokens': 170, 'prompt_tokens': 65, 'total_tokens': 235, 'completion_tokens_details': {'accepted_prediction_tokens': None, 'audio_tokens': None, 'reasoning_tokens': 67, 'rejected_prediction_tokens': None, 'text_tokens': 170}, 'prompt_tokens_details': {'audio_tokens': None, 'cache_write_tokens': None, 'cached_tokens': 0, 'image_tokens': None, 'text_tokens': 65}}, 'model_provider': 'openai', 'model_name': 'qwen3.8-max', 'system_fingerprint': None, 'id': 'chatcmpl-6c430628-644f-948b-82b2-ca2835bbd6a1', 'finish_reason': 'stop', 'logprobs': None, 'normalized_finish_reason': 'stop'} id='lc_run--01a20c2b-0cec-752d-b497-e34f58f4ebe4-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 65, 'output_tokens': 170, 'total_tokens': 235, 'input_token_details': {'cache_read': 0}, 'output_token_details': {'reasoning': 67}}

"""


print("==================================工具=================================")


def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b


llm_with_tools = llm.bind_tools([multiply])

tool_call = llm_with_tools.invoke(
    [HumanMessage(content=f"2 乘以 3 等于多少", name="Ronnie")]
)
print(tool_call)
