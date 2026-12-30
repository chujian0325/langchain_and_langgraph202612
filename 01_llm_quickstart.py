from dotenv import load_dotenv
import os

from openai import OpenAI
from llm import LLM

load_dotenv()  # 读同目录 .env：DASHSCOPE_API_KEY / ALI_BASE_URL

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("ALI_BASE_URL"),
)

messages = [
    {"role": "user", "content": "Hi"},
]

system = "你说话的样子就像领英上的网红博主"

response = LLM(client=client, messages=messages, system=system)
print(response.output_text)
