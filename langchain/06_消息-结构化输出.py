"""
有时候我们需要让模型输出固定结构的数据，例如JSON，这样我们就能拿到JSON，转为对象。

而在LangChain中，只需要非常简单的配置即可让模型的输出按照我们的规定，直接转为对象。步骤为：
- 1.读取环境变量
- 2.初始化普通模型
- 3.定义Pydantic BaseModel类，约束输出结果
- 4.用模型绑定BaseModel
- 5.调用模型，完成结构化输出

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

# 3. 定义 BaseModel 类，用来约束模型的输出，同时封装模型要输出的数据
from pydantic import BaseModel, Field


class CapitalInfo(BaseModel):
    name: str = Field(description="The name of che capital")
    location: str = Field(description="The location of che capital")
    vibe: str = Field(description="The vibe of che capital")
    economy: str = Field(description="The economy source of che capital")


# 4.将BaseModel类与模型绑定，要求输出结构化结果
model_with_structured_output = model.with_structured_output(schema=CapitalInfo) # schema 约束，=CapitalInfo 要求输出CapitalInfo结构化结果

# 5.调用模型
response = model_with_structured_output.invoke(
    [
        HumanMessage("你是科幻小说作家，帮我创造月球首都城市背景。"),
    ]
)

print(type(response))  # <class '__main__.CapitalInfo'>
print(response)
"""
name='静海市（Selene Prime）' location='月球正面，静海盆地边缘，毗邻阿波罗11号着陆遗址' vibe='庄严、冷峻、高度秩序化，但暗藏阶层裂痕与独立运动' economy='氦-3能源、月球稀土、太空制造、数据主权、旅游与朝圣经济'
"""
