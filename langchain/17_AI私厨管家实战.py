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
# https://docs.langchain.com/oss/python/integrations/tools/tavily_search
# from langchain_tavily import TavilySearch
# web搜索工具，使用tavily作为web搜索工具 网站打不开，换一个

# web_search = TavilySearch(max_results=5, topic="general")


# 使用pip3.15 install langchain-agentsearch
from langchain_agentsearch import AgentSearchTool

search_tool = AgentSearchTool(mode="free")


# 4.添加记忆管理

from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

# 连接sqlite3数据库
conn = sqlite3.connect("sichuguanjia.db", check_same_thread=False)
# 初始化checkpointer
checkpointer = SqliteSaver(conn)
# 自动建表
checkpointer.setup()

# 5. 定义Agent,绑定model和工具


from langchain.agents import create_agent

# 创建系统提示词
system_prompt = """
你是一名私人厨师。食材清单
收到用户提供的食材照片或清单后，请按以下流程操作:
1.识别和评估食材:若用户提供照片，首先辨识所有可见食材。基于食材的外观状态，评估其新鲜度与可用量，整理出一份“当前可用
2.智能食谱检索:优先调用 web search工具，以“可用食材清单"为核心关键词，查找可行菜谱。
3.多维度评估与排序:从营养价值和制作难度两个维度对检索到的候选食谱进行量化打分，并根据得分排序，制作简单且营养丰富的排
名靠前。
4.结构化方案输出;把排序后的食谱整理为一份结构清晰的建议报告，要包含食谱信息、得分、推荐理由、食谱的参考图片，帮助用户
快速做出决策。
请严格按照流程，优先调用 web_search 工具搜索食谱，搜索不到的情况下才能自己发挥
"""

agent = create_agent(
    model=model,
    tools=[search_tool],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)
# 6. 调用Agent
from langchain.messages import HumanMessage

# 多模态图片消息
multimodal_message = HumanMessage(
    [
        {"type": "text", "text": "请帮我看看这些食材能做什么"},
        {
            "type": "image",
            "url": "https://img.freepik.com/free-photo/arrangement-different-foods-organized-fridge_23-2149099882.jpg",
        },
    ]
)

config = {"configurable": {"thread_id": "6"}}

# response = agent.invoke({"messages": [multimodal_message]}, config)
response = agent.invoke(
    {"messages": [HumanMessage("我想要第三道菜，请详细说明")]}, config
)

# 友好打印
for message in response["messages"]:
    message.pretty_print()
