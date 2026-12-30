"""
注意：
- LangGraph会自动托管Agent的记忆，因此代码中不用自己添加checkpointer！
- LangGraph自带Restful的API接口，我们只要定义好Agent就可以，其它不用管

安装 pip3.15 install -U "langgraph-cli[inmem]"
配置langgraph.json，其中的agent配置格式为：[Agent文件路径]:[Agent变量名]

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
# 使用pip3.15 install langchain-agentsearch
from langchain_agentsearch import AgentSearchTool

search_tool = AgentSearchTool(mode="free")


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
)
