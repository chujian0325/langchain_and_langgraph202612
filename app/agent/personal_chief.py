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


# 4.添加记忆
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from pathlib import Path

# 连接sqlite（用绝对路径，避免受启动目录影响）
DB_DIR = Path(__file__).resolve().parent.parent.parent / "db"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "personal_chief.db"
connection = sqlite3.connect(str(DB_PATH), check_same_thread=False)
# 初始化checkpointer
checkpointer = SqliteSaver(connection)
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
    checkpointer=checkpointer,  # 记忆
    system_prompt=system_prompt,
)


from app.common.logger import logger  # 日志记录
from langchain.messages import HumanMessage, AIMessage, AIMessageChunk


# 流式对话
async def search_recipes(prompt: str, image: str, thread_id: str):
    """调用agent搜索食谱"""
    logger.info(f"[用户]: {prompt}, image: {image}, thread_id: {thread_id}")
    try:
        # 判断是否有图片，封装不同格式的消息
        if not image or image.strip() == "":
            message = HumanMessage(content=prompt)
        else:
            message = HumanMessage(
                content=[
                    {"type": "image", "url": image},
                    {"type": "text", "text": prompt},
                ]
            )

        # 流式调用Agent
        for chunk, metadata in agent.stream(
            {"messages": [message]},
            {"configurable": {"thread_id": thread_id}},
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                # 模型吐一个字，就往下送一个字，而不是等模型吐完整个结果再送
                yield chunk.content # `yield` 是 Python 的生成器（generator）关键字，作用是「**产出一个值，然后暂停，等下一次被调用时接着往下跑**」，而不是像 `return` 那样直接结束函数。

    except Exception as e:
        logger.error(f"\n[错误]: {str(e)}")
        yield "信息检索失败，试试看手动输入食物列表？"


# 清空会话
def clear_messages(thread_id: str):
    """清空会话"""
    logger.info(f"清空历史消息，thread_id: {thread_id}")
    checkpointer.delete_thread(thread_id)


# 查询会话历史
def get_messages(thread_id: str) -> list[dict[str, str]]:
    """获取会话历史"""
    logger.info(f"获取历史消息，thread_id: {thread_id}")

    # 根据 thread_id 查询 checkpoint
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})

    # 如果不存在，返回空列表
    if not checkpoint:
        return []

    # 安全获取 messages
    channel_values = checkpoint.get("channel_values")
    if not channel_values:
        return []

    messages = channel_values.get("messages", [])
    if not messages:
        return []

    # 转换消息格式
    result = []
    for msg in messages:
        if not msg.content:
            continue

        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})

    return result
