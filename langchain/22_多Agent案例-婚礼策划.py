# pip3.15 install langchain-mcp-adapters
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_community.utilities import SQLDatabase
from langchain.agents import AgentState
from langchain_agentsearch import AgentSearchTool

from langchain.tools import tool
from langchain.tools import ToolRuntime
from langchain.messages import HumanMessage, ToolMessage
from langgraph.types import Command
from langchain.agents import create_agent

from dotenv import load_dotenv
import os
import asyncio

load_dotenv()  # 读取同目录 .env
api_key = os.getenv("DASHSCOPE_API_KEY")
base_url = os.getenv("ALI_BASE_URL")
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3.8-max",
    model_provider="openai",
    api_key=api_key,
    base_url=base_url,
    temperature=0.5,
)


# ========== 场地 agent（同步，模块级即可创建）==========
# 定义工具
search_tool = AgentSearchTool(mode="free")
# 创建 Venue agent
venue_agent = create_agent(
    model=model,
    tools=[search_tool],
    system_prompt="""
    你是场地专家，你在指定的位置搜索满足要求的场地。
    你不能再追问任何后续问题，你必须根据以下标准找到最佳的场地选择：
    - 价格（最低）
    - 容量（完全匹配）
    - 评价（最高）
    您可能需要进行多次搜索以迭代地找到最佳选项。
    """
)


# ========== 歌单 agent：用 SQL 工具查 Chinook 数据库 ==========
# 用脚本文件自身位置拼绝对路径，不依赖运行时 cwd（从哪个目录跑都能找到）
from pathlib import Path
DB_PATH = Path(__file__).resolve().parent / "resources" / "Chinook.db"
db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

@tool
def query_playlist_db(query: str) -> str:
    """Query the database for playlist information"""
    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"

# 歌单 agent：把 SQL 查询工具挂给它
playlist_agent = create_agent(
    model=model,
    tools=[query_playlist_db],
    system_prompt="""
    你是歌单策划Agent。使用 query_playlist_db 查询 Chinook 数据库
    （Track、Genre、PlaylistTrack、Playlist 等表），根据用户要求的音乐风格挑选合适的曲目。
    只返回你选出的曲目清单，不要编造数据库里不存在的歌曲。
    """,
)


# ========== 主 Agent 的 State ==========
# 记录婚礼风格有关的信息：人数、音乐风格、出发地、举办地
class WeddingState(AgentState):
    origin: str         # 起点
    destination: str    # 目的地
    guest_count: str    # 宾客数量
    genre: str          # 婚礼风格

# 当 AI 通过与用户聊天获取这些信息后，调用该tool更新到state中
@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> str:
    """当你询问用户，知道下列所有值时更新State：origin、destination、guest_count、genre"""
    return Command(update={
        "origin": origin, # 出发地
        "destination": destination, # 目的地
        "guest_count": guest_count, # 宾客数量
        "genre": genre, # 婚礼风格
        "messages": [ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)]}
        )


# ========== 把三个 Subagent 包装成协调员可调用的 Tool ==========
# travel_agent 依赖异步 MCP，在下面的 async main 里创建，这里先声明为全局占位
travel_agent = None

@tool
async def search_flights(runtime: ToolRuntime) -> str:
    """旅行Agent搜索飞往理想婚礼地点的航班."""
    origin = runtime.state["origin"]
    destination = runtime.state["destination"]

    content = f"查询从{origin}到{destination}的航班"
    response = await travel_agent.ainvoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content

@tool
def search_venues(runtime: ToolRuntime) -> str:
    """场地Agent根据给定的地点和宾客数量寻找最佳的婚礼场地."""
    destination = runtime.state["destination"]
    capacity = runtime.state["guest_count"]

    content = f"在{destination}寻找适合{capacity}宾客的婚礼场地"
    response = venue_agent.invoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content

@tool
def suggest_playlist(runtime: ToolRuntime) -> str:
    """播放列表Agent根据类型风格策划完美的播放列表."""
    genre = runtime.state["genre"]

    content = f"策划符合{genre}风格的婚礼播放列表的曲目"
    response = playlist_agent.invoke({"messages": [HumanMessage(content)]})
    return response['messages'][-1].content


# ========== 组装并运行 ==========
async def main():
    global travel_agent

    # 旅行agent要查询机票信息，需要Time和Kiwi两个MCP服务。
    # MCP客户端，包含Time、Kiwi两个MCP
    client = MultiServerMCPClient(
        {
            "travel_server": {"transport": "http", "url": "https://mcp.kiwi.com"},
            "time": {
                "transport": "stdio",
                "command": "uvx",
                "args": ["mcp-server-time", "--local-timezone=Asia/Shanghai"],
            },
        }
    )

    tools = await client.get_tools()

    # Travel agent
    travel_agent = create_agent(
        model=model,
        tools=tools,
        system_prompt="""
        你是一个旅行助手Agent。你为用户搜索到达婚礼地点的理想航班，您不能再追问任何后续问题。
        您必须根据以下标准找到最佳航班选择：
        - 价格（最低，经济舱）
        - 持续时间（最短）
        - 日期（您认为在该地点举行婚礼的最佳时间）
        为了使事情变得简单，只寻找一张票，单程。
        你不会得到额外的信息，只有出发地和目的地。你的工作是批判性地思考最佳选择。
        一旦你找到了最好的选项，让用户知道你的候选列表。
        调用搜索航班工具时，如果是地点在中国，需要使用zh-cn作为Locale参数。
        """,
    )

    # 主Agent（协调员）：把4个Tools都注册给它
    coordinator = create_agent(
        model=model,
        tools=[search_flights, search_venues, suggest_playlist, update_state],
        state_schema=WeddingState,
        system_prompt="""
        你是婚礼协调员。你负责与用户沟通，找到更新状态所需的所有信息，并更新到state。
        一旦完成，你就可以委派任务了。将查找航班、搜索场地和策划播放列表的任务委派给您的专家Agent。
        当你收到他们的答案，为我设计一场完美的婚礼方案。
        """
    )

    response = await coordinator.ainvoke(
        {
            "messages": [
                HumanMessage(content="我要办婚礼：从北京出发，目的地上海，宾客100人，音乐风格流行。请更新状态并安排航班、场地和歌单。"),
            ]
        }
    )

    for message in response["messages"]:
        message.pretty_print()


asyncio.run(main())
