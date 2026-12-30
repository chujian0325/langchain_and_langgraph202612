"""
7. 记忆
对于智能体而言，记忆分为了两类：
- 短期记忆（short-term memory）:当前任务或会话的上下文（Working Memory 或 Session Memory）
- 长期记忆（long-term memory)：跨任务或会话的经验与知识（Persistent Memory）

由于短期记忆通常生命周期是当前会话，所以我们也可以称为会话记忆。Agent的会话记忆通常包含三部分：
- 对话历史
- 查询结果
- 任务状态
对于简单的Agent来说，只用考虑会话历史就可以了。对于复杂的Agent来说，需要考虑查询结果和任务状态。

LangChain提供了自动化的记忆管理方案：
- 首先，LangChain把会话记忆（也就是Messages列表）记录在AgentState中：
- 每一次与AI的交互都会生成一个快照，记录为一个AgentStateSnapshot，记录当前会话的状态。把同一会话的所有AgentStateSnapshot组合在一起，就是完整的会话历史了。
- 为了区分不同的会话记忆，不同会话需要设定各自的thread_id，相同会话则使用相同thread_id
- 向Agent发起会话时必须指定自己的thread_id以唤起对应的会话记忆

在LangChain中，所有的AgentStateSnapshot都是通过Checkpointer对象来保存的，Checkpointer有很多不同的实现：
- InMemorySaver：基于内存存储，重启后数据丢失
- SqliteSaver：基于sqlite数据库存储
- PostgreSaver：基于PostgreSql数据存储

接下来，我们以LangChain提供的基于内存的InMemorySaver为例来演示会话记忆。
"""

""" """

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

# 4. 创建Agent，绑定model和tools，并指定Checkpointer
from langchain.agents import create_agent

# langchain提供的checkpointer的默认实现，基于内存存储
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=InMemorySaver(),  # 创建智能体时指定checkpointer，LangChain会自动帮我们管理历史会话记忆
)


# 5. 调用Agent，要能查询记忆，必须携带thread_id，作为会话标识
from langchain.messages import HumanMessage

# 设定thread_id，作为会话标识
config = {"configurable": {"thread_id": "thread_1"}}

response = agent.invoke(
    {
        "messages": [
            HumanMessage(content="12个苹果，分给4个人，每个人分几个"),
        ]
    },
    config,  # 调用时添加thread_id，区分不同会话
)

print(response["messages"][-1].content)
