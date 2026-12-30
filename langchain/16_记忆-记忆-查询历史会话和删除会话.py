"""
总结消息实现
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

# 4. 创建Agent，绑定model和tools，并指定Checkpointer
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.runnables import RunnableConfig

# 初始化checkpointer
checkpointer = InMemorySaver()
# 初始化中间件
middleware = SummarizationMiddleware(
    model=model, #model 传入已经实例化好的模型，不是字符串！
    trigger=("messages", 3),  #  触发时机，当消息数超过3时，进行总结
    keep=("messages", 1),  #  保留的会话数，超过2条
)
# 2. 创建Agent，设置middleware和checkpointer
agent = create_agent(
    model=model,
    tools=[],
    middleware=[middleware],
    checkpointer=checkpointer,
)


# 5. 调用Agent，要能查询记忆，必须携带thread_id，作为会话标识
from langchain.messages import AIMessage, HumanMessage

# 设定thread_id，作为会话标识
config: RunnableConfig = {"configurable": {"thread_id": "3"}}

# 制造长会话历史
agent.invoke({"messages": HumanMessage(content="你好，我是虎哥.")}, config)
agent.invoke({"messages": HumanMessage(content="我最喜欢的运动是乒乓")}, config)
agent.invoke({"messages": HumanMessage(content="我最喜欢的动物是猫猫")}, config)

response = agent.invoke(
    {"messages": HumanMessage(content="你还记得我吗？")},
    config,  # 调用时添加thread_id，区分不同会话
)

# for message in response["messages"]:
    # message.pretty_print()

# 6. 查询历史会话（查最新的快照）:aget_state只能拿到最新快照。
async def getSnaps():
    messageList = []
    snapshot =  await agent.aget_state(config)
    # print(snapshot)
    messages = snapshot.values.get("messages", [])

    for message in messages:
        role = ''
        # message.pretty_print()
        if isinstance(message, HumanMessage):
            role= "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        messageList.append({'role': role, 'content': message.content})
    print(messageList)
import asyncio

asyncio.run(getSnaps())


# 删除会话，就不是删最新的，而是要把所有的快照都删除，这就要由 Checkpointer 负责了。Checkpointer中提供了 adelete_thread()，可以删除指定 thread_id 的全部 Checkpoint：
# thread_id = config["configurable"]["thread_id"]
# await checkpointer.adelete_thread('3')
    

