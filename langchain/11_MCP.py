"""
MCP
MCP (Model Context Protocol) 是由 Anthropic 推出的开放标准，用于便捷的将AI应用连接外部系统。
搜索各种MCP服务：
https://modelscope.cn/mcp

找好自己想要使用的MCP服务后，就可以用LangChain来对接了。
首先，我们需要安装LangChain的MCP依赖库:
pip3.15 install langchain-mcp-adapters

另外，在LangChain中除了基本的服务器配置，还必须设置一个transport参数，指定MCP服务的通信方式，有两个可选值：
- stdio
- http或者streamable_http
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
# 3. 定义工具，用MCP获取工具
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():  # 这里必须用async修饰符，因为MCP是异步的
    # 3.1 定义MCP client
    client = MultiServerMCPClient(
        {
            "time-mcp": {
                "transport": "stdio",  # 指定MCP服务的通信方式，有两个可选值：- stdio，- http或者streamable_http（去MCP广场选择），stdio模式下Client会把这个MCP服务的脚本下载到本地，然后作为一个子进程运行。
                "args": ["-y", "time-mcp"],
                "command": "npx",
            }
        }
    )
    # 3.2.用client拉取tool
    tools = await client.get_tools()
    # 4. 创建Agent，绑定model和tools
    from langchain.agents import create_agent

    agent = create_agent(
        model=model,
        tools=tools,
    )

    # 5. 调用Agent,由于MCP的Tool是异步的，所以必须用ainvoke调用Agent，是异步调用
    from langchain.messages import HumanMessage

    response = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content="现在是什么时间"),
            ]
        },
    )

    print(response["messages"][-1].content)


import asyncio

asyncio.run(main())
