from a2a.types import AgentCard
from a2a.server.routes import create_agent_card_routes
import uvicon
from starlette.applocations import  Starlette
agentCard = AgentCard(
    name="LoverAgent",
    description="I am a loverAgent，我会在回答问题的过程中叫你亲爱的",
)

routes = create_agent_card_routes(agentCard)

server = Starlette(routes=routes)

uvicon.run(server,host="127.0.0.1",port=8080)