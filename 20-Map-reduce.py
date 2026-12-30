import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 输入阿里云的sk
_set_env("OPENAI_API_KEY")

from langchain_openai import ChatOpenAI
from langgraph.constants import Send
from langgraph.graph import END, StateGraph, START
import operator
from typing import Annotated
from typing_extensions import TypedDict
from pydantic import BaseModel


# ========= Prompt 提示词 =========
subjects_prompt = """Generate a list of 3 sub-topics that are all related to this overall topic: {topic}."""
joke_prompt = """Generate a joke about {subject}"""
best_joke_prompt = """Below are a bunch of jokes about {topic}. Select the best one! Return the ID of the best joke.
The ID starts at 0.
Jokes:
{jokes}
"""

# LLM 配置
model = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    temperature=0,
)


# Pydantic 结构化输出模型
class Subjects(BaseModel):
    subjects: list[str]


class BestJoke(BaseModel):
    id: int


class Joke(BaseModel):
    joke: str


# 全局状态
class OverallState(TypedDict):
    topic: str
    subjects: list
    jokes: Annotated[list, operator.add]  # 并行输出，用add做列表拼接
    best_selected_joke: str


# 节点1：生成3个子主题
def generate_topics(state: OverallState):
    prompt = subjects_prompt.format(topic=state["topic"])
    response = model.with_structured_output(Subjects).invoke(prompt)
    return {"subjects": response.subjects}


# 条件路由函数：Send 动态派发任务
def continue_to_jokes(state: OverallState):
    # 有多少个subject，就生成多少个Send，每一个独立跑generate_joke
    return [Send("generate_joke", {"subject": s}) for s in state["subjects"]]


# 子任务状态：只需要subject
class JokeState(TypedDict):
    subject: str


# 节点2：生成单条笑话
def generate_joke(state: JokeState):
    prompt = joke_prompt.format(subject=state["subject"])
    response = model.with_structured_output(Joke).invoke(prompt)
    return {"jokes": [response.joke]}


# 节点3：挑选最好笑的笑话
def best_joke(state: OverallState):
    jokes_text = "\n\n".join([f"【{i}】{j}" for i, j in enumerate(state["jokes"])])
    prompt = best_joke_prompt.format(topic=state["topic"], jokes=jokes_text)
    response = model.with_structured_output(BestJoke).invoke(prompt)
    selected_idx = response.id
    return {"best_selected_joke": state["jokes"][selected_idx]}


# 构建图
graph = StateGraph(OverallState)
graph.add_node("generate_topics", generate_topics)
graph.add_node("generate_joke", generate_joke)
graph.add_node("best_joke", best_joke)

graph.add_edge(START, "generate_topics")
# 条件边：生成主题之后，交给continue_to_jokes派发任务
graph.add_conditional_edges("generate_topics", continue_to_jokes, ["generate_joke"])
# 所有Send出来的generate_joke全部跑完，才会走到best_joke
graph.add_edge("generate_joke", "best_joke")
graph.add_edge("best_joke", END)

app = graph.compile()

# 流式运行
for chunk in app.stream({"topic": "玩具"}):
    print(chunk)
    print("-" * 40)

"""
{'generate_topics': {'subjects': ['益智玩具', '电子玩具', '毛绒玩具']}}
----------------------------------------
{'generate_joke': {'jokes': ['Why did the plush toy break up with the pillow? It needed a little more stuffing in the relationship!']}}
----------------------------------------
{'generate_joke': {'jokes': ['为什么电子玩具从不迷路？因为它自带“导航”——只不过总爱原地打转。']}}
----------------------------------------
{'generate_joke': {'jokes': ['Why did the 益智玩具 (puzzle toy) stay calm during the crisis? Because it knew how to piece things together!']}}
----------------------------------------
{'best_joke': {'best_selected_joke': 'Why did the 益智玩具 (puzzle toy) stay calm during the crisis? Because it knew how to piece things together!'}}
"""

## 重点理解 Send 的用法
# return [Send("generate_joke", {"subject": s}) for s in state["subjects"]]

"""
- `Send(节点名, 传入该节点的局部状态)`
- 每一个 Send，都会独立启动一份 `generate_joke`，传入自己单独的 `subject`
- 每个 `generate_joke` 返回 `{"jokes": [xxx]}`
- `jokes` 字段带了 `Annotated[list, operator.add]`，多个并行返回的列表自动合并
- **所有 Send 产生的任务全部执行完成，才会往下走 best_joke**

> 
> 这就是 LangGraph 经典 Map-Reduce：
> Map = Send 批量分发任务
> Reduce = 等待全部结果回来，汇总后统一处理

"""
