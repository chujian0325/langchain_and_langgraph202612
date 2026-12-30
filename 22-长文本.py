"""
1. 读取本地文本文件
2. 文本切分（RecursiveCharacterTextSplitter），得到多个 chunk
3. 定义 State 结构：原文分片、分片摘要列表、最终摘要
4. 节点 1：文本分割节点，输出 chunks
5. 条件路由函数：拿到 chunks，用 `Send` 动态派发任务给「分片摘要节点」
6. 节点 2：分片摘要节点，接收单段文本，生成小段摘要
7. 节点 3：归约节点，收集全部小段摘要，合并成最终大摘要
8. 构建图、编译、invoke
"""
# pip3.15 install langgraph langchain-openai langchain-text-splitters

import os
import operator
from typing import Annotated, List
from typing_extensions import TypedDict
from langgraph.graph import START, StateGraph, END
from langgraph.constants import Send
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


# 读取保存在本地文件中的API密钥
with open("Openai_api_key.txt", "r") as f:
    OPENAI_API_KEY = f.read().strip()  # strip() 去除密钥前后换行、空格，避免认证失败
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# 初始化大模型，使用阿里云通义兼容OpenAI接口
llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    temperature=0,  # temperature=0，输出更稳定、确定性高，适合摘要任务
)

# -------------------------- Prompt 提示词模板 --------------------------
# Map阶段：对单个文本分片做摘要
map_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是文本摘要助手。对下面这段文字做简短摘要，保留关键情节。"),
        ("human", "{chunk_text}"),
    ]
)

# Reduce阶段：把所有分片摘要合并、浓缩成一份完整摘要
reduce_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "把下面多条分段摘要融合成一份连贯、精简的全文摘要，不要重复。"),
        ("human", "{summaries}"),
    ]
)


# -------------------------- State 状态定义 --------------------------
# 父图全局状态
class OverallState(TypedDict):
    chunks: List[str]  # 切分后的全部文本分片列表
    chunk_summaries: Annotated[List[str], operator.add]  # 各个分片生成的摘要列表
    # reducer: operator.add，并行节点返回的列表自动拼接在一起
    final_summary: str  # 最终合并后的全文摘要


# 单个分片任务的局部状态（Send派发子任务时使用，只需要传入单段文本）
class ChunkState(TypedDict):
    chunk_text: str


# -------------------------- 节点定义 --------------------------
def split_text_node(state: OverallState):
    """
    节点1：文本读取 + 文本切分
    作用：读取长文本文件，使用递归字符分割器拆分成多个短分片，解决LLM上下文窗口限制
    """
    # 读取本地西游记文本
    with open("xiyouji-part1.txt", "r", encoding="utf-8") as f:
        full_text = f.read()

    # 递归文本分割器，优先按换行、段落、句子切割
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # 每个分片最大字符数
        chunk_overlap=50,  # 分片之间重叠50字符，防止上下文断裂丢失信息
    )
    chunks = splitter.split_text(full_text)
    return {"chunks": chunks}


def map_summarize_chunk(state: ChunkState):
    """
    节点2：Map阶段节点（分片摘要）
    每一个分片都会单独启动一次这个节点，并行执行
    输入：单段文本chunk_text
    输出：该分片的摘要，放到chunk_summaries列表
    """
    prompt = map_prompt.invoke({"chunk_text": state["chunk_text"]})
    resp = llm.invoke(prompt)
    return {"chunk_summaries": [resp.content]}


def reduce_merge(state: OverallState):
    """
    节点3：Reduce阶段节点（归约合并）
    等待所有并行的分片摘要全部完成之后，才执行这个节点
    把所有分片摘要汇总，交给大模型融合成最终摘要
    """
    # 把所有分片摘要用换行拼接起来
    joined_summaries = "\n".join(state["chunk_summaries"])
    prompt = reduce_prompt.invoke({"summaries": joined_summaries})
    resp = llm.invoke(prompt)
    return {"final_summary": resp.content}


def dispatch_chunks(state: OverallState):
    """
    条件路由函数：动态派发任务
    根据chunks数量，自动生成多个Send，每个分片对应一个map_summarize_chunk任务
    重点：任务数量是运行时动态决定，不是写死固定分支
    """
    return [Send("map_summarize_chunk", {"chunk_text": c}) for c in state["chunks"]]


# -------------------------- 构建Graph --------------------------
builder = StateGraph(OverallState)
# 注册节点
builder.add_node("split_text_node", split_text_node)
builder.add_node("map_summarize_chunk", map_summarize_chunk)
builder.add_node("reduce_merge", reduce_merge)

# 流程连线
builder.add_edge(START, "split_text_node")  # 起点 → 文本切分节点

# 条件边：切分完成后，进入派发逻辑，并行启动多个分片摘要任务
builder.add_conditional_edges(
    "split_text_node", dispatch_chunks, ["map_summarize_chunk"]
)

# 所有并行map任务全部跑完，统一流向归约节点reduce_merge
builder.add_edge("map_summarize_chunk", "reduce_merge")
builder.add_edge("reduce_merge", END)  # 合并完成 → 结束

# 编译图
graph = builder.compile()

# 调用执行
result = graph.invoke({})
print("==== 最终全文摘要 ====")
print(result["final_summary"])
