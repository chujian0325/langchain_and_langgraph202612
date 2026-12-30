from operator import add
from typing_extensions import TypedDict
from typing import List, Optional, Annotated


# LOG的结构（TypedDict，只是类型定义，不是类！）
class Log(TypedDict):
    id: str
    question: str
    docs: Optional[List]
    answer: str
    grade: Optional[int]
    grader: Optional[str]
    feedback: Optional[str]


# ---------------- 子图1：故障分析子图 ----------------
from langgraph.graph import StateGraph, START, END


class FailureAnalysisState(TypedDict):
    cleaned_logs: List[Log]
    failures: List[Log]
    fa_summary: str
    processed_logs: List[str]


# 子图输出，只向外暴露这两个字段
class FailureAnalysisOutputState(TypedDict):
    fa_summary: str
    processed_logs: List[str]


def get_failures(state: FailureAnalysisState):
    """获取包含失败grade的日志"""
    cleaned_logs = state["cleaned_logs"]
    failures = [log for log in cleaned_logs if "grade" in log]
    return {"failures": failures}


def generate_fa_summary(state: FailureAnalysisState):
    """生成故障摘要"""
    failures = state["failures"]
    fa_summary = "Poor quality retrieval of Chroma documentation"
    return {
        "fa_summary": fa_summary,
        "processed_logs": [
            f"failure-analysis-on-log-{failure['id']}" for failure in failures
        ],
    }


fa_builder = StateGraph(FailureAnalysisState, output=FailureAnalysisOutputState)
fa_builder.add_node("get_failures", get_failures)
fa_builder.add_node("generate_fa_summary", generate_fa_summary)

fa_builder.add_edge(START, "get_failures")
fa_builder.add_edge("get_failures", "generate_fa_summary")
fa_builder.add_edge("generate_fa_summary", END)
fa_graph = fa_builder.compile()


# ---------------- 子图2：问题摘要子图 ----------------
class QuestionSummarizationState(TypedDict):
    cleaned_logs: List[Log]
    qs_summary: str
    report: str
    processed_logs: List[str]


class QuestionSummarizationOutputState(TypedDict):
    report: str
    processed_logs: List[str]


def generate_qs_summary(state: QuestionSummarizationState):
    cleaned_logs = state["cleaned_logs"]
    summary = "问题集中在 ChatOllama 和 Chroma 矢量存储的使用上。"
    return {
        "qs_summary": summary,
        "processed_logs": [f"summary-on-log-{log['id']}" for log in cleaned_logs],
    }


def send_to_slack(state: QuestionSummarizationState):
    qs_summary = state["qs_summary"]
    report = "foo bar baz"
    return {"report": report}


qs_builder = StateGraph(
    QuestionSummarizationState, output=QuestionSummarizationOutputState
)
qs_builder.add_node("generate_qs_summary", generate_qs_summary)
qs_builder.add_node("send_to_slack", send_to_slack)

qs_builder.add_edge(START, "generate_qs_summary")
qs_builder.add_edge("generate_qs_summary", "send_to_slack")
qs_builder.add_edge("send_to_slack", END)
qs_graph = qs_builder.compile()


# ---------------- 父图（EntryGraph）并行调度两个子图 ----------------
class EntryGraphState(TypedDict):
    raw_logs: List[Log]
    cleaned_logs: List[Log]
    fa_summary: str
    report: str
    processed_logs: Annotated[List[str], add]  # 并行两个子图都会返回这个key，add做拼接


def clean_logs(state: EntryGraphState):
    raw_logs = state["raw_logs"]
    cleaned_logs = raw_logs
    return {"cleaned_logs": cleaned_logs}


entry_builder = StateGraph(EntryGraphState)
entry_builder.add_node("clean_logs", clean_logs)
# 把编译好的子图直接作为节点加入父图
entry_builder.add_node("question_summarization", qs_graph)
entry_builder.add_node("failure_analysis", fa_graph)

# 并行分支：clean_logs 完成后，同时跑两个子图
entry_builder.add_edge(START, "clean_logs")
entry_builder.add_edge("clean_logs", "failure_analysis")
entry_builder.add_edge("clean_logs", "question_summarization")
entry_builder.add_edge("failure_analysis", END)
entry_builder.add_edge("question_summarization", END)

graph = entry_builder.compile()


# 构造测试日志（TypedDict只用字典！）
question_answer: Log = {
    "id": "1",
    "question": "我如何导入Chatollama?",
    "docs": None,
    "answer": "要导入Chatollama, 请使用: from langchain_community.chat_models import ChatOllama.",
    "grade": None,
    "grader": None,
    "feedback": None,
}

question_answer_feedback: Log = {
    "id": "2",
    "question": "我如何使用Chroma向量存储?",
    "docs": None,
    "answer": "要用chroma, 请定义: rag chain = create_retrieval_chain(retriever, question answer_chain).",
    "grade": 0,
    "grader": "文档相关性召回",
    "feedback": "检索到的文档讨论了向量存储的一般概念，但没有具体涉及Chroma。",
}

raw_logs = [question_answer, question_answer_feedback]

# 运行
res = graph.invoke({"raw_logs": raw_logs})
from pprint import pprint

pprint(res)

"""
{'cleaned_logs': [{'answer': '要导入Chatollama, 请使用: from '
                             'langchain_community.chat_models import '
                             'ChatOllama.',
                   'docs': None,
                   'feedback': None,
                   'grade': None,
                   'grader': None,
                   'id': '1',
                   'question': '我如何导入Chatollama?'},
                  {'answer': '要用chroma, 请定义: rag chain = '
                             'create_retrieval_chain(retriever, question '
                             'answer_chain).',
                   'docs': None,
                   'feedback': '检索到的文档讨论了向量存储的一般概念，但没有具体涉及Chroma。',
                   'grade': 0,
                   'grader': '文档相关性召回',
                   'id': '2',
                   'question': '我如何使用Chroma向量存储?'}],
 'fa_summary': 'Poor quality retrieval of Chroma documentation',
 'processed_logs': ['failure-analysis-on-log-1',
                    'failure-analysis-on-log-2',
                    'summary-on-log-1',
                    'summary-on-log-2'],
 'raw_logs': [{'answer': '要导入Chatollama, 请使用: from '
                         'langchain_community.chat_models import ChatOllama.',
               'docs': None,
               'feedback': None,
               'grade': None,
               'grader': None,
               'id': '1',
               'question': '我如何导入Chatollama?'},
              {'answer': '要用chroma, 请定义: rag chain = '
                         'create_retrieval_chain(retriever, question '
                         'answer_chain).',
               'docs': None,
               'feedback': '检索到的文档讨论了向量存储的一般概念，但没有具体涉及Chroma。',
               'grade': 0,
               'grader': '文档相关性召回',
               'id': '2',
               'question': '我如何使用Chroma向量存储?'}],
 'report': 'foo bar baz'}
"""
