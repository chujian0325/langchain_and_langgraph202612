安装依赖
pip3.15 install -U langgraph
![alt text](image-1.png)

# 图

## state

state就是节点与节点之间进行通信的数据流
状态用作图中所有节点和边的输入模式，
使用python的typing模块的TypedDict来定义state的格式

```python
from typing_extensions import TypedDict

class State(TypedDict):
    graph_state: str #  定义graph_state属性，类型为str
```

## 节点:

节点的输入和输出都是state，节点通过修改state来改变图的状态

节点是python函数，接受一个state作为输入，并返回一个新的state
第一个参数是state，由于状态是具有上述架构的TypedDict，因此每个节点可以使用state['graph_state']访问键graph_state
每个节点都会返回graph_state的新值，以及一个可选的extra_field

1. 节点是图中的基本单元，代表一个具体的功能或操作
2. 每个节点负责完成一项特定任务(如查询数据、生成文本、做决策等)
3. 节点接收输入，处理后产生输出
4. 可以是简单的函数、API调用、LLM调用或其他复杂操作

```python
def node1(state: State):
    print('--------Node1----------')
    return{
        "graph_state": state["graph_state"] + "我很",
    }
def node2(state: State):
    print('--------Node2----------')
    return{
        "graph_state": state["graph_state"] + "高兴",
    }
def node3(state: State):
    print('--------Node3----------')
    return{
        "graph_state": state["graph_state"] + "悲伤",
    }
```

## 边

边连接节点，

- 如果想要始终从例如node1到node2，则使用普通边
- 如果想要可选地从node1到node2，则使用条件边，条件边是基于某种逻辑返回下一个要访问的节点的函数

```python
# 导入 python 内置随机库，用来生成随机小数，实现随机路由。
import random
# `Literal` 是类型注解工具。
# `Literal["node2", "node3"]` 的意思：这个函数返回值只能是字符串 `"node2"` 或者 `"node3"`，不能是别的内容
from typing import Literal

def decide_mode(state: State) -> Literal["node2", "node3"]: # Literal["node2", "node3"]： 声明函数返回值只能是 `node2` / `node3`

    # 通常我们会使用状态来决定下一个要访问的节点
    user_input = state["graph_state"]

    # 在这里我们在节点2,3之间随机选择一个节点
    if random.random() < 0.5:
        # 50%的概率返回node2，下一步流转到名字叫 `node2` 的节点
        return "node2"

    else:
        # 50%的概率返回node3
        return "node3"
```

## 图构造

现在我们根据上面定义的组件构建图形，`StateGraph类`是我们可以用的图形类。
首先，我们使用上面定义的`State `类初始化 StateGraph。
然后，我们添加节点和边。
我们使用`START节点`将用户输入发送到图形，以指示从哪里开始我们的图形。
`END节点`是一个代表终端节点的特殊节点。
最后，我们`编译我们的图表`，对图表结构进行一基本检查。
我们可以将图表可视化为图。

1. 图是节点及其连接关系的集合，代表整个工作流程
2. 定义了信息如何从一个节点流向另一个节点:
3. 可以是线性的(A一B一C)或包含分支、循环的复杂结构
4. 控制整个应用的执行流程和逻辑

```python

from langgraph.graph import StateGraph, START, END

#搭建图
builder = StateGraph(State)

# 添加节点
builder.add_node("node1", node1)
builder.add_node("node2", node2)
builder.add_node("node3", node3)

#添加边，逻辑
builder.add_edge(START, "node1") # 从START节点到node1节点
# 添加条件边
builder.add_conditional_edges("node1", decide_mode) # 从node1节点到node2或node3节点
builder.add_edge("node2", END) # 从node2节点到END节点
builder.add_edge("node3", END) # 从node3节点到END节点

#编译图形
graph = builder.compile()

```

## 图调用

编译后的图实现了runnable协议。
这提供了执行LangChain组件的标准方法。
`invoke`是此接口中的标准方法之一。
输入是一个字典{"graph_state”:"你好"}，它设置了图状态字典的初始值。
调用invoke时，图形从START 节点开始执行。
它按顺序遍历定义的节点(node1、node2、node3)。
条件边将使用50/50决策规则从节点1遍历到节点2或3。
每个节点函数接收当前状态并返回一个新值，该新值将覆盖图形状态。
执行继续，直到到达END节点。

```python
result = graph.invoke({"graph_state": "你好"})
print("\n最终结果：", result)
```

---Node 1---
---Node 3---
{'graph_state':‘你好我很悲伤!'}
`invoke` 同步运行整个图。
它会等待每个步骤完成后再转到下一个步骤。
它会在所有节点执行完毕后返回图的最终状态。
在本例中 随机输出
"""
--------Node1----------
--------Node3----------
{'graph_state': '你好我很悲伤'}
或者
--------Node1----------
--------Node2----------
{'graph_state': '你好我很高兴'}
"""

# 链

回顾

    我们构建了一个包含节点、正常边和条件边的简单图。

目标

    现在，让我们构建一个包含4个概念的简单链:

1. 使用聊天消息作为我们的图状态
2. 在图形节点中使用 聊天模型
3. 将工具绑定到我们的聊天模型
4. 在图形节点中执行工具调用

链的示意图如下:
![alt text](image.png)

```bash
pip3.15 install --quiet -U langchain_openai langchain_core langgraph
```

## 消息

聊天模型可以使用`messages`，它可以捕获对话中的不同角色。
LangChain 支持各种消息类型,包括 `HumanMessage` 、 `AIMessage`、 `SystemMessage` 和 `ToolMessage`.
这些代表来自用户、来自聊天模型、用于聊天模型指导行为以及来自工具调用的消息。
让我们创建一个消息列表。
每条消息都可以提供以下几项:

1.  `content`-消息内容
2.  `name`-可选，消息作者
3.  `response_metadata` -可选，元数据字典(例如，通常由模型提供者为 AIMessages 填充)

```python
from pprint import pprint
from langchain_core.messages import AIMessage, HumanMessage

messages = [AIMessage(content=f"所以你说你在研究 FPV 无人机?", name="Model")]
messages.append(HumanMessage(content=f"是的,没错。", name="Ronnie"))
messages.append(AIMessage(content=f"太好了，你想了解什么?", name="Model"))
messages.append(HumanMessage(content=f"我想了解如何驾驶 FPV 无人机", name="Ronnie"))

for m in messages:
    m.pretty_print()


# 输出
"""

================================== Ai Message ==================================
Name: Model

所以你说你在研究 FPV 无人机?
================================ Human Message =================================
Name: Ronnie

是的,没错。
================================== Ai Message ==================================
Name: Model

太好了，你想了解什么?
================================ Human Message =================================
Name: Ronnie

我想了解如何驾驶 FPV 无人机

"""

```

## 聊天模型

聊天模型可以使用一系列消息作为输入，并支持消息流。例如，我们可以使用 `OpenAI`的聊天模型。

```python

import os, getpass

def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")
# 1. 设置环境变量名，运行后在弹窗输入你的sk密钥
_set_env ("OPENAI_API_KEY")


```

OPENAI\_ API_KEY:
我们可以加载一个聊天模型，并使用消息列表调用它。
我们可以看到结果是带有特定"response_metadata”的”AIMessage”。

```python

from langchain_openai import ChatOpenAI

# 初始化模型，带上base_url
llm = ChatOpenAI (
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

# 定义messages
messages = [("human", "你好，介绍一下自己")]
result = llm.invoke(messages) # 调用模型
# type(result)
print(result)


# 输出
"""
content='你好！我是通义千问，由阿里巴巴通义实验室研发的大语言模型。\n\n我可以帮你做很多事情，比如：\n\n- 回答问题、解释概念\n- 写作、润色、翻译\n- 编写和调试代码\n- 进行逻辑推理、数学计算\n- 提供学习、工作和生活中的建议\n- 帮你整理资料、总结长文、生成方案\n\n我的目标是成为一个有用、可靠、易于交流的 AI 助手。有什么我可以帮你的吗？' additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 170, 'prompt_tokens': 65, 'total_tokens': 235, 'completion_tokens_details': {'accepted_prediction_tokens': None, 'audio_tokens': None, 'reasoning_tokens': 67, 'rejected_prediction_tokens': None, 'text_tokens': 170}, 'prompt_tokens_details': {'audio_tokens': None, 'cache_write_tokens': None, 'cached_tokens': 0, 'image_tokens': None, 'text_tokens': 65}}, 'model_provider': 'openai', 'model_name': 'qwen3.8-max', 'system_fingerprint': None, 'id': 'chatcmpl-6c430628-644f-948b-82b2-ca2835bbd6a1', 'finish_reason': 'stop', 'logprobs': None, 'normalized_finish_reason': 'stop'} id='lc_run--01a20c2b-0cec-752d-b497-e34f58f4ebe4-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 65, 'output_tokens': 170, 'total_tokens': 235, 'input_token_details': {'cache_read': 0}, 'output_token_details': {'reasoning': 67}}

response_metadata是厂商给我们的消息，我们不需要关注

"""

```

## 工具

每当您想要模型与外部系统交互时，工具都很有用。
外部系统(例如API)通常需要特定的输入模式或有效负载，而不是自然语言。
例如，当我们将API绑定为工具时，我们让模型了解所需的输入模式。
该模型将根据用户的自然语言输入选择调用工具。
并且，它将返回遵循工具模式的输出。
许多LLM提供商支持工具调用，并且LangChain中的工具调用接口很简单。
您只需将任何Python function 传递到 ChatModel.bind_tools(function)中即可。
![alt text](image-2.png)

简单示例

```python
def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

llm_with_tools = llm.bind_tools([multiply])
```

如果我们传递一个输入，例如”2乘以3等于多少”，我们会看到返回一个工具调用。
工具调用具有与函数的输入模式以及要调用的函数名称相匹配的特定参数。

```python
{'arguments': '("a":2, "b":3}', 'name': 'multiply'}
```

```python
tool_call = llm_with_tools.invoke([HumanMessage(content=f"2 乘以 3 等于多少", name="Ronnie")])

```

tool_call.tool_calls

```python
"""
[{'name': 'multiply', 'args': {'a': 2, 'b': 3}, 'id': 'call_1a0e30730573421c9d362020', 'type': 'tool_call'}]
"""
```

## 使用消息作为状态

有了这些基础，我们现在可以在图形状态中使用 `messages`。
让我们将状态`MessagesState` 定义为具有单个键 `messages`的`TypedDict`。
`messages`只是一个消息列表，正如我们上面定义的(例如，`HumanMessage`等)。

```python
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage

class MessagesState(TypedDict):
    messages: list[AnyMessage]

```

## Reducer

现在，我们遇到了一个小问题!
正如我们所讨论的，每个节点都会为我们的状态键`messages`返回一个新值。但是，这个新值将`覆盖`之前的`messages` 值。
当我们的图表运行时，我们希望将消息`附加`到我们的 messages状态键，我们可以使用`reducer 函数`来解决这个问题。
Reducers允许我们指定如何执行状态更新。
如果没有指定 Reducer函数，则假定对键的更新应该覆盖它，正如我们之前所见。

**要附加消息，我们可以使用 `add_messages` Reducer，这可确保所有消息都附加到现有消息列表中。**
我们只需使用 `add_messages` 缩减函数作为元数据注释我们的 `messages` 键即可。

```python
from typing import Annotated
from langgraph.graph.message import add_messages

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

```

由于在图形状态下拥有消息列表非常常见，因此LangGraph有一个预构建的`MessagesState`!
`MessagesState` 定义为:

1. 使用预构建的单个`messages`键
2. 这是 `AnyMessage` 对象的列表
3. 它使用 `add_messages` 减速器
   我们通常会使用 `MessagesState`，因为它比定义自定义`TypedDict` 更简洁，如上所示。

```python
from langgraph.graph import MessagesState

class MessagesState(MessagesState):
    #添加除消息之外所需的任何键
    pass
```

下面的运行我们可以看到add_messages Reducer是如何独立工作的。

```python

#初始状态
initial_messages = [AIMessage(content="您好!我能为您做些什么?",name="Model"),
                    HumanMessage(content="我正在寻找有关 fpv 无人机的信息."，name="Ronnie”)
#要添加的新消息
new_message= AIMessage(content="当然，我可以帮忙。你具体对什么感兴趣?"，name="Model")
#测试
add_messages(initial_messages,new_message)
```

## 放在图中

现在，让我们将 `MessagesState`图表结合使用。

```python
from langgraph.graph import StateGraph, START, END

#节点
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

#建立图
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_edge(START, "tool_calling_llm")
builder.add_edge("tool_calling_llm", END)
graph = builder.compile()

messages = graph.invoke({"messages": HumanMessage(content="你好！")})
for m in messages['messages']:
    m.pretty.print()

```

=========Human Message=========
你好!
=========Ai Message=========
你好!有什么我可以帮助你的吗?

当LLM确定输入或任务需要该工具提供的功能时，它就会选择使用某个工具。

```python
messages = graph.invoke({"messages": HumanMessage(content="10乘9等于多少? ")})
for m in messages['messages']:
    m.pretty_print()
```

=========Human Message=========
10乘9等于多少?
=========Ai Message=========
Todl Calls:
multiply (call_c3xlyLocXR5eZKgxtoED1SnQ)
Call ID: call_c3XlyLOCXR50ZKgxtOED1SnQ
Args:
a: 10
b: 9

# 路由

回顾
我们构建了一个使用”消息”作为状态的图表和一个绑定工具的聊天模型。
我们看到图表可以: 1. 返回工具调用2. 返回自然语言响应

目标
我们可以将其视为路由器，聊天模型根据用户输入在直接响应或工具调用Agent进行路由。
这是一个代理的简单示例，其中LLM通过调用工具或直接响应来指导控制流。

为此，我们可以使用两个想法:
(1)添加一个将调用我们工具的节点。
(2)添加一个条件边，该边将查看聊天模型输出，并路由到我们的工具调用节点，或者如果没有执行任何工具调用，则直接结束。

```bash
pip3.15 install --quiet -U langchain_openai langchain_core langgraph
```

```python
import os, getpass
def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")

# 输入key
_set_env("OPENAI_API_KEY")
```

```python
from langchain_openai import ChatOpenAI


def multiply(a: int, b: int) -> int:
    """Multiply a and b.
    Args:
    a: first int
    b:second int
    """
    return a * b


llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)
llm_with_tools = llm.bind_tools([multiply])
```

我们使用内置的`ToolNode`并简单地传递我们的工具列表来初始化它。
我们使用内置的`tools_condition`作为我们的条件边。

```python
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition

# 节点
def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


#搭建图
builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_node("tools", ToolNode([multiply]))
builder.add_edge (START, "tool_calling_llm")
builder.add_conditional_edges(
    "tool_calling_llm",
    #如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具
    #如果来自助手的最新消息(结果)不是工具调用 ->tools_condition 路由到END
    tools_condition,
)
builder.add_edge("tools", END)
graph = builder.compile()
```

![alt text](image-3.png)

```python
from langchain_core.messages import HumanMessage
messages =[HumanMessage(content="请问10*9等于多少?")]
messages = graph.invoke({"messages": messages})
for m in messages['messages']:
    m.pretty_print()
```

================Human Message================
请问10\*9等于多少?
================Ai Message================
Tool Calls:
multiply (call_NdG1xbwMQHy4KEjzYCIDIz8T)
Call ID: call_NdG1xbwMQHy4KEjzYCIDIz8T
Args:
a: 10
b:9
================Tool Message================
Name: multiply
90

# Agent

回顾
上一期视频我们构建了一个路由。

- 我们的聊天模型将根据用户输入决定是否进行工具调用
- 我们使用条件边路由到将调用我们的工具或直接结束的节点

目标
现在，我们可以将其扩展为Agent架构。
在Agent路由器中，我们调用模型，如果它选择调用工具，我们会向用户返回一个ToolMessage。
但是，如果我们只是将该ToolMessage传回模型会怎么样?
我们可以让它(1)调用另一个工具或(2)直接响应。

这是通用Agent架构`ReAct`的概念。

- act -让模型调用特定工具
- observe -将工具输出传回模型
- reason -让模型决定下一步做什么

```bash
pip3.15 install --quiet -U langchain_openai langchain_core langgraph
```

```python
import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")
# 大模型密钥（必填）
_set_env("OPENAI_API_KEY")

```

在这里，我们将使用`LangSmith`进行跟踪。创建一个录到项目"react-agent”。

```python
# LangSmith追踪密钥（可选，不填只是看不到日志，程序照样跑）
_set_env("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "react-agent"
```

定义工具

```python

from langchain_openai import ChatOpenAI


# 乘法工具
def multiply(a: int, b: int) -> int:
    """将a和b相乘.
    Args:
        a: first int
        b: second int
    """
    return a * b


# 加法工具
def add(a: int, b: int) -> int:
    """将a和b相加.
    Args:
        a: first int
        b: second int
    """
    return a + b


# 除法工具
def divide(a: int, b: int) -> float:
    """将a和b相除.
    Args:
        a: first int
        b: second int
    """
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 关闭并行工具调用，数学顺序计算
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)


#对于这个案例，我们将并行工具调用设置为false，因为数学运算通常是按顺序完成的，而这次我们有3个可以进行数学运算的工具
# #OpenAl模型专门默认使用并行工具调用来提高效率，请参阅https:/python.Langchain.com/docs/how_ to/tooL_ calling_ parallel/

```

让我们创建我们的LLM并设置系统提示词

```python


from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage, SystemMessage

# 系统提示词
sys_msg = SystemMessage(content="您是一位乐于助人的助手，负责对一组输入执行算术运算。")


# assistant节点：调用带工具的大模型
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


```

和以前一样，我们使用`MessagesState`并使用我们的工具列表定义一个`Tools`节点。
`Assistant` 节点只是我们带有绑定工具的模型。
我们创建一个包含`Assistant `和`Tools`节点的图。
我添加`tools_condition`边，根据 `Assistant` 是否调用工具，该边路由到`End` 或 `Tools`。

现在，我们添加一个新步骤:
我们将`Tools`节点重新连接到`Assistant`，形成一个循环。
在 `assistant` 节点执行后，`tools_condition` 检查模型的输出是否是工具调用。
如果是工具调用，则流程将定向到`tools`节点。
`tools`节点重新连接到`assistant`。
只要模型决定调用工具，此循环就会继续。
如果模型响应不是工具调用，则流程将直接转到END，终止该过程。

```python

from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.prebuilt import ToolNode

# 初始化图
builder = StateGraph(MessagesState)

# 添加节点
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 流转边
builder.add_edge(START, "assistant")

# 条件边：内置工具路由判断
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
# 工具执行完回到assistant，循环
builder.add_edge("tools", "assistant")

react_graph = builder.compile()
```

![alt text](image-4.png)

测试

```python

# 提问：3+4 → 结果*2 → 结果/5
messages = [HumanMessage(content="将3和4相加。将输出乘以2。再将输出除以5")]
result = react_graph.invoke({"messages": messages})

# 打印全部对话消息
for m in result["messages"]:
    m.pretty_print()
```

```python
"""

================================ Human Message =================================

将3和4相加。将输出乘以2。再将输出除以5
================================== Ai Message ==================================

我将分步执行这些运算。首先将3和4相加：
Tool Calls:
add (call_ba11dcd88ca046a99b228451)
Call ID: call_ba11dcd88ca046a99b228451
Args:
a: 3
b: 4
================================= Tool Message =================================
Name: add

7
================================== Ai Message ==================================

得到7。接下来将7乘以2：
Tool Calls:
multiply (call_5d7013c4e1a14912ae3b45d3)
Call ID: call_5d7013c4e1a14912ae3b45d3
Args:
a: 7
b: 2
================================= Tool Message =================================
Name: multiply

14
================================== Ai Message ==================================

得到14。最后将14除以5：
Tool Calls:
divide (call_febecc34bcf543d4abee64c6)
Call ID: call_febecc34bcf543d4abee64c6
Args:
a: 14
b: 5
================================= Tool Message =================================
Name: divide

2.8
================================== Ai Message ==================================

运算过程如下：

1. **3 + 4 = 7**
2. **7 × 2 = 14**
3. **14 ÷ 5 = 2.8**

最终结果为 **2.8**
"""
```

# Agent和记忆

现在我们通过引入记忆来扩展Agent

```bash
pip3.15 install --quiet -U langchain_openai langchain_core langgraph
```

```python
import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 大模型密钥（必填）
_set_env("OPENAI_API_KEY")
```

使用LangSmith的追踪功能，可以方便地查看Agent的执行过程和日志。

```python
# LangSmith追踪密钥（可选，不填只是看不到日志，程序照样跑）
_set_env("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "react-agent"
```

定义工具

```python

from langchain_openai import ChatOpenAI


# 乘法工具
def multiply(a: int, b: int) -> int:
    """将a和b相乘.
    Args:
        a: first int
        b: second int
    """
    return a * b


# 加法工具
def add(a: int, b: int) -> int:
    """将a和b相加.
    Args:
        a: first int
        b: second int
    """
    return a + b


# 除法工具
def divide(a: int, b: int) -> float:
    """将a和b相除.
    Args:
        a: first int
        b: second int
    """
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

llm_with_tools = llm.bind_tools(tools)



```

定义消息

```python

from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage, SystemMessage

# 系统提示词
sys_msg = SystemMessage(content="您是一位乐于助人的助手，负责对一组输入执行算术运算。")


# assistant节点：调用带工具的大模型
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.prebuilt import ToolNode

# 初始化图
builder = StateGraph(MessagesState)

# 添加节点
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 定义边，这些决定了节点之间如何链接
builder.add_edge(START, "assistant")
# 条件边：内置工具路由判断
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
# 工具执行完回到assistant，循环
builder.add_edge("tools", "assistant")

react_graph = builder.compile()

# 提问：3+4 → 结果*2 → 结果/5
# messages = [HumanMessage(content="3加4等于多少")]
# result = react_graph.invoke({"messages": messages})

# # 打印全部对话消息
# for m in result["messages"]:
#     m.pretty_print()
```

因为状态是瞬态的对于单个图形执行。这限制了我们进行多轮中断对话的能力。我们可以使用持久性来解决这个问题!
LangGraph可以使用检查点在每个步骤后自动保存图形状态。
这个内置的持久层为我们提供了内存，允许LangGraph从上次状态更新中获取信息。
最容易使用的检查点之一是`MemorySaver`，它是用于图形状态的内存键值存储。

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
react_graph_memory = builder.compile(checkpointer=memory)
```

当我们使用记忆时，我们需要指定一个 thread_id。
这个 thread_id 将存储我们的图形状态集合。
下面是一张示意图:

- 检查点在图形的每一步写入状态
- 这些检查点保存在一个线程中
- 我们可以使用thread_id在未来访问该线程
  ![alt text](image-5.png)

```python
# 定义一个线程
config = {"configurable": {"thread_id": "1"}}

# 问题输入
messages = [HumanMessage(content="3和4相加等于多少")]
messages = react_graph_memory.invoke({"messages": messages}, config)
for m in messages["messages"]:
    m.pretty_print()
```

如果我们传递相同的thread_id，那么我们可以从之前记录的状态检查点继续!
在这种情况下，上述对话被捕获在线程中。
我们传递的 HumanMessage("把结果再乘以3”)被附加到上述对话中。
因此，模型结果that 指的是3加4等于7。

```python
messages= [HumanMessage(content="把结果再乘以3")]
messages = react_graph_memory.invoke({"messages": messages},config)
for m in messages['messages']:
    m.pretty_print()
```

# 图状态一览

```bash
pip3.15 intsall --quiet -U langgraph

```

## TypedDict

TypedDict 允许我们指定键及其值对应的类型。

```python
from typing_extensions import TypedDict

class TypedDictState(TypedDict):
    foo: str
    bar: int
```

## Literal

对于更具体的值约束，可以使用`Literal`类型。

```python
from typing_extensions import Literal
class TypedDictState(TypedDict):
    mood: Literal["happy", "sad", "angry"] # mood 只能是 happy, sad, 或 angry
    name: str


```

```python
import random
from langgraph.graph import StateGraph,START,END

def node_1(state):
    print("--------node_1--------")
    return { "name": state["name"] + '感到'}
def node_2(state):
    print("--------node_2--------")
    return { "mood": 'happy'}
def node_3(state):
    print("--------node_3--------")
    return { "mood": 'sad'}

def decide_mood(state)->Literal["happy", "sad", "angry"]:
    if random.random() < 0.5:
        return 'node_2'

    return 'node_3'

# 建立图
builder = StateGraph(TypedDictState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

# 逻辑
builder.add_edge(START, "node_1")
builder.add_conditional_edge("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# 编译
graph = builder.compile()

# 调用
graph.invoke({"name": "Roonie"})

"""
--------node_1--------
--------node_3--------
{'name': 'Roonie感到', 'mood': 'sad'}
"""
```

## Dataclass

Python的Dataclass提供了另一种定义结构化数据的方法
Dataclass据类提供了一种简洁的语法，用于创建主要用于存储数据的类。

```python
from dataclasses import dataclass
@dataclass
class DataclassState:
    name: str
    mood: Literal["开心","悲伤"]
```

要访问 dataclass的键，我们只需修改node_1中使用的下标:
对 dataclass 状态使用 `state.name`, 而不是对上面的 TypedDict 使用 state["name"]

```python
import random
from langgraph.graph import StateGraph,START,END

def node_1(state):
    print("--------node_1--------")
    return { "name": state.name + '感到'}
def node_2(state):
    print("--------node_2--------")
    return { "mood": 'happy'}
def node_3(state):
    print("--------node_3--------")
    return { "mood": 'sad'}

def decide_mood(state)->Literal["happy", "sad", "angry"]:
    if random.random() < 0.5:
        return 'node_2'

    return 'node_3'

# 建立图
builder = StateGraph(TypedDictState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

# 逻辑
builder.add_edge(START, "node_1")
builder.add_conditional_edge("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# 编译
graph = builder.compile()

# 通过dataclass调用来设置状态的初始值
graph.invoke(DataclassState(name="Roonie", mood="sad"))

"""
--------node_1--------
--------node_3--------
{'name': 'Roonie感到', 'mood': 'sad'}
```

## Pydantic

**Pydantic 是 Python 的数据校验 + 数据模型库**，用它定义数据结构，自动做类型检查、自动报错、自动转 JSON，LangGraph、LangChain 里大量在用，和你刚才写的 `TypedDict` 是近亲，但能力强很多。

- `TypedDict`：**只给 IDE 看的类型注解**，运行的时候不校验，写错数据不会报错（只是提示）
- `Pydantic(BaseModel)`：**运行时真的校验数据**，类型不对、缺字段直接抛异常

**核心能干 3 件事**

1. ✅ **定义数据结构（模型）**
   写明有哪些字段、每个字段是什么类型（字符串、int、列表）
2. ✅ **自动校验**
   传入的数据类型不对、必填字段空了、数字超出范围 → 直接抛出清晰错误，不用自己写一堆 if 判断
3. ✅ **序列化 / 反序列化**
   字典 ↔ 对象 ↔ JSON 互相转换，大模型工具调用、输出解析非常好用

```python
from pydantic import BaseModel, field_validator, ValidationError

class PydanticState(BaseModel):
    name: str
    mood: str #"高兴"or"悲伤”

    @field_validator('mood')
    @classmethod
    def validate_mood(cls, value):
        #确保mood是“快乐”或“悲伤”
        if value not in ["高兴","悲伤"]:
            raise ValueError("mood 值必须是'高兴’或 ‘悲伤'")
        return value

try:
    state = PydanticState(name="Ronnie",mood="失望")
except ValidationError as e:
    print("Validation Error", e)

"""
Validation Error 1 validation error for PydanticState
mood
  Value error, mood 值必须是'高兴’或 ‘悲伤' [type=value_error, input_value='失望', input_type=str]
"""

```

# 图状态更新Reducer

## 默认覆盖状态

默认的情况下，是覆盖的状态
让我们使用`TypedDict`作为我们的状态模式。

```python

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
class State(TypedDict):
    foo:int

def node_1(state):
    print("---Node 1---")
    return {"foo": state['foo'] + 1}

#建立图
builder = StateGraph(State)
builder.add_node("node_1", node_1)

# 逻辑
builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)

# 编译
graph = builder.compile()


# 调用
graph.invoke({"foo": 1})
```

## 分支

我们看一个节点分支的情况

```python
class State(TypedDict):
    foo: int

def node_1(state):
    print("---Node 1---")
    return {"foo": state['foo'] + 1}

def node_2(state):
    print("---Node 2---")
    return {"foo": state['foo'] + 1}

def node_3(state):
    print("---Node 3---")
    return {"foo": state['foo'] + 1}

#建立图

builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

# 逻辑
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2") #既走节点2，也走节点3
builder.add_edge("node_1", "node_3")
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# 编译
graph = builder.compile()

# 调用
graph.invoke({"foo": 1})

```

![alt text](image-6.png)
会报错，节点2和节点3并行运行，都试图在同一步骤更新状态，所以报错。Reducers 是用来解决这个问题的，Reducer 是一个函数，它接收当前状态和节点返回的状态，返回新的状态。

## Reducer

我们可以使用 `Annotated` 类型来指定 Reducer 函数。
例如，在这种情况下，让我们附加从每个节点返回的值，而不是覆盖它们。
我们只需要一个可以执行此操作的Reducer:`operator.add` 是Python内置运算符模块中的一个函数。
当 `operator.add` 应用于列表时，它会执行列表连接。

`Annotated` 是 Python 标准库 `typing` 里的工具：**给类型加上「附加元数据」**。

在 LangGraph 里见到它，几乎都是配合 `add_messages`、`operator` 用来**定义状态字段的合并策略**，这是它最核心的场景。

```python

from operator import add
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class State(TypedDict):
    foo: Annotated[list[int], add]


def node_1(state):
    print("---Node 1---")
    return {"foo": [state["foo"][0] + 1]}


# 建立图
builder = StateGraph(State)
builder.add_node("node_1", node_1)

# 逻辑
builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)
# 编译
graph = builder.compile()
# 调用
res = graph.invoke({"foo": [1]})
print(res)

"""
---Node 1---
{'foo': [1, 2]}
"""

```

![alt text](image-7.png)
现在foo是一个列表
这个`operator.add`的reducer函数将两个列表连接在一起，而不是覆盖它们。

```python
def node_1(state):
    print("---Node 1---")
    return {"foo": [state["foo"][-1] + 1]}

def node_2(state):
    print("---Node 2---")
    return {"foo": [state["foo"][-1] + 1]}

def node_3(state):
    print("---Node 3---")
    return {"foo": [state["foo"][-1] + 1]}


builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_1", "node_3")
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

graph = builder.compile()
res = graph.invoke({"foo": [1]})
print(res)

"""
---Node 1---
---Node 2---
---Node 3---
{'foo': [1, 2, 3, 3]}
```

![alt text](image-8.png)
我们可以看到节点2和节点3是同时更新的，因为他们属于同一步骤

## 自定义Reducer

例如，让我们定义自定义Reducer逻辑来组合列表并处理其中一个或两个输入可能为”None”的情况。

```python

def reduce_list(left: list | None, right: list | None) -> list:
    """安全地组合两个列表，处理其中一个或两个输入可能为 None 的情况。
    参数:
        left: 要组合的第一个列表，或None。
        right: 要组合的第二个列表，或None。
    返回:
        列表:包含两个输入列表中所有元素的新列表。
        如果输入为 None，则将其视为空列表。
    """
    if not left:
        left = []
    if not right:
        right = []
    return left + right

class DefaultState(TypedDict):
    foo: Annotated[list[int], add]

class CustomReducerState(TypedDict):
    foo: Annotated[list[int], reduce_list]
```

在node_1中，我们附加值2

```python
def node_1(state):
    print("---Node 1---")
    return {"foo": [2]}

# ========== 测试1：使用 operator.add 作为reducer（会报错） ==========
builder = StateGraph(DefaultState)
builder.add_node(node_1, "node_1")

builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)

graph = builder.compile()

try :
    print(graph.invoke({"foo": None}))

except TypeError as e:
    print(f'TypeError occurres: {e}')

```

![alt text](image-9.png)

现在我们使用自定义Reducer，

```python
# ========== 测试2：使用我们自定义 reduce_list（不会报错） ==========
builder2 = StateGraph(CustomReducerState)

builder2.add_node("node_1", node_1)

builder2.add_edge(START, "node_1")
builder2.add_edge("node_1", END)

graph2 = builder2.compile()

print("测试自定义 reduce_list，初始 foo=None：")
res2 = graph2.invoke({"foo": None})
print(res2)
```

# 多重状态

回顾
我们刚刚介绍了状态模式和状态更新reducer。
通常，所有图形节点都与单个模式进行通信。这个单个模式包含图形的输入和输出键/通道。

目标
在某些情况下，我们可能希望对此有更多的控制:

1. 内部节点可能会传递图形的输入/输出中不需要的信息。
2. 我们可能还想为图使用不同的输入/输出模式。例如，输出可能只包含一个相关的输出键。
   我们将讨论几种使用多个模式自定义图形的方法。

## 私有状态

首先，让我们介绍在节点之间传递`私有状态`的情况。
这对于图的中间工作逻辑所需的任何内容都很有用，但与整体图的输入或输出无关。
我们将定义一个 `overallstate` 和一个 `Privatestate`
`node_2` 使用 `PrivateState` 作为输入，但写入 `OverallState`

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class OverallState(TypedDict):  # 公有状态
    foo: int


class PrivateState(TypedDict):  # 私有状态
    baz: int


def node_1(state: OverallState) -> PrivateState:
    print("-------Node 1-------")
    return {"baz": state["foo"] + 1}


def node_2(state: PrivateState) -> OverallState:
    print("-------Node 2-------")
    return {"foo": state["baz"] + 1}


# 建立公有状态的图
builder = StateGraph(OverallState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)

builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()

res = graph.invoke({"foo": 2})
print(res)
"""
-------Node 1-------
-------Node 2-------
{'foo': 4}
"""

```

## 输入/输出模式

默认情况下，StateGraph采用单一模式，并且所有节点都应与该模式进行通信。
但是，也可以`为图形定义显式输入和输出模式`。
通常，在这些情况下，我们定义一个"内部”模式，其中包含与图形操作相关的所有键。
但是，我们使用特定的`输入` 和 `输出` 模式来约束输入和输出。
首先，让我们使用单一模式运行图形。

```python

class OverallState(TypedDict):
    question: str
    answer: str
    notes: str

def thinking_node(state: OverallState):
    return {"answer": "再见", "notes": "...他的名字叫Ronnie"}

def answer_node(state: OverallState):
    return {"answer": "再见Ronnie"}


builder = StateGraph(OverallState)

builder.add_node("answer_node", answer_node)
builder.add_node("thinking_node", thinking_node)

builder.add_edge(START, "thinking_node")
builder.add_edge("thinking_node","answer_node")
builder.add_edge("answer_node", END)

graph = builder.compile()

res = graph.invoke({"question": "你好，Ronnie"})
# {'question': '你好，Ronnie', 'answer': '再见Ronnie', 'notes': '...他的名字叫Ronnie'}

```

现在，让我们在图中使用特定的”输入"和”输出”模式。
在这里，“输入"/"输出"模式图表的输入和输出上允许的键执行过滤。
此外，我们可以使用类型提示”state:InputState”来指定每个节点的输入模式。
当图表使用多个模式时，这一点很重要。
我们使用下面的类型提示来例如显示”answer_node”的输出将被过滤到”OutputState”。

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class InputState(TypedDict):
    question: str


class OutputState(TypedDict):
    answer: str


class OverallState(TypedDict):
    question: str
    answer: str
    notes: str


def thinking_node(state: InputState):
    return {"answer": "再见", "notes": "...他的名字叫Ronnie"}


def answer_node(state: OutputState) -> OutputState:
    return {"answer": "再见Ronnie"}


builder = StateGraph(OverallState, input_schema=InputState, output_schema=OutputState)

builder.add_node("answer_node", answer_node)
builder.add_node("thinking_node", thinking_node)

builder.add_edge(START, "thinking_node")
builder.add_edge("thinking_node", "answer_node")
builder.add_edge("answer_node", END)

graph = builder.compile()

res = graph.invoke({"question": "你好，Ronnie"})
print(res)
# {'answer': '再见Ronnie'}
# 可以看到输出仅answer字段，因为它是唯一的输出字段。

```

# 过滤和修剪消息

```bash
pip3.15 install --quiet -U langchain_core langgraph langchain_openai
```

````python
import os, getpass


def _set_env(var:str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")

_set_env("OPENAI_API_KEY")


## 消息作为状态

首先，让我们定义一些消息
```python
from pprint import pprint

from langchain_core.messages import AIMessage, HumanMessage

messages = [AIMessage(f'你是在研究神经网络吗？', name="Roonie"),]

messages.append(HumanMessage(f'是的，我正在研究神经网络。但是，我还应该了解哪些东西呢？', name="Jack"))

for m in messages:
    m.pretty_print()

"""
================================== Ai Message ==================================
Name: Roonie

你是在研究神经网络吗？
================================ Human Message =================================
Name: Jack

是的，我正在研究神经网络。但是，我还应该了解哪些东西呢？
"""
````

回想一下，我们可以将它们传递给聊天模型

```python
from langchain_openai import ChatOpenAI

llm =ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

llm.invoke(messages)
```

我们可以使用`MessagesState`在简单的图表中运行我们的聊天模型

```python

from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END

# 创建节点
def chat_model_node (state:MessagesState):
    return {"messages": llm.invoke(state["messages"])}


# 建立图
builder = StateGraph(MessagesState)

builder.add_node("chat_model_node", chat_model_node)

builder.add_edge(START, "chat_model_node")
builder.add_edge("chat_model_node", END)

graph = builder.compile()

res = graph.invoke({"messages": messages})

for m in res["messages"]:
    m.pretty_print()
```

## Reducer状态更新

处理消息时的一个实际挑战是管理长时间运行的对话。
如果我们不小心，长时间运行的对话会导致大数量的token使用率和延迟，因为我们将越来越多的消息列表传递给模型。
我们有几种方法可以解决这个问题。
可使用`RemoveMessage`和`add_messages`reducer状态更新函数，在我们消息很多的时候，把上下文消息给筛选出来

```python

from langchain_core.messages import RemoveMessage

# 过滤节点
def filter_messages(state:MessagesState):
    # 删除所有消息，只留下最近的2条
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"messages": delete_messages}

def chat_model_node(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(MessagesState)

builder.add_node("filter", filter_messages)
builder.add_node("chat_model", chat_model_node)

builder.add_edge(START, "filter")
builder.add_edge("filter", "chat_model")
builder.add_edge("chat_model", END)

graph = builder.compile()
```

![alt text](image-10.png)

带标记的消息列表

```python
messages = [AIMessage("你好啊，我是特朗普", id="1")]
messages.append(HumanMessage("你好", id="2"))
messages.append(AIMessage("所以你说你在研究神经网络?", id="3"))
messages.append(HumanMessage("是的，我知道神经网络。", id="4"))


output = graph.invoke({"messages": messages})
for m in output["messages"]:
    m.pretty_print()

```

可以看到只保留了最后两条消息

## 过滤消息

如果您不需要或不想修改图形状态，您可以只过滤传递给聊天模型的消息。
例如，只需将过滤后的列表”llm.invoke(messages[-1:])”传递给模型。

```python
#过滤节点
def chat_model_node(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"][-1:])]}

#构建图
builder = StateGraph(MessagesState)

builder.add_node("chat_model",chat_model_node)

builder.add_edge(START, "chat_model")
builder.add_edge("chat_model", END)

graph = builder.compile()
```

让我们获取现有的消息列表，附加上述LLM的回复，附加后续问题

```python
messages.append(output["messages"][-1])
messages.append(HumanMessage("告诉我关于神经网络的信息"))

for m in messages:
    m.pretty_print()


```

## 修剪消息

根据一定数量的标记修剪消息，以避免超出模型的最大令牌限制。

```python
from langchain_core.messages import trim_messages

# 修剪消息后的节点

def chat_model_node(state: MessagesState):
    messages = trim_messages(
        state["messages"], # 消息列表
        max_tokens=100, # 100个令牌
        strategy="last", # 修剪策略，可以是"last"或"first"
        token_counter=CharOpenAI( # 令牌计数器
             model="qwen3.8-max",
             base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",

        ),
        allow_partial=False, # 是否允许部分修剪
        )
    return {"messages": [llm.invoke(messages)]}


# 建立图
builder = StateGraph(MessagesState)

builder.add_node("chat_model",chat_model_node)

builder.add_edge(START, "chat_model")
builder.add_edge("chat_model", END)

graph = builder.compile()

messages.append(output["messages"][-1])
messages.append(HumanMessage("告诉我关于神经网络的信息"))

trim_messages(
    messages,
     max_tokens=100,
     strategy="last",
     token_counter=CharOpenAI(
        model="qwen3.8-max",
        base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"),
    allow_partial=False)

message_out_trim = graph.invoke({"messages": messages})

for m in messages:
    m.pretty_print()
```

# 动态断点

断点由开发人员在图表编译期间在特定节点上设置。
不过有时允许图表`动态中断`自身也是一个比较大的需求
这是一个内部断点，可以使用 `NodeInterrupt` 实现。
这有几个具体的好处:
(1)您可以有条件地执行此操作(从基于开发人员定义的逻辑的节点内部执行)。
(2)您可以向用户传达其中断的原因(通过将您想要的任何内容传递给 NodeInterrupt)
一句话区分：

- **静态断点**：编译时写死 `interrupt_before / interrupt_after`，每次跑到这个节点必停，无条件暂停LangChain
- **动态断点**：在节点内部写**条件判断**，满足条件才调用 `interrupt()` 暂停；条件不满足就直接继续跑，不是每次都停。这就是你要的动态断点

> 必备依赖：**Checkpointer（内存持久化）**，没有它，中断、恢复都无法工作
> 核心 API：`from langgraph.types import interrupt, Command`
> 内存保存器：`from langgraph.checkpoint.memory import MemorySaver`

```bash
pip3.15 install --quiet -U langgraph langchain_openai langgraph_sdk
```

```python

from typing_extensions import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt
from langgraph.graph import START, END, StateGraph


class State(TypedDict):
    input: str


def step_1(state: State) -> State:
    print("---第一步---")
    return state


def step_2(state: State) -> State:
    # 如果输入的长度超过5个字符，触发 NodeInterrupt
    if len(state["input"]) > 5:
        raise NodeInterrupt(f"收到的长度超过 5 个字符的输入: {state['input']}")
    print("---Step 2---")
    return state


def step_3(state: State) -> State:
    print("---Step 3---")
    return state


builder = StateGraph(State)
builder.add_node("step_1", step_1)
builder.add_node("step_2", step_2)
builder.add_node("step_3", step_3)

# 边：必须写节点名字字符串
builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
builder.add_edge("step_3", END)

# 记忆检查点
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# 线程ID，用来保存状态
thread_config = {"configurable": {"thread_id": "1"}}

# 初始输入
initial_input = {"input": "你好今天天气怎么样？"}

# 流式运行
for event in graph.stream(initial_input, thread_config, stream_mode="values"):
    print(event)

# 我们此时检查图形的状态，将设置节点以执行下一步step_2

state = graph.get_state(thread_config)  # 获取状态
print(state.next)  # ('step_2',)
# 我们可以看到‘中断’已记录到状态
print(
    state.tasks
)  # (PregelTask(id='b0a12fc9-020d-64d0-07ff-a84c73ecb7e0', name='step_2', path=('__pregel_pull', 'step_2'), error=None, interrupts=(Interrupt(value='收到的长度超过 5 个字符的输入: 你好今天天气怎么样？', id='placeholder-id', response_schema=None),), state=None, result=None),)

print("====" * 20)
# 我们可以尝试从断点恢复，但是这只是重新运行同一个节点，除非状态改变，否则我们将被困在这里
for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)
# {'input': '你好今天天气怎么样？'}
state = graph.get_state(thread_config)
print(state.next)  # ('step_2',)

# 现在我们可以更新状态
graph.update_state(thread_config, {"input": "你好"})

for event in graph.stream(None, thread_config, stream_mode="values"):
    print(event)
"""
{'input': '你好'}
---Step 2---
{'input': '你好'}
---Step 3---
{'input': '你好'}
"""
# 我们可以看到，我们成功地从断点恢复了，并且继续执行

```

# 外部控制修改图的状态

回顾
我们讨论了人类外部控制的动机:
(1)批准-我们可以中断Agent，向用户显示状态，并允许用户接受操作
(2)调试 -我们可以倒回图以重现或避免问题
(3)编辑 -可以修改状态
我们展示了断点如何支持用户批准，但还不知道一旦图形中断，如何修改图形状态!

目标：
现在展示如何编辑图形状态并插入人工反馈

```bash
pip3.15 --quiet -U langgraph langchain_openai
```

## 编辑状态

之前，我们引入了断点。
我们使用它们来中断图形并等待用户批准，然后再执行下一个节点。
但断点也是修改图形状态的机会。
让我们在”助手"节点之前为我们的代理设置一个断点。
import os, getpass

```python

def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


# 输入阿里云的sk
_set_env("OPENAI_API_KEY")

from langchain_openai import ChatOpenAI


# 定义3个计算工具
def multiply(a: int, b: int) -> int:
    """将a和b相乘
    参数：
        a: int 第一个数
        b: int 第二个数
    返回：int a和b的乘积
    """
    return a * b


def add(a: int, b: int) -> int:
    """将a和b相加。
    参数:
        a:第一个整数
        b:第二个整数
    """
    return a + b


def divide(a: int, b: int) -> float:
    """将a除以b。
    参数:
        a:第一个整数
        b:第二个整数
    """
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)
# 绑定工具给大模型
llm_with_tools = llm.bind_tools(tools)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage

# 系统提示词
sys_msg = SystemMessage(content="你是一个负责对一组输入执行算术运算的助手。")


# assistant节点：调用LLM
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}


# 构建图
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 边
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
builder.add_edge("tools", "assistant")

# 重点：interrupt_before=["assistant"]
# 👉 在进入assistant节点【之前】暂停，静态断点，每次到这里必停
memory = MemorySaver()
graph = builder.compile(interrupt_before=["assistant"], checkpointer=memory)

# 输入
initial_input = {"messages": [HumanMessage("7和8相乘等于多少?")]}
# 线程ID，保存状态
thread = {"configurable": {"thread_id": "1"}}

# 流式执行
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()
"""
================================ Human Message =================================

7和8相乘等于多少?
"""

state = graph.get_state(thread)
print(state)
"""
StateSnapshot(values={'messages': [HumanMessage(content='7和8相乘等于多少?', additional_kwargs={}, response_metadata={}, id='24bcce42-b876-4ce5-b53e-630a50c095be')]}, next=('assistant',), config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1f1ea0a8-bce4-623a-8000-611b798df794'}}, metadata={'source': 'loop', 'step': 0, 'parents': {}}, created_at='2026-11-27T02:30:44.131891+00:00', parent_config={'configurable': {'thread_id': '1', 'checkpoint_ns': '', 'checkpoint_id': '1f1ea0a8-bce2-6426-bfff-55d4f936acdb'}}, tasks=(PregelTask(id='05f5d6df-f6ee-7349-ae09-9ac1921baa0a', name='assistant', path=('__pregel_pull', 'assistant'), error=None, interrupts=(), state=None, result=None),), interrupts=())
"""

# 现在，我们可以直接应用状态更新。
# 请记住，对 messages键的更新将使用 `add_messages`缩减器:
# 如果我们想覆盖现有消息，我们可以提供消息 `id`。
# 如果我们只是想将其附加到消息列表中，那么我们可以传递一条未指定id的消息，如下所示。

graph.update_state(
    thread, {"messages": [HumanMessage(content="啊不,我想说的是把9乘以10")]}
)

# {'configurable': {'thread_id': '1','checkpoint_ns':'',checkpoint_id': '1efef4c0-fad1-6ffe-8001-4ca059560524' }}


# 让我们看一下。
# 我们用一条新消息调用了 `update_state`。
# `add_messages`化简器将其附加我们的状态键 `messages`
new_state = graph.get_state(thread).values
for m in new_state["messages"]:
    m.pretty_print()
"""
================================ Human Message =================================

7和8相乘等于多少?
================================ Human Message =================================

啊不,我想说的是把9乘以10

"""
# 现在，让我们继续执行Agent，只需传递”None”并允许它从当前状态继续。
# 我们发出当前节点，然后继续执行剩余节点。
for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

"""
================================ Human Message =================================

啊不,我想说的是把9乘以10
================================== Ai Message ==================================
Tool Calls:
  multiply (call_4163b7895a2447cb80321a86)
 Call ID: call_4163b7895a2447cb80321a86
  Args:
    a: 9
    b: 10
================================= Tool Message =================================
Name: multiply

90
"""
```

## 等待用户输入

因此，很明显，我们可以在断点后编辑Agent状态。
现在，如果我们想允许人工反馈来执行此状态更新，该怎么办?
我们将在Agent中添加一个节点作为人工反馈的占位符。
此`human_feedback`节点允许用户直接向状态添加反馈。
我们使用 `interrupt_before` 我们的 `human_feedback` 节点指定断点。
我们设置了一个检查点来保存图形的状态，直到这个节点。

```python
#系统消息
sys_msg=SystemMessage(content="你是一个负责对一组输入执行算术运算的助手。")

#应该在其上中断的无操作节点
def human_feedback(state: MessagesState):
    pass

# 助手节点
def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}
#图
builder = StateGraph(MessagesState)

#定义节点:这些节点执行工作
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_node("human_feedback", human_feedback)

#定义边:这些边决定控制流
builder.add_edge(START, "human_feedback")
builder.add_edge("human_feedback", "assistant")
builder.add_conditional_edges(
    "assistant",
    #如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具
    #如果来自助手的最新消息(结果)不是工具调用->tools_condition 路由到END
    tools_condition,)

builder.add_edge("tools", "human_feedback")

memory = MemorySaver()

graph = builder.compile(interrupt_before=["human_feedback"], checkpointer=memory)
```

我们将从用户那里获得反馈。
我们使用`.update_state`来更新图的状态，并使用我们得到的人工响应，就像以前一样。
我们使用 `as_node="humanfeedback"`参数将此状态更新应用为指定节点 `humanfeedback`。

```python
#输入
initial_input = {"messages":"2和3相乘等于多少?"}

# 线程
thread = {"configurable": {"thread_id": "5"}}

#运行图直到第一次中断
for event in graph.stream(initial_input, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()

#获取用户输入
user_input=input("告诉我你想如何更新状态:")

#我们现在更新状态，就像我们是human_feedback 节点一样
graph.update_state(thread,
{"messages": user_input}, as_node="human_feedback")


# 继续图的执行
for event in graph.stream(None, thread, stream_mode="values"):
    event["messages"][-1].pretty_print()
```

# 断点

断点就是说，在图执行过程中，我们希望暂停并检查状态的方法

```bash
pip3.15  install  --quiet -U langchain_openai langgraph langgraph_sdk
```

## 人类外部控制的断点

```python
import os, getpass

# def \_set_env(var: str):

# if not os.environ.get(var):

# os.environ[var] = getpass.getpass(f"{var}: ")

# # 输入阿里云的sk

# \_set_env("OPENAI_API_KEY")

# 假设我们关心工具的使用:我们想批准Agent使用其任何工具。

# 我们需要做的只是使用 `interrupt_before=["tools"]`编译图，其中 `tools` 是我们的工具节点。

# 这意味着执行将在执行工具调用的节点 `tools`之前中断。

def multiply(a: int, b: int) -> int:
    """乘以a和b。
    参数:
    a:第一个整数
    b:第二个整数
    """
    return a * b

# 这将是一个工具

def add(a: int, b: int) -> int:
    """加上a和b。
    参数:
    a:第一个整数
    b:第二个整数
    """
    return a + b

def divide(a: int, b: int) -> float:
    """将a除以b。
    参数:
    a:第一个整数
    b:第二个整数
    """
    return a / b

from langchain_openai import ChatOpenAI

tools = [add, multiply, divide]

llm = ChatOpenAI(
    api_key="1",
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)

# 绑定工具给大模型

llm_with_tools = llm.bind_tools(tools)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# 系统消息

sys_msg = SystemMessage(content="您是一名有帮助的助手，负责对一组输入执行算术运算。")

# 节点

def assistant(state: MessagesState):
return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# 图

builder = StateGraph(MessagesState)

# 定义节点:这些节点执行工作

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

# 定义边:这些边确定控制流

builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant", # 如果来自助手的最新消息(结果)是工具调用 ->tools_condition 路由到工具 # 如果来自助手的最新消息(结果)不是工具调用->tools_condition 路由到END
    tools_condition,
)
builder.add_edge("tools", "assistant")

memory = MemorySaver()

# 在tools节点之前中断

graph = builder.compile(interrupt_before=["tools"], checkpointer=memory)

initial_input = {"messages": HumanMessage(content="7和8相乘等于多少? ")}

# 线程

thread = {"configurable": {"thread_id": "1"}}

# 运行图直到第一次中断

for event in graph.stream(initial_input, thread, stream_mode="values"):
event["messages"][-1].pretty_print()

# 可以看到没有进行下一步的执行

"""
================================ Human Message =================================

7和8相乘等于多少?
================================== Ai Message ==================================
Tool Calls:
multiply (call_6a5aebe020cd44ed809e3451)
Call ID: call_6a5aebe020cd44ed809e3451
Args:
a: 7
b: 8
"""

# 通过get_state可以查看下一个被调用的节点

state = graph.get_state(thread)
print("state.next", state.next) # {'tools'}

# 当我们使用”None”调用图表时，它将从最后一个状态检查点继续!

# 为了清楚起见，LangGraph将重新发出当前状态，其中包含带有工具调用的”AIMessage”。

# 然后它将继续执行图中的以下步骤，从工具节点开始。

# 我们看到工具节点使用此工具调用运行，并将其传回聊天模型以获得我们的最终答案。

for event in graph.stream(None, thread, stream_mode="values"):
event["messages"][-1].pretty_print()

# 现在，让我们将这些与接受用户输入的特定用户批准步骤结合起来。

# 输入

initial_input = {"messages": HumanMessage(content="7和8相乘等于多少? ")}

# 线程

thread = {"configurable": {"thread_id": "2"}}

# 运行图直到第一次中断

for event in graph.stream(initial_input, thread, stream_mode="values"):
event["messages"][-1].pretty_print()

# 获取用户反馈

user_approval = input("您想调用工具吗?(是/否):")

# 检查批准

if user_approval.lower() == "是": # 如果获得批准，则继续图形执行
for event in graph.stream(None, thread, stream_mode="values"):
event["messages"][-1].pretty_print()
else:
print("操作已被用户取消")

"""
================================ Human Message =================================

7和8相乘等于多少?
================================== Ai Message ==================================
Tool Calls:
multiply (call_0e32e9a279ce46c199a7c54f)
Call ID: call_0e32e9a279ce46c199a7c54f
Args:
a: 7
b: 8
您想调用工具吗?(是/否):是
================================== Ai Message ==================================
Tool Calls:
multiply (call_0e32e9a279ce46c199a7c54f)
Call ID: call_0e32e9a279ce46c199a7c54f
Args:
a: 7
b: 8
================================= Tool Message =================================
Name: multiply

56
================================== Ai Message ==================================

7 和 8 相乘等于 **56**。
"""

# 这样，我们可以像之前一样通过'thread_id'和'None'作为输入从断点继续
```

# 流式传输 stream

本模块将深入研究人工控制，它建立在内存之上，并允许用户以各种方式直接与图形交互。
为了为人工控制奠定基础，我们将首先深入研究流式传输，它提供了几种在执行过程中可视化图输出的方法。

```bash
pip3.15 install --quiet -U langgraph langchain_openai langgraph_sdk
```

```python

# ReAct 工具 Agent + LLM 流式输出
import os, getpass
from langchain_openai import ChatOpenAI


# def _set_env(var: str):
#     if not os.environ.get(var):
#         os.environ[var] = getpass.getpass(f"{var}: ")


# _set_env("OPENAI_API_KEY")


# 工具定义
def multiply(a: int, b: int) -> int:
    """将a和b相乘"""
    return a * b


def add(a: int, b: int) -> int:
    """将a和b相加"""
    return a + b


def divide(a: int, b: int) -> float:
    """将a除以b"""
    return a / b


tools = [add, multiply, divide]

llm = ChatOpenAI(
    api_key="1",
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    timeout=30,
)
llm_with_tools = llm.bind_tools(tools)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import tools_condition, ToolNode
from langchain_core.messages import HumanMessage, SystemMessage

sys_msg = SystemMessage(content="你是负责算术运算的助手。")


# 节点：改用 llm.stream 实现token流式
def assistant(state: MessagesState):
    full_response = ""
    # 流式拿到LLM输出
    for chunk in llm_with_tools.stream([sys_msg] + state["messages"]):
        full_response += chunk.content
        # 实时打印文字
        print(chunk.content, end="", flush=True)
    return {"messages": [full_response]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

memory = MemorySaver()
# 断点，列表写法，避免之前的报错
graph = builder.compile(interrupt_before=["assistant"], checkpointer=memory)

thread = {"configurable": {"thread_id": "1"}}
initial_input = {"messages": [HumanMessage("9乘以9再加10等于多少？")]}

print("\n==== Graph事件流（图流转） ====")
# graph.stream：监听图的节点流转事件
for event in graph.stream(initial_input, thread, stream_mode="values"):
    print("\n【状态更新】", event["messages"][-1])

## 区分两个 Stream，非常容易混淆

# 1. ✅ `llm.stream()`：**模型 token 流**
# 作用：一个字一个字吐出 LLM 的回复，打字机效果，适合前端展示
# 只控制 LLM 输出，**不感知 LangGraph 节点、工具调用**
# 2. ✅ `graph.stream(..., stream_mode="values")`：**Graph 工作流事件流**
# 作用：每跑完一个节点，返回整个 state 快照
# 可以看到：进入 assistant → 调用 tools → 回到 assistant，完整 Agent 流转链路

### stream_mode 三个常用值

# - `stream_mode="values"`：返回完整 state（最常用，看全部状态）
# - `stream_mode="updates"`：只返回节点新增的字段，增量数据
# - `stream_mode="debug"`：调试模式，输出最详细内部信息（开发排错）

## 进阶：直接在 graph.stream 拿到 LLM chunk（官方推荐）

# LangGraph 原生支持把 LLM 的 chunk 放进 graph 流，不用在节点里面循环 stream：

# 调用的时候加 stream_mode="messages"
for chunk, metadata in graph.stream(
    {"messages": [HumanMessage("3*5+7等于多少")]}, thread, stream_mode="messages"
):
    if hasattr(chunk, "content"):
        print(chunk.content, end="", flush=True)

# `stream_mode="messages"` 专门用来同时拿到消息流 + 图流转，做聊天界面首选。

## 运行现象

# 提问：`9乘以9再加10等于多少？`

# 1. 触发断点停下（interrupt_before）
# 2. 恢复运行后，LLM 逐字输出，识别工具调用
# 3. 执行 multiply 工具，返回结果
# 4. 再次进入 assistant，LLM 拿到计算结果，继续流式输出最终答案

```

# 并行节点执行

输出和输入
让我们构建一个简单的线性图，在每个步骤中覆盖状态。

```bash
%pip3.15 install -U langgraph tavily-python wikipedia langchain_openai langchain_community
```

# 子图

状态
子图允许用户在图的不同部分创建和管理不同的状态。
这对于多智能体系统特别有用，因为每个智能体团队都有自己的状态。
让我们考虑一个玩示例:

1. 我有一个接受日志的系统
2. 它由不同的智能体执行两个单独的子任务(汇总日志、查找故障模式)
3. 我想在两个不同的子图中执行这两个操作。

最关键的是要理解图表如何进行通信
简而言之，**通信通过重叠键完成**:

1. 子图可以从父图访问“文档”
2. 父图可以从子图访问"summary/failure_report”
   ![alt text](image-11.png)

```python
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
```

# Map-reduce

Map-reduce 操作对于高效任务分解和并行处理至关重要。
它有两个阶段:

1. Map-将任务分解为较小的子任务，并行处理每个子任务。
2. Reduce -汇总所有已完成的并行子任务的结果。

让我们设计一个可以做两件事的系统:

1. Map-创建一组关于某个主题的笑话。
2. Reduce-从列表中挑选最好的笑话。

我们将使用LLM来完成笑话生成和选择。

```python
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

```

# langchain

```bash
pip3.15 install -q chromadb tiktoken langchain-openai langchain-community unstructured
```

- `-q`：quiet 安静模式，减少输出日志
- `chromadb`：轻量本地向量数据库（RAG 最常用）
- `tiktoken`：OpenAI 分词器，用来统计 token、文本切分
- `langchain-openai`：对接兼容 OpenAI 接口的大模型
- `langchain-community`：社区组件（文档加载器、各种工具）
- `unstructured`：非结构化文档解析（pdf、md、txt 等）

## langchain 应用案例：总结文档

总结

LangChain和LLM最常见的用例之一是总结。您可以总结任何一段文本，但用例涵盖总结通话、文章、书籍、学术论文、法律文件、用户历史记录、表格或财务文件。拥有一个可以快速总结信息的工具非常有帮助。

用例-总结文章、成绩单、聊天记录、Slack/Discord、客户互动、医疗文件、法律文件、播客、推文主题、代码库、产品评论、财务文件

### 短文本摘要

对于短文本摘要，方法很简单，事实上，除了简单的提示说明之外，一般不需要做任何花哨的事情。

```python
import os

# 从本地文件读取key
with open("Openai_api_key.txt", "r") as f:
    OPENAI_API_KEY = f.read().strip()  # strip() 去掉换行、空格，很关键！

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    PromptTemplate,
)

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 创建提示模板
template = """
%指示:
请总结以下文字。
以5岁儿童能理解的方式回答。

%文本:
{text}
"""

prompt = PromptTemplate(
    input_variables=["text"],
    template=template,
)

confusing_text = """
在接下来的 130 年里，争论愈演愈烈。
一些科学家称 Prototaxites为地衣，另一些人称其为真菌，还有一些人坚持认为它是一种树。
“问题是，当你近距离观察它的解剖结构时，它会让人联想到很多不同的东西，但却无法诊断出任何东西，”地球物理学和进化生物学委员会副教授博伊斯说。
“而且它太大了，每当有人说它是什么东西时，其他人都会感到愤怒:‘你怎么会有 20英尺高的地衣？’”
"""

print("------提示开始--------")
final_prompt = prompt.format(text=confusing_text)
print(final_prompt)
print("------提示结束------")

# 我们把内筒传递给LLM，看输出
res = llm.invoke(final_prompt)
print("\n===== LLM输出 =====")
print(res.content)

"""
------提示开始--------

%指示:
请总结以下文字。
以5岁儿童能理解的方式回答。

%文本:

在接下来的 130 年里，争论愈演愈烈。
一些科学家称 Prototaxites为地衣，另一些人称其为真菌，还有一些人坚持认为它是一种树。
“问题是，当你近距离观察它的解剖结构时，它会让人联想到很多不同的东西，但却无法诊断出任何东西，”地球物理学和进化生物学委员会副教授博伊斯说。
“而且它太大了，每当有人说它是什么东西时，其他人都会感到愤怒:‘你怎么会有 20英尺高的地衣？’”


------提示结束------

===== LLM输出 =====
很久很久以前，科学家发现一种高高的东西，叫 **Prototaxites**。

大家一直吵来吵去：
有人说它像“地衣”，有人说它像蘑菇一样的真菌，还有人说它是一棵树。

可是它长得很奇怪，仔细看也像这个、也像那个，就是说不清到底是谁。
而且它有房子那么高，所以很多人不相信：“地衣怎么可能长这么高呀？”

简单说：**大家很多年都搞不懂它到底是什么。**
"""

```

### 较长文本的摘要

此方法也适用于短文本

# langchain
![alt text](image-12.png)



https://my.feishu.cn/wiki/Yh9YwkiFpi8RNTk1IjXc7egRn3f

LangChain由 Harrison Chase 创建于2022年10月，是用于开发智能体工程（Agent Engineering）的平台。
LangChain并不仅仅是一个框架，而是一整个智能体开发平台，包含很多不同的组件。

其中，包含一系列开源的智能体（Agent）开发框架，而且兼容Python和TypeScript两种语言：
- LangChain：用于快速构建智能体，可兼容任何模型提供商。
- LangGraph：从底层一步步控制智能体的构建，包括记忆（Memory）、人机协同（HITL）等
- Deep Agents：用于构建复杂的、处理多步骤的任务的智能体

另外，LangChain还包含一套帮助人工智能团队利用实时生产数据进行持续测试和改进的平台，叫做LangSmith：
2.2.1 安装依赖
首先，要使用LangChain必须先安装LangChain依赖、以及LangChain对模型的支持依赖。
uv add langchain langchain-deepseek

然后，我们要确保在项目的.env环境中配置好api_key:
DEEPSEEK_API_KEY=1
接下来，就可以正式开发了。
开发Agent，基本步骤如下：
1. 加载系统环境变量
2. 定义工具
3. 定义Agent，绑定模型和工具
4. 调用Agent

Langchain提供了 `create_agent` 方法用来快速创建Agent，我们只需要提供好Agent所需的模型（Models）、工具（Tools）即可。