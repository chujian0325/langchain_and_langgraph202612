import os, getpass


def _set_env(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}: ")


_set_env("OPENAI_API_KEY")


from pprint import pprint
from langchain_core.messages import AIMessage, HumanMessage

messages = [
    AIMessage("你是在研究神经网络吗？"),
]
messages.append(
    HumanMessage("是的，我正在研究神经网络。但是，我还应该了解哪些东西呢？")
)

# for m in messages:
#     m.pretty_print()


from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3.8-max",
    base_url="https://ws-e3k6xagxo7u17mcw.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)

# 我们直接在图节点里面调用llm.invoke


# 重点：MessagesState 内置了 state = {"messages": list}，自带 add_messages reducer！
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState


# 创建节点
def chat_model_node(state: MessagesState):
    return {"messages": llm.invoke(state["messages"])}


# 建立图
builder = StateGraph(MessagesState)
builder.add_node("chat_model_node", chat_model_node)
builder.add_edge(START, "chat_model_node")
builder.add_edge("chat_model_node", END)

graph = builder.compile()

res = graph.invoke({"messages": messages})
print("res", res)
print("\n===== 图运行后的全部消息 =====")
for m in res["messages"]:
    m.pretty_print()

"""
OPENAI_API_KEY: 
res {'messages': [AIMessage(content='你是在研究神经网络吗？', additional_kwargs={}, response_metadata={}, id='2a0b78f0-4d2b-430d-a293-2b973fce0134', tool_calls=[], invalid_tool_calls=[]), HumanMessage(content='是的，我正在研究神经网络。但是，我还应该了解哪些东西呢？', additional_kwargs={}, response_metadata={}, id='8a258a2c-5f15-4a6b-af3a-f02a39e60be3'), AIMessage(content='研究神经网络时，除了“模型本身”，还建议你系统了解下面几块内容。它们会直接影响你能否真正理解、训练、改进和落地神经网络。\n\n---\n\n## 1. 数学基础\n\n神经网络本质上建立在数学和优化理论之上。重点可以放在以下几个方面：\n\n### 线性代数\n神经网络里大量使用向量、矩阵、张量运算。\n\n需要掌握：\n\n- 向量、矩阵、张量\n- 矩阵乘法\n- 转置、逆、秩\n- 特征值与特征向量\n- 奇异值分解，SVD\n- 线性变换的几何意义\n\n尤其要理解：为什么神经网络可以看作一层层线性变换加非线性激活。\n\n---\n\n### 微积分\n训练神经网络的核心是梯度下降，而梯度来自导数和链式法则。\n\n需要掌握：\n\n- 导数、偏导数\n- 链式法则\n- 梯度\n- 雅可比矩阵\n- 反向传播的数学原理\n- 多元函数优化\n\n你至少要能理解：损失函数是如何通过反向传播更新参数的。\n\n---\n\n### 概率与统计\n机器学习处理的是不确定性和数据分布。\n\n需要掌握：\n\n- 随机变量\n- 概率分布\n- 条件概率\n- 贝叶斯思想\n- 期望、方差、协方差\n- 最大似然估计\n- 信息熵、交叉熵、KL 散度\n- 假设检验和置信区间\n\n很多损失函数，比如交叉熵损失，本质上都和概率建模有关。\n\n---\n\n### 优化理论\n神经网络训练其实是一个优化问题。\n\n需要了解：\n\n- 凸优化与非凸优化\n- 梯度下降\n- 随机梯度下降，SGD\n- 动量，Momentum\n- Adam、AdamW 等优化器\n- 学习率调度\n- 局部最小值、鞍点\n- 批量大小对训练的影响\n\n你不需要一开始就精通最优化，但要理解为什么模型能“学会”。\n\n---\n\n## 2. 机器学习基础\n\n神经网络是机器学习的一种方法，但很多基础概念来自更广义的机器学习。\n\n建议掌握：\n\n- 监督学习、无监督学习、半监督学习、强化学习\n- 训练集、验证集、测试集\n- 过拟合与欠拟合\n- 正则化：L1、L2、Dropout\n- 偏差-方差权衡\n- 交叉验证\n- 评价指标：准确率、精确率、召回率、F1、AUC\n- 回归、分类、聚类的区别\n- 特征工程\n- 数据标准化、归一化\n\n如果不理解这些，很容易出现“模型会跑，但不知道为什么效果不好”的情况。\n\n---\n\n## 3. 编程能力\n\n神经网络研究几乎离不开编程。\n\n### Python\nPython 是深度学习最常用的语言。\n\n建议熟悉：\n\n- 基本语法\n- 函数、类、模块\n- 文件读写\n- 虚拟环境\n- 包管理，比如 pip、conda\n- 调试能力\n- 日志和异常处理\n\n---\n\n### 常用库\n你需要熟练使用：\n\n- NumPy：数值计算\n- Pandas：数据处理\n- Matplotlib / Seaborn：可视化\n- Scikit-learn：经典机器学习\n- PyTorch 或 TensorFlow / Keras：深度学习框架\n\n如果你刚开始研究神经网络，我个人比较推荐先学 **PyTorch**，因为它在研究和工业界都很流行，调试也相对直观。\n\n---\n\n## 4. 深度学习核心知识\n\n这部分是神经网络研究的核心。\n\n建议系统学习：\n\n### 基础结构\n- 感知机\n- 多层感知机，MLP\n- 激活函数：ReLU、Sigmoid、Tanh、GELU\n- 前向传播\n- 反向传播\n- 损失函数\n- 批归一化、层归一化\n- Dropout\n- 权重初始化：Xavier、He 初始化\n\n---\n\n### 卷积神经网络，CNN\n主要用于图像、视频等空间数据。\n\n需要了解：\n\n- 卷积层\n- 池化层\n- 感受野\n- 通道数\n- 经典网络：LeNet、AlexNet、VGG、ResNet、EfficientNet\n\n---\n\n### 循环神经网络，RNN / LSTM / GRU\n过去常用于序列数据，比如文本、时间序列。\n\n需要了解：\n\n- 序列建模\n- 长期依赖问题\n- 梯度消失与梯度爆炸\n- LSTM 与 GRU 的动机\n\n不过现在很多文本任务已经被 Transformer 取代，但这部分仍有历史和理解价值。\n\n---\n\n### Transformer\n这是当前大模型时代最核心的架构。\n\n需要重点了解：\n\n- 自注意力机制，Self-Attention\n- 多头注意力\n- Position Encoding\n- Encoder-Decoder 结构\n- BERT、GPT、ViT\n- 大语言模型的基本原理\n- Tokenization\n- Fine-tuning 与 Prompting\n\n如果你研究当前前沿神经网络，Transformer 基本是绕不开的。\n\n---\n\n## 5. 数据能力\n\n神经网络的效果非常依赖数据。很多时候不是模型不行，而是数据有问题。\n\n你需要了解：\n\n- 数据清洗\n- 缺失值处理\n- 异常值处理\n- 数据标注\n- 数据增强\n- 数据分布偏移\n- 类别不平衡\n- 数据泄露\n- 训练集、验证集、测试集划分\n- 数据加载与批处理\n\n尤其在真实项目中，数据质量往往比模型结构更重要。\n\n---\n\n## 6. 模型训练与调参能力\n\n会搭建模型只是第一步，能训练好模型更重要。\n\n需要掌握：\n\n- 学习率选择\n- 批量大小，batch size\n- 早停，Early Stopping\n- 权重衰减，weight decay\n- 梯度裁剪\n- 混合精度训练\n- 学习率预热\n- 余弦退火\n- 模型集成\n- 超参数搜索\n- 实验记录与对比\n\n建议你养成使用实验管理工具的习惯，比如：\n\n- TensorBoard\n- Weights & Biases\n- MLflow\n\n---\n\n## 7. 模型评估与分析能力\n\n神经网络不是只看准确率高不高。\n\n你还应该理解：\n\n- 模型在哪些样本上犯错？\n- 是否过拟合？\n- 是否欠拟合？\n- 是否学到捷径？\n- 是否对数据分布变化敏感？\n- 模型是否公平？\n- 模型是否可解释？\n\n常见方法包括：\n\n- 混淆矩阵\n- ROC / PR 曲线\n- 误差分析\n- 消融实验\n- 可视化特征图\n- Grad-CAM\n- Attention 可视化\n- SHAP、LIME 等解释性方法\n\n---\n\n## 8. 工程部署能力\n\n如果你的研究最终要落地，还需要了解工程化内容。\n\n包括：\n\n- 模型保存与加载\n- 模型推理优化\n- 模型压缩\n- 量化\n- 剪枝\n- 知识蒸馏\n- ONNX\n- TensorRT\n- TorchScript\n- FastAPI / Flask 部署\n- Docker\n- GPU 推理\n- 云服务部署\n\n研究阶段可能暂时用不到，但如果要做实际系统，这些非常重要。\n\n---\n\n## 9. 当前前沿方向\n\n神经网络有很多分支，你可以根据自己的兴趣选择深入。\n\n常见方向包括：\n\n### 计算机视觉\n- 图像分类\n- 目标检测\n- 图像分割\n- 图像生成\n- 视频理解\n\n### 自然语言处理\n- 大语言模型\n- 文本分类\n- 机器翻译\n- 问答系统\n- 检索增强生成，RAG\n- Agent 系统\n\n### 语音\n- 语音识别\n- 语音合成\n- 说话人识别\n\n### 多模态\n- 图文模型\n- 视频理解\n- CLIP、BLIP、GPT-4V 类模型\n\n### 强化学习\n- 游戏智能体\n- 机器人控制\n- RLHF\n- 大模型对齐\n\n### 生成式模型\n- GAN\n- VAE\n- Diffusion Model\n- Flow Matching\n- 文生图、文生视频\n\n---\n\n## 10. 论文阅读能力\n\n神经网络领域发展非常快，很多最新成果都来自论文。\n\n建议你逐步学会：\n\n- 读 arXiv 论文\n- 看会议论文：NeurIPS、ICML、ICLR、CVPR、ACL、EMNLP\n- 复现论文实验\n- 理解 baseline\n- 看懂消融实验\n- 判断论文方法是否真的有效\n- 追踪 GitHub 开源实现\n\n刚开始可以读经典论文，例如：\n\n- AlexNet\n- ResNet\n- Batch Normalization\n- Transformer: Attention Is All You Need\n- BERT\n- GPT 系列\n- CLIP\n- Stable Diffusion / DDPM\n\n---\n\n## 11. 伦理、安全与限制\n\n随着大模型越来越强，这些问题也越来越重要。\n\n你需要了解：\n\n- 数据隐私\n- 模型偏见\n- 幻觉问题\n- 对抗攻击\n- 模型安全对齐\n- 可解释性\n- 滥用风险\n- 版权与合规\n\n尤其是研究神经网络的人，不能只关心效果，也要关心模型的影响和边界。\n\n---\n\n## 一个推荐学习路线\n\n如果你不知道从哪里开始，可以按这个顺序：\n\n### 第一阶段：基础\n1. Python  \n2. NumPy / Pandas  \n3. 线性代数、微积分、概率统计  \n4. 机器学习基本概念  \n\n### 第二阶段：神经网络入门\n1. 手动实现简单感知机和 MLP  \n2. 理解前向传播和反向传播  \n3. 使用 PyTorch 训练简单模型  \n4. 学习损失函数、优化器、正则化  \n\n### 第三阶段：深度学习进阶\n1. CNN  \n2. RNN / LSTM  \n3. Transformer  \n4. 预训练与微调  \n\n### 第四阶段：选择方向\n选一个你感兴趣的方向深入：\n\n- 计算机视觉  \n- 自然语言处理  \n- 多模态  \n- 生成模型  \n- 强化学习  \n- 大模型应用  \n\n### 第五阶段：研究与复现\n1. 阅读经典论文  \n2. 复现代码  \n3. 做实验对比  \n4. 写总结或论文  \n5. 尝试提出改进  \n\n---\n\n## 最重要的一点\n\n研究神经网络，不建议一开始只追求“跑通模型”。\n\n更重要的是理解：\n\n- 数据是什么样？\n- 模型为什么这样设计？\n- 损失函数为什么这样定义？\n- 训练为什么不收敛？\n- 过拟合是什么原因？\n- 结果提升到底来自哪里？\n\n这样你才能从“使用神经网络”进阶到“研究神经网络”。\n\n如果你愿意，我也可以根据你的目标，比如：\n\n- 想做科研论文\n- 想做大模型\n- 想做计算机视觉\n- 想做自然语言处理\n- 想做工程落地\n\n给你定制一个更具体的学习路线。', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 2509, 'prompt_tokens': 91, 'total_tokens': 2600, 'completion_tokens_details': {'accepted_prediction_tokens': None, 'audio_tokens': None, 'reasoning_tokens': 132, 'rejected_prediction_tokens': None, 'text_tokens': 2509}, 'prompt_tokens_details': {'audio_tokens': None, 'cache_write_tokens': None, 'cached_tokens': 0, 'image_tokens': None, 'text_tokens': 91}}, 'model_provider': 'openai', 'model_name': 'qwen3.8-max', 'system_fingerprint': None, 'id': 'chatcmpl-61fc6b44-5c69-93af-a6dd-18460a8c4937', 'finish_reason': 'stop', 'logprobs': None, 'normalized_finish_reason': 'stop'}, id='lc_run--01a21682-a822-75a1-b6d6-22a360596165-0', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 91, 'output_tokens': 2509, 'total_tokens': 2600, 'input_token_details': {'cache_read': 0}, 'output_token_details': {'reasoning': 132}})]}

===== 图运行后的全部消息 =====
================================== Ai Message ==================================

你是在研究神经网络吗？
================================ Human Message =================================

是的，我正在研究神经网络。但是，我还应该了解哪些东西呢？
================================== Ai Message ==================================

研究神经网络时，除了“模型本身”，还建议你系统了解下面几块内容。它们会直接影响你能否真正理解、训练、改进和落地神经网络。

---

## 1. 数学基础

神经网络本质上建立在数学和优化理论之上。重点可以放在以下几个方面：

### 线性代数
神经网络里大量使用向量、矩阵、张量运算。

需要掌握：

- 向量、矩阵、张量
- 矩阵乘法
- 转置、逆、秩
- 特征值与特征向量
- 奇异值分解，SVD
- 线性变换的几何意义

尤其要理解：为什么神经网络可以看作一层层线性变换加非线性激活。

---

### 微积分
训练神经网络的核心是梯度下降，而梯度来自导数和链式法则。

需要掌握：

- 导数、偏导数
- 链式法则
- 梯度
- 雅可比矩阵
- 反向传播的数学原理
- 多元函数优化

你至少要能理解：损失函数是如何通过反向传播更新参数的。

---

### 概率与统计
机器学习处理的是不确定性和数据分布。

需要掌握：

- 随机变量
- 概率分布
- 条件概率
- 贝叶斯思想
- 期望、方差、协方差
- 最大似然估计
- 信息熵、交叉熵、KL 散度
- 假设检验和置信区间

很多损失函数，比如交叉熵损失，本质上都和概率建模有关。

---

### 优化理论
神经网络训练其实是一个优化问题。

需要了解：

- 凸优化与非凸优化
- 梯度下降
- 随机梯度下降，SGD
- 动量，Momentum
- Adam、AdamW 等优化器
- 学习率调度
- 局部最小值、鞍点
- 批量大小对训练的影响

你不需要一开始就精通最优化，但要理解为什么模型能“学会”。

---

## 2. 机器学习基础

神经网络是机器学习的一种方法，但很多基础概念来自更广义的机器学习。

建议掌握：

- 监督学习、无监督学习、半监督学习、强化学习
- 训练集、验证集、测试集
- 过拟合与欠拟合
- 正则化：L1、L2、Dropout
- 偏差-方差权衡
- 交叉验证
- 评价指标：准确率、精确率、召回率、F1、AUC
- 回归、分类、聚类的区别
- 特征工程
- 数据标准化、归一化

如果不理解这些，很容易出现“模型会跑，但不知道为什么效果不好”的情况。

---

## 3. 编程能力

神经网络研究几乎离不开编程。

### Python
Python 是深度学习最常用的语言。

建议熟悉：

- 基本语法
- 函数、类、模块
- 文件读写
- 虚拟环境
- 包管理，比如 pip、conda
- 调试能力
- 日志和异常处理

---

### 常用库
你需要熟练使用：

- NumPy：数值计算
- Pandas：数据处理
- Matplotlib / Seaborn：可视化
- Scikit-learn：经典机器学习
- PyTorch 或 TensorFlow / Keras：深度学习框架

如果你刚开始研究神经网络，我个人比较推荐先学 **PyTorch**，因为它在研究和工业界都很流行，调试也相对直观。

---

## 4. 深度学习核心知识

这部分是神经网络研究的核心。

建议系统学习：

### 基础结构
- 感知机
- 多层感知机，MLP
- 激活函数：ReLU、Sigmoid、Tanh、GELU
- 前向传播
- 反向传播
- 损失函数
- 批归一化、层归一化
- Dropout
- 权重初始化：Xavier、He 初始化

---

### 卷积神经网络，CNN
主要用于图像、视频等空间数据。

需要了解：

- 卷积层
- 池化层
- 感受野
- 通道数
- 经典网络：LeNet、AlexNet、VGG、ResNet、EfficientNet

---

### 循环神经网络，RNN / LSTM / GRU
过去常用于序列数据，比如文本、时间序列。

需要了解：

- 序列建模
- 长期依赖问题
- 梯度消失与梯度爆炸
- LSTM 与 GRU 的动机

不过现在很多文本任务已经被 Transformer 取代，但这部分仍有历史和理解价值。

---

### Transformer
这是当前大模型时代最核心的架构。

需要重点了解：

- 自注意力机制，Self-Attention
- 多头注意力
- Position Encoding
- Encoder-Decoder 结构
- BERT、GPT、ViT
- 大语言模型的基本原理
- Tokenization
- Fine-tuning 与 Prompting

如果你研究当前前沿神经网络，Transformer 基本是绕不开的。

---

## 5. 数据能力

神经网络的效果非常依赖数据。很多时候不是模型不行，而是数据有问题。

你需要了解：

- 数据清洗
- 缺失值处理
- 异常值处理
- 数据标注
- 数据增强
- 数据分布偏移
- 类别不平衡
- 数据泄露
- 训练集、验证集、测试集划分
- 数据加载与批处理

尤其在真实项目中，数据质量往往比模型结构更重要。

---

## 6. 模型训练与调参能力

会搭建模型只是第一步，能训练好模型更重要。

需要掌握：

- 学习率选择
- 批量大小，batch size
- 早停，Early Stopping
- 权重衰减，weight decay
- 梯度裁剪
- 混合精度训练
- 学习率预热
- 余弦退火
- 模型集成
- 超参数搜索
- 实验记录与对比

建议你养成使用实验管理工具的习惯，比如：

- TensorBoard
- Weights & Biases
- MLflow

---

## 7. 模型评估与分析能力

神经网络不是只看准确率高不高。

你还应该理解：

- 模型在哪些样本上犯错？
- 是否过拟合？
- 是否欠拟合？
- 是否学到捷径？
- 是否对数据分布变化敏感？
- 模型是否公平？
- 模型是否可解释？

常见方法包括：

- 混淆矩阵
- ROC / PR 曲线
- 误差分析
- 消融实验
- 可视化特征图
- Grad-CAM
- Attention 可视化
- SHAP、LIME 等解释性方法

---

## 8. 工程部署能力

如果你的研究最终要落地，还需要了解工程化内容。

包括：

- 模型保存与加载
- 模型推理优化
- 模型压缩
- 量化
- 剪枝
- 知识蒸馏
- ONNX
- TensorRT
- TorchScript
- FastAPI / Flask 部署
- Docker
- GPU 推理
- 云服务部署

研究阶段可能暂时用不到，但如果要做实际系统，这些非常重要。

---

## 9. 当前前沿方向

神经网络有很多分支，你可以根据自己的兴趣选择深入。

常见方向包括：

### 计算机视觉
- 图像分类
- 目标检测
- 图像分割
- 图像生成
- 视频理解

### 自然语言处理
- 大语言模型
- 文本分类
- 机器翻译
- 问答系统
- 检索增强生成，RAG
- Agent 系统

### 语音
- 语音识别
- 语音合成
- 说话人识别

### 多模态
- 图文模型
- 视频理解
- CLIP、BLIP、GPT-4V 类模型

### 强化学习
- 游戏智能体
- 机器人控制
- RLHF
- 大模型对齐

### 生成式模型
- GAN
- VAE
- Diffusion Model
- Flow Matching
- 文生图、文生视频

---

## 10. 论文阅读能力

神经网络领域发展非常快，很多最新成果都来自论文。

建议你逐步学会：

- 读 arXiv 论文
- 看会议论文：NeurIPS、ICML、ICLR、CVPR、ACL、EMNLP
- 复现论文实验
- 理解 baseline
- 看懂消融实验
- 判断论文方法是否真的有效
- 追踪 GitHub 开源实现

刚开始可以读经典论文，例如：

- AlexNet
- ResNet
- Batch Normalization
- Transformer: Attention Is All You Need
- BERT
- GPT 系列
- CLIP
- Stable Diffusion / DDPM

---

## 11. 伦理、安全与限制

随着大模型越来越强，这些问题也越来越重要。

你需要了解：

- 数据隐私
- 模型偏见
- 幻觉问题
- 对抗攻击
- 模型安全对齐
- 可解释性
- 滥用风险
- 版权与合规

尤其是研究神经网络的人，不能只关心效果，也要关心模型的影响和边界。

---

## 一个推荐学习路线

如果你不知道从哪里开始，可以按这个顺序：

### 第一阶段：基础
1. Python  
2. NumPy / Pandas  
3. 线性代数、微积分、概率统计  
4. 机器学习基本概念  

### 第二阶段：神经网络入门
1. 手动实现简单感知机和 MLP  
2. 理解前向传播和反向传播  
3. 使用 PyTorch 训练简单模型  
4. 学习损失函数、优化器、正则化  

### 第三阶段：深度学习进阶
1. CNN  
2. RNN / LSTM  
3. Transformer  
4. 预训练与微调  

### 第四阶段：选择方向
选一个你感兴趣的方向深入：

- 计算机视觉  
- 自然语言处理  
- 多模态  
- 生成模型  
- 强化学习  
- 大模型应用  

### 第五阶段：研究与复现
1. 阅读经典论文  
2. 复现代码  
3. 做实验对比  
4. 写总结或论文  
5. 尝试提出改进  

---

## 最重要的一点

研究神经网络，不建议一开始只追求“跑通模型”。

更重要的是理解：

- 数据是什么样？
- 模型为什么这样设计？
- 损失函数为什么这样定义？
- 训练为什么不收敛？
- 过拟合是什么原因？
- 结果提升到底来自哪里？

这样你才能从“使用神经网络”进阶到“研究神经网络”。

如果你愿意，我也可以根据你的目标，比如：

- 想做科研论文
- 想做大模型
- 想做计算机视觉
- 想做自然语言处理
- 想做工程落地

给你定制一个更具体的学习路线。
"""