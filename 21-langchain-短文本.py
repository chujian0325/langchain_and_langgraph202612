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
