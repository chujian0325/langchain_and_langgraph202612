from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# 用脚本自身位置拼绝对路径，从哪个目录跑都能找到
pdf_path = Path(__file__).resolve().parent / "resources" / "贵州茅台研报.pdf"

# 初始化并配置文档加载器
loader = PyPDFLoader(
    file_path=str(pdf_path),
    mode="page",  # single: 整个文件作为1页文档. page：按PDF分页
)

# 加载PDF文件，得到list[Document]
docs = loader.load()
print(f"文档数量:{len(docs)}")

# 遍历，得到每一个Document，都包含page_content和metadata两个属性
for index, doc in enumerate(docs):
    print(f"==============Doc_{index}=================")  # 索引
    print("metadata = ", doc.metadata)
    print("page_content = ", doc.page_content)
