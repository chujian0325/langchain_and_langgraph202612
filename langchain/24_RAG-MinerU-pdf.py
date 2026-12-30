# pip3.15 install mineru-open-sdk
from pathlib import Path
from mineru import MinerU
import os
from dotenv import load_dotenv

# 脚本所在目录，所有路径基于它拼绝对路径，不依赖运行时 cwd
BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")  # 显式读同目录 .env

# 1. 创建客户端
client = MinerU(token=os.getenv("MINERU_TOKEN"))

out_dir = BASE / "resources" / "output"
out_dir.mkdir(parents=True, exist_ok=True)


def handle(result, save_dir=None, md_name=None):
    """先判断 state：done 才打印/保存；failed 打印原因并跳过，避免 save_all 崩"""
    if result.state != "done":
        print(f"[跳过] state={result.state}, error={result.error or result.err_code}")
        return
    print(result.markdown)
    if save_dir:
        result.save_all(str(save_dir))


# 解析文件:
# - Precision（精准模式）：提取所有信息，但速度较慢；
# - Fast（快速模式）：提取主要信息，但可能丢失一些细节。
# 注：教程自带的 sample.pdf 云端会重试失败(failed)，这里改用可正常解析的研报 PDF
result = client.extract(str(BASE / "resources" / "贵州茅台研报.pdf"))
handle(result, save_dir=out_dir)

# 对于扫描件类型的PDF，MinerU处理起来也毫不费力，只需要把OCR参数改为True即可：
# 解析文件，支持各种自定义参数，例如：ocr、
result2 = client.extract(str(BASE / "resources" / "small_ocr.pdf"), ocr=True)
if result2.state == "done":
    print(result2.markdown)
    result2.save_markdown(str(out_dir / "ocr.md"))
else:
    print(f"[跳过] state={result2.state}, error={result2.error or result2.err_code}")
