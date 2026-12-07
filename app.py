"""Quantclude 網頁的入口（Hugging Face Spaces 會執行這個檔案；自己電腦上也可以 python app.py）。

金鑰從環境變數 GROQ_API_KEY 讀（Spaces：Settings → Variables and secrets 新增一筆 secret）。
沒有金鑰就自動用離線模式（規則版抽取＋範本結論）。
"""
import os

from assistant import settings, knowledge, interface

if not os.environ.get("GROQ_API_KEY") and settings.MODEL.startswith("groq:"):
    settings.MODEL = "offline"

kb = knowledge.build()
app = interface.build_app(kb)

if __name__ == "__main__":
    interface.launch(app)
