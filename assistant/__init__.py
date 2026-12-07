"""Quantclude 研究助理。

檔案分工：
- settings.py：所有可以調整的設定（模型、搜尋方法、資料夾）
- knowledge.py：知識庫，讀檔、切段、建向量、搜尋（RAG 的 Retrieval）
- prompts.py：人設和提問格式
- chat.py：組 prompt、呼叫模型、附上引用來源
- interface.py：Gradio 對話介面
- checks.py：檢查搜尋有沒有找到對的段落
"""
