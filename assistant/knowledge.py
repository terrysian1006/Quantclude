"""知識庫（RAG 的 R：Retrieval，找資料）。

做的事情分三步，和上課講的 RAG 一樣：
1. 讀檔：knowledge 資料夾裡的筆記，加上 results 資料夾裡工具產生的報告（都是 md 檔）。
2. 切段：照 md 的標題切成一段一段（上課說的「自己切成自己想要的樣子」），
   每段記住它來自哪個檔案、哪個標題。太長的段落再從空行或表格列之間切開，表格會保留表頭。
3. 向量化與搜尋：把每段文字變成向量，問題也變成向量，找最像的幾段。
   預設用 TF-IDF（不用下載模型）；settings.SEARCH_METHOD 改成 "embedding" 就用 embedding 模型。

主要用法：
    kb = build()                     # 讀檔、切段、建向量
    results = kb.search("什麼是 t 值")  # 回傳 [(段落, 分數), ...]
"""
import json
import re
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from . import settings


@dataclass
class Chunk:
    """知識庫裡的一段文字。"""
    source: str    # 檔名，例如 01_glossary.md 或 results/TARGET_PRICE_REPORT.md
    title: str     # 檔案的大標題（第一個 # 標題）
    heading: str   # 這段所在的標題路徑，例如「t 值 > Newey-West t 值」
    text: str      # 內文

    def label(self):
        """給人看的出處：檔名 > 標題。"""
        return f"{self.source} > {self.heading}" if self.heading else self.source


# ---------------------------------------------------------------
# 1. 讀檔
# ---------------------------------------------------------------
def load_documents(knowledge_dir=None, results_dir=None, results_files=None):
    """回傳 [(顯示用檔名, 檔案內容), ...]。找不到的報告直接跳過（印出來提醒）。"""
    knowledge_dir = Path(knowledge_dir or settings.KNOWLEDGE_DIR)
    results_dir = Path(results_dir or settings.RESULTS_DIR)
    results_files = results_files or settings.RESULTS_FILES

    documents = []
    for path in sorted(knowledge_dir.glob("*.md")):
        documents.append((path.name, path.read_text(encoding="utf-8")))

    for name in results_files:
        path = results_dir / name
        if path.exists():
            documents.append((f"results/{name}", path.read_text(encoding="utf-8")))
        else:
            print(f"（提醒）找不到報告 {path}，先跳過")
    for name in getattr(settings, "OPTIONAL_RESULTS_FILES", []):
        path = results_dir / name
        if path.exists():
            documents.append((f"results/{name}", path.read_text(encoding="utf-8")))
    return documents


# ---------------------------------------------------------------
# 2. 切段
# ---------------------------------------------------------------
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


def _sections(text):
    """照標題切：回傳 [(標題路徑 list, 內文), ...]。第一個 # 標題當作整份檔案的大標題。"""
    path, lines, sections = [], [], []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            sections.append((list(path), "\n".join(lines).strip()))
            level = len(match.group(1))
            path = path[:level - 1] + [""] * max(0, level - 1 - len(path)) + [match.group(2).strip()]
            lines = []
        else:
            lines.append(line)
    sections.append((list(path), "\n".join(lines).strip()))
    return [(p, body) for p, body in sections if body]


def _split_long(body, max_chars):
    """段落太長時切開：先照空行分成小塊，再把小塊湊到不超過 max_chars。
    表格太長時照列切開，每一塊都重新加上表頭，AI 才看得懂每一欄是什麼。"""
    if len(body) <= max_chars:
        return [body]
    blocks = []
    for block in re.split(r"\n\s*\n", body):
        lines = block.splitlines()
        is_table = len(lines) > 2 and lines[0].startswith("|") and set(lines[1].replace("|", "").strip()) <= set("-: ")
        is_code = len(lines) > 3 and lines[0].startswith("```") and lines[-1].startswith("```")
        if (is_table or is_code) and len(block) > max_chars:
            # 表格：表頭兩行；程式區塊（pandas 印出來的表）：``` 加欄名一行，結尾補 ```
            header, rows, footer = (lines[:2], lines[2:], []) if is_table else (lines[:2], lines[2:-1], [lines[-1]])
            piece = []
            for row in rows:
                if piece and len("\n".join(header + piece + [row] + footer)) > max_chars:
                    blocks.append("\n".join(header + piece + footer))
                    piece = []
                piece.append(row)
            if piece:
                blocks.append("\n".join(header + piece + footer))
        else:
            blocks.append(block)

    pieces, current = [], ""
    for block in blocks:
        if current and len(current) + len(block) + 2 > max_chars:
            pieces.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        pieces.append(current)
    return pieces


def split_markdown(source, text, max_chars=None):
    """把一份 md 檔切成 Chunk 的清單。"""
    max_chars = max_chars or settings.CHUNK_MAX_CHARS
    chunks, title = [], source
    for path, body in _sections(text):
        if path and path[0]:
            title = path[0]
        heading = " > ".join(p for p in path[1:] if p)
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(source=source, title=title, heading=heading, text=piece))
    # 太短的段落（例如只有一句章節副標）單獨存在會干擾搜尋，併到下一段的開頭
    merged = []
    for chunk in reversed(chunks):
        if len(chunk.text) < MIN_CHUNK_CHARS and merged:
            merged[-1].text = f"{chunk.text}\n\n{merged[-1].text}"
        else:
            merged.append(chunk)
    merged.reverse()
    # 檔案最後一段如果太短，沒有下一段可以併，就併到前一段的結尾
    if len(merged) > 1 and len(merged[-1].text) < MIN_CHUNK_CHARS and merged[-1].source == merged[-2].source:
        merged[-2].text = f"{merged[-2].text}\n\n{merged.pop().text}"
    return merged


# 少於這個字數的段落會併到下一段
MIN_CHUNK_CHARS = 40


# ---------------------------------------------------------------
# 3. 向量化與搜尋
# ---------------------------------------------------------------
def _search_text(chunk):
    """拿來比對的文字：標題放兩次，讓標題的字比較重要。"""
    head = f"{chunk.title} {chunk.heading}"
    return f"{head}\n{head}\n{chunk.text}"


class KnowledgeBase:
    """知識庫：一堆段落，加上它們的向量。"""

    def __init__(self, chunks, method=None):
        self.chunks = list(chunks)
        self.method = method or settings.SEARCH_METHOD
        self._vectorizer = None   # TF-IDF 用
        self._model = None        # embedding 用
        self.vectors = None

    # ---- 建向量 ----
    def build_vectors(self):
        texts = [_search_text(c) for c in self.chunks]
        if self.method == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            # 中文沒有空格，所以用「單字和連續兩個字」當作詞（字元 n-gram）
            self._vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2),
                                               sublinear_tf=True, lowercase=True)
            self.vectors = self._vectorizer.fit_transform(texts)
        elif self.method == "embedding":
            # e5 模型的規定：文件前面加 "passage: "，問題前面加 "query: "
            self.vectors = self._embed([f"passage: {t}" for t in texts])
        else:
            raise ValueError(f"不認得的搜尋方法：{self.method}（只能是 tfidf 或 embedding）")
        return self

    def _embed(self, texts):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ImportError("embedding 方法需要 sentence-transformers：先執行 %pip install sentence-transformers") from error
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False))

    # ---- 搜尋 ----
    def search(self, question, top_k=None, min_score=None):
        """回傳最像的幾段：[(Chunk, 相似度), ...]，相似度 0 到 1，由高到低。"""
        top_k = top_k or settings.TOP_K
        min_score = settings.MIN_SCORE if min_score is None else min_score
        if self.vectors is None:
            self.build_vectors()
        if self.method == "tfidf":
            query = self._vectorizer.transform([question])
            scores = (self.vectors @ query.T).toarray().ravel()   # 兩邊都已經正規化，內積就是餘弦相似度
        else:
            query = self._embed([f"query: {question}"])[0]
            scores = self.vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]

    # ---- 摘要 ----
    def summary(self):
        """每個檔案切成幾段，給人檢查用。"""
        import pandas as pd
        table = pd.DataFrame([{"檔案": c.source, "字數": len(c.text)} for c in self.chunks])
        return (table.groupby("檔案", sort=False)
                     .agg(段數=("字數", "size"), 總字數=("字數", "sum"), 最長一段=("字數", "max")))

    # ---- 存檔與讀檔 ----
    def save(self, path=None):
        """存成 zip（像上課作業的 vector_embedding.zip）：段落存 json；embedding 的向量另外存。
        TF-IDF 每次讀檔時重算就好（不到一秒），所以不存向量。"""
        path = Path(path or settings.INDEX_FILE)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            info = {"method": self.method, "embedding_model": settings.EMBEDDING_MODEL,
                    "chunks": [asdict(c) for c in self.chunks]}
            archive.writestr("chunks.json", json.dumps(info, ensure_ascii=False, indent=1))
            if self.method == "embedding" and self.vectors is not None:
                with archive.open("vectors.npy", "w") as handle:
                    np.save(handle, self.vectors)
        return path


def load(path=None):
    """讀回 save() 存的 zip。"""
    path = Path(path or settings.INDEX_FILE)
    with zipfile.ZipFile(path) as archive:
        info = json.loads(archive.read("chunks.json").decode("utf-8"))
        kb = KnowledgeBase([Chunk(**c) for c in info["chunks"]], method=info["method"])
        if kb.method == "embedding" and "vectors.npy" in archive.namelist():
            with archive.open("vectors.npy") as handle:
                kb.vectors = np.load(handle)
            return kb
    return kb.build_vectors()


def build(knowledge_dir=None, results_dir=None, method=None):
    """讀檔、切段、建向量，回傳 KnowledgeBase。"""
    chunks = []
    for source, text in load_documents(knowledge_dir, results_dir):
        chunks.extend(split_markdown(source, text))
    return KnowledgeBase(chunks, method=method).build_vectors()


def format_sources(results):
    """把搜尋結果排成要給 AI 看的文字，每段前面標 [來源 n]。"""
    parts = []
    for number, (chunk, _score) in enumerate(results, start=1):
        parts.append(f"[來源 {number}] {chunk.label()}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)
