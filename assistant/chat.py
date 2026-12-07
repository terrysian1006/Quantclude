"""回答一個問題（RAG 的 A 和 G：Augmented Generation）。

流程：
1. 去知識庫找最像的幾段（knowledge.KnowledgeBase.search）。
2. 把找到的段落和問題，照 prompts.RAG_TEMPLATE 組成新的 prompt。
3. 加上人設（system）和最近幾輪對話，交給模型回答（aisuite，上課教的寫法）。
4. 回答後面附上「引用來源」，讓使用者自己對照原文。

settings.MODEL 設成 "offline" 時不呼叫模型，只把找到的段落列出來（沒有金鑰或額度用完時用）。
"""
import os
import time

from . import settings
from .knowledge import format_sources
from .prompts import SYSTEM_PROMPT, RAG_TEMPLATE, NO_SOURCE_NOTE

_client = None


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def ask_groq_direct(messages, temperature=None, max_tokens=None, model=None):
    """直接呼叫 Groq，不經過 aisuite。
    為什麼：aisuite 會把 Groq 回傳的「結束原因」（finish_reason）和 AI 內部的推理丟掉，
    AI 回空白時就查不到原因。這裡把它們記在 LAST_REPLY_INFO，回傳的文字和 ask_model 一樣。"""
    import requests
    temperature = settings.TEMPERATURE if temperature is None else temperature
    max_tokens = settings.MAX_TOKENS if max_tokens is None else max_tokens
    name = (model or settings.MODEL).split(":", 1)[1]
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise RuntimeError("找不到金鑰。請確認筆記本第 2 步有讀到 GROQ_API_KEY。")
    waits = list(getattr(settings, "RATE_LIMIT_WAITS", [15, 30]))
    while True:
        response = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, timeout=120,
                                 json={"model": name, "messages": messages,
                                       "temperature": temperature, "max_tokens": max_tokens})
        if response.status_code == 429 and waits:
            seconds = waits.pop(0)
            print(f"  請求太頻繁（429），等 {seconds} 秒再試")
            time.sleep(seconds)
            continue
        if response.status_code != 200:
            raise RuntimeError(friendly_error(f"{response.status_code} {response.text[:300]}"))
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
        LAST_REPLY_INFO.clear()
        LAST_REPLY_INFO["finish_reason"] = choice.get("finish_reason")
        LAST_REPLY_INFO["tool_calls"] = bool(message.get("tool_calls"))
        LAST_REPLY_INFO["reasoning_chars"] = len(str(message.get("reasoning") or ""))
        LAST_REPLY_INFO["output_tokens"] = (data.get("usage") or {}).get("completion_tokens")
        LAST_REPLY_INFO["max_tokens"] = max_tokens
        return (message.get("content") or "").strip()


def _get_client():
    """第一次用到時才建立 aisuite 的 client（沒裝 aisuite 也能用 offline 模式）。"""
    global _client
    if _client is None:
        import aisuite as ai
        _client = ai.Client()
    return _client


def friendly_error(error):
    """把常見的 API 錯誤翻成白話，告訴使用者下一步怎麼做。"""
    text = str(error)
    lower = text.lower()
    if "api key is missing" in lower or ("api_key" in lower and "missing" in lower):
        return "找不到金鑰。請確認筆記本第 2 步有讀到 GROQ_API_KEY（或你換用的那一家的金鑰）。"
    if "401" in text or "invalid api key" in lower or "invalid_api_key" in lower:
        return "金鑰不正確或已失效。請到供應商網站重新產生一把，更新 secret_keys.py 或 Colab 的 Secrets。"
    if "429" in text or "rate limit" in lower or "rate_limit" in lower:
        return ("免費額度暫時用完了（429：請求太頻繁或今天的用量到上限）。"
                "可以等一下再問、換別家的金鑰（settings.MODEL），或先把 settings.MODEL 改成 \"offline\" 只看搜尋結果。")
    if "402" in text or "insufficient" in lower or "billing" in lower or "blocked_api_access" in lower:
        return "這把金鑰的餘額或付費設定有問題（402／帳務限制）。請到供應商的帳務頁面確認。"
    if "connection" in lower or "timed out" in lower or "timeout" in lower:
        return "連不上 AI 供應商，請檢查網路（手機熱點有時候會斷）後再試一次。"
    return f"呼叫模型時出錯：{text[:300]}"


# 最近一次呼叫模型的狀況（AI 回了空白時，用來查原因：字數用完？還是它想用自己的工具呼叫格式？）
LAST_REPLY_INFO = {}


def _remember_reply(response):
    """記下結束原因、有沒有原生工具呼叫、內部「想」了多少字。拿不到的欄位就跳過。"""
    LAST_REPLY_INFO.clear()
    try:
        choice = response.choices[0]
        message = choice.message
        LAST_REPLY_INFO["finish_reason"] = getattr(choice, "finish_reason", None)
        LAST_REPLY_INFO["tool_calls"] = bool(getattr(message, "tool_calls", None))
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""
        LAST_REPLY_INFO["reasoning_chars"] = len(str(reasoning))
    except Exception:
        pass


def ask_model(messages, temperature=None, max_tokens=None, model=None):
    """把對話交給模型，回傳模型的文字回答。出錯時丟出 RuntimeError（訊息是白話的）。
    temperature、max_tokens、model 不填就用 settings 的值（抽取新聞時溫度設成 0，讓結果可以重現；
    model 只有對照實驗會換，例如同一把 Groq 金鑰換成小一點的模型）。"""
    temperature = settings.TEMPERATURE if temperature is None else temperature
    max_tokens = settings.MAX_TOKENS if max_tokens is None else max_tokens
    waits = list(getattr(settings, "RATE_LIMIT_WAITS", [15, 30]))
    while True:
        try:
            response = _get_client().chat.completions.create(
                model=model or settings.MODEL, messages=messages,
                temperature=temperature, max_tokens=max_tokens)
            _remember_reply(response)
            return (response.choices[0].message.content or "").strip()
        except Exception as error:   # aisuite 會把各家的錯誤包成 LLMError，這裡統一處理
            text = str(error).lower()
            if waits and ("429" in text or "rate limit" in text or "rate_limit" in text):
                # 免費額度是「每分鐘幾次」：等一下通常就好；等完還是不行才放棄
                seconds = waits.pop(0)
                print(f"  請求太頻繁（429），等 {seconds} 秒再試")
                time.sleep(seconds)
                continue
            raise RuntimeError(friendly_error(error)) from error


def _content_text(content):
    """Gradio 不同版本的對話內容格式不一樣（字串、字典或清單），統一轉成字串。"""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or content.get("content") or ""
    if isinstance(content, (list, tuple)):
        return "\n".join(_content_text(part) for part in content)
    return str(content or "")


def history_messages(history, turns=None):
    """把 Gradio 的對話歷史轉成模型看得懂的格式，只留最近幾輪。
    舊回答後面的「引用來源」清單拿掉，避免模型把它當成新的資料。"""
    turns = settings.HISTORY_TURNS if turns is None else turns
    messages = []
    for item in history or []:
        if isinstance(item, dict):
            role, text = item.get("role"), _content_text(item.get("content"))
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text.split(SOURCE_HEADER)[0].strip()})
        elif isinstance(item, (list, tuple)) and len(item) == 2:   # 舊版 Gradio：[使用者, 助理]
            user, bot = item
            if user:
                messages.append({"role": "user", "content": _content_text(user)})
            if bot:
                messages.append({"role": "assistant", "content": _content_text(bot).split(SOURCE_HEADER)[0].strip()})
    return messages[-2 * turns:] if turns else []


SOURCE_HEADER = "\n\n---\n**引用來源**"


def source_list(results):
    """回答下面的來源清單：編號、檔名 > 標題、相似度。"""
    if not results:
        return f"{SOURCE_HEADER}\n\n{NO_SOURCE_NOTE}"
    lines = [f"- [來源 {n}] {chunk.label()}（相似度 {score:.2f}）" for n, (chunk, score) in enumerate(results, 1)]
    return f"{SOURCE_HEADER}\n\n" + "\n".join(lines)


def offline_answer(question, results):
    """不呼叫模型時的回答：直接列出找到的段落（每段最多 900 字）。"""
    if not results:
        return f"（離線模式）{NO_SOURCE_NOTE}。可以換個說法再問一次。"
    parts = [f"（離線模式，沒有呼叫 AI，以下是知識庫裡和「{question}」最像的段落）"]
    for n, (chunk, _score) in enumerate(results, 1):
        snippet = chunk.text if len(chunk.text) <= 900 else chunk.text[:900] + "……"
        parts.append(f"**[來源 {n}] {chunk.label()}**\n\n{snippet}")
    return "\n\n".join(parts)


def build_messages(question, history, results):
    """組出要交給模型的完整對話：人設 → 最近幾輪對話 → 這次的資料和問題。"""
    sources = format_sources(results) if results else NO_SOURCE_NOTE
    return ([{"role": "system", "content": SYSTEM_PROMPT}]
            + history_messages(history)
            + [{"role": "user", "content": RAG_TEMPLATE.format(sources=sources, question=question)}])


def answer(question, history, kb):
    """回答一個問題，回傳 markdown 字串（回答＋引用來源）。"""
    question = (question or "").strip()
    if not question:
        return "請輸入一個問題。"
    results = kb.search(question)
    if settings.MODEL == "offline":
        return offline_answer(question, results) + source_list(results)
    try:
        reply = ask_model(build_messages(question, history, results))
    except RuntimeError as error:
        return f"**{error}**\n\n" + offline_answer(question, results) + source_list(results)
    return reply + source_list(results)
