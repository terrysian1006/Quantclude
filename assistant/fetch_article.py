"""自動抓新聞原文：程式抓網頁、只留正文，再交給 AI 讀。

分工：Groq 的 AI 不會上網，所以「抓」由這個檔案做，「讀」才交給 extraction.py。

目錄
1. 網址整理（Google 新聞的轉址連結要先解開）
2. 下載網頁
3. 只留正文、讀網頁標的發佈日期
4. 抓一則、抓一批
5. 和人工貼的原文比一比（量自動抓的成功率）
6. 存成 news_fetched.md（格式和 news_raw.md 一樣）

不自動抓的網站：settings.NO_AUTO_FETCH_SITES 裡的網站（Yahoo、聯合報系）規定不允許，
程式碰到就不下載，請使用者手動貼原文。

著作權：抓到的全文只存在自己的電腦或 Colab（data/news_fetched.md 已寫進 .gitignore），
不上傳 GitHub；公開版只放兩三句摘錄。
"""

import re
import time

import pandas as pd

from . import settings

USER_AGENT = settings.USER_AGENT   # 照實說是研究用的小程式（設定在 settings.py）


# ---------------------------------------------------------------
# 1. 網址整理
# ---------------------------------------------------------------
def clean_url(url):
    """拿掉 Word／Google 文件加的反斜線、前後空白，和追蹤用的參數（fbclid、utm_）。"""
    url = re.sub(r"\\(.)", r"\1", str(url or "").strip())
    url = re.sub(r"[?&](fbclid|utm_[a-z]+)=[^&#]*", "", url)
    if "?" not in url and "&" in url:          # 第一個參數被拿掉時，把「&」改回「?」
        url = url.replace("&", "?", 1)
    return url.rstrip("?&")


def resolve_url(url, decode=None):
    """Google 新聞 RSS 給的是 news.google.com 的轉址連結，要先換成新聞網站的真正網址。
    回傳 (真正網址, 問題)；成功時問題是空字串。decode 可換成假的函式（測試用）。"""
    url = clean_url(url)
    if "news.google.com" not in url:
        return url, ""
    if decode is None:
        try:
            from googlenewsdecoder import gnewsdecoder as decode
        except ImportError:
            return url, "Google 新聞連結需要 googlenewsdecoder 套件（第 1 步會安裝）"
    try:
        result = decode(url, interval=1)
    except Exception as error:
        return url, f"Google 新聞連結解不開（{type(error).__name__}）"
    if result.get("status") or result.get("success"):
        return result.get("decoded_url", url), ""
    return url, "Google 新聞連結解不開（" + str(result.get("message", ""))[:60] + "）"


# ---------------------------------------------------------------
# 2. 下載網頁
# ---------------------------------------------------------------
def download(url, get=None):
    """下載網頁 HTML。回傳 (html, 問題)。get 可換成假的函式（測試用）。"""
    if get is None:
        import requests
        get = requests.get
    try:
        response = get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9"},
                       timeout=settings.FETCH_TIMEOUT)
    except Exception as error:
        return "", f"連不上（{type(error).__name__}）"
    status = getattr(response, "status_code", 200)
    if status in (401, 402, 403):
        return "", f"網站拒絕（{status}，可能擋機器人或要登入）"
    if status >= 400:
        return "", f"網頁打不開（{status}）"
    # 有些台灣網站是 Big5，requests 猜錯時用內容猜
    if getattr(response, "encoding", None) in (None, "ISO-8859-1") and getattr(response, "apparent_encoding", None):
        response.encoding = response.apparent_encoding
    return response.text, ""


# ---------------------------------------------------------------
# 3. 只留正文
# ---------------------------------------------------------------
def main_text(html, url=""):
    """去掉選單、廣告、留言，只留文章正文。優先用 trafilatura；沒裝就用簡單的 <p> 段落。"""
    if not html:
        return ""
    try:
        import trafilatura
        text = trafilatura.extract(html, url=url or None, include_comments=False,
                                   include_tables=True, favor_recall=True)
        if text:
            return text.strip()
    except ImportError:
        pass
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", html, flags=re.DOTALL | re.IGNORECASE)
    paragraphs = [re.sub(r"<[^>]+>", "", p).strip() for p in paragraphs]
    return "\n".join(p for p in paragraphs if len(p) > 15)


# 網頁通常會在 <head> 標出發佈時間，給搜尋引擎和社群網站看。依序找這幾種寫法：
_DATE_TAGS = [
    r'<meta[^>]+(?:property|name|itemprop)=["\'](?:article:published_time|og:published_time|pubdate|publishdate|'
    r'publish-date|datePublished|date|parsely-pub-date)["\'][^>]*content=["\']([^"\']+)["\']',
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]*(?:property|name|itemprop)=["\'](?:article:published_time|'
    r'og:published_time|pubdate|publishdate|publish-date|datePublished|date|parsely-pub-date)["\']',
    r'"datePublished"\s*:\s*"([^"]+)"',
    r'<time[^>]+datetime=["\']([^"\']+)["\']',
]


def published_date(html):
    """從網頁本身標的發佈時間讀出新聞日期（2025-06-10）。找不到或看不懂就回傳 ""。
    這是程式讀的，不是 AI 猜的；有時區的話換成台灣時間再取日期。"""
    for pattern in _DATE_TAGS:
        for value in re.findall(pattern, html or "", flags=re.IGNORECASE):
            try:
                stamp = pd.Timestamp(value.strip())
            except (ValueError, TypeError):
                continue
            if pd.isna(stamp):
                continue
            if stamp.tzinfo is not None:
                stamp = stamp.tz_convert("Asia/Taipei")
            if 2000 <= stamp.year <= pd.Timestamp.today().year:
                return str(stamp.date())
    return ""


# ---------------------------------------------------------------
# 4. 抓一則、抓一批
# ---------------------------------------------------------------
def fetch_article(url, get=None, decode=None):
    """回傳 dict：網址、真正網址、結果（抓到／抓不到）、原因、正文、字數、發佈日期（網頁標的，沒有就空白）。"""
    record = {"網址": clean_url(url), "真正網址": "", "結果": "抓不到", "原因": "", "正文": "", "字數": 0, "發佈日期": ""}
    if not record["網址"]:
        record["原因"] = "沒有網址"
        return record
    real, problem = resolve_url(record["網址"], decode)
    record["真正網址"] = real
    if problem:
        record["原因"] = problem
        return record
    reason = blocked_reason(real)
    if reason:
        record["原因"] = f"不自動抓：{reason}，請手動貼原文"
        return record
    html, problem = download(real, get)
    if problem:
        record["原因"] = problem
        return record
    record["發佈日期"] = published_date(html)
    text = main_text(html, real)
    record["正文"], record["字數"] = text, len(text)
    if len(text) < settings.FETCH_MIN_CHARS:
        record["原因"] = f"正文太短（{len(text)} 字，可能是付費牆、要登入或用程式產生的網頁）"
        return record
    record["結果"] = "抓到"
    return record


def blocked_reason(url):
    """網址屬於不自動抓的網站，回傳原因；可以抓就回傳空字串。子網域也算（例如 tw.stock.yahoo.com、money.udn.com）。"""
    match = re.match(r"https?://([^/:?#]+)", str(url).strip().lower())
    host = match.group(1) if match else ""
    for site, reason in settings.NO_AUTO_FETCH_SITES.items():
        if host == site or host.endswith("." + site):
            return reason
    return ""


def site_of(url):
    match = re.match(r"https?://(?:www\.)?([^/]+)", str(url))
    return match.group(1) if match else ""


def fetch_all(items, get=None, decode=None, pause=None):
    """items：parse_raw_markdown 讀出來的清單（要有 number、url）。
    一則失敗不會讓整批停下來，只會標成「抓不到」。回傳 DataFrame（每則一列，含正文）。"""
    pause = settings.FETCH_PAUSE if pause is None else pause
    rows = []
    for item in items:
        record = fetch_article(item.get("url", ""), get, decode)
        record = {"編號": item.get("number"), "日期": item.get("news_date"), "網站": site_of(record["真正網址"] or record["網址"]),
                  **record}
        rows.append(record)
        print(f"第 {record['編號']} 則：{record['結果']}" + (f"（{record['原因']}）" if record["原因"] else f"，{record['字數']} 字"))
        if pause and not record["原因"].startswith("不自動抓"):   # 沒有連到網站就不用停
            time.sleep(pause)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# 5. 和人工貼的原文比一比
# ---------------------------------------------------------------
def _sentences(text):
    return [s.strip() for s in re.split(r"[。！？\n]", str(text)) if len(s.strip()) >= 8]


def _squash(text):
    """比對前去掉空白和全形半形差異，避免「1,800」「1，800」這種小差別算成不一樣。"""
    text = str(text).translate(str.maketrans("０１２３４５６７８９，：", "0123456789,:"))
    return re.sub(r"\s+", "", text)


def _number_in(value, text):
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    forms = {f"{number:g}", f"{number:,.0f}" if float(number).is_integer() else f"{number:,}"}
    squashed = _squash(text)
    return any(form in squashed for form in forms)


def compare_with_pasted(fetched, items, answers=None):
    """fetched：fetch_all 的結果；items：人工貼的原文（parse_raw_markdown）；answers：標準答案 csv（可不給）。
    每則看三件事：自動抓的正文含不含人工貼的句子、含不含答案的目標價、含不含答案的舊目標價。"""
    pasted = {str(item["number"]): item["text"] for item in items}
    answers = answers.reset_index(drop=True) if answers is not None else None
    rows = []
    for position, row in fetched.reset_index(drop=True).iterrows():
        text = row["正文"] if row["結果"] == "抓到" else ""
        sentences = _sentences(pasted.get(str(row["編號"]), ""))
        found = sum(_squash(s) in _squash(text) for s in sentences)
        record = {"編號": row["編號"], "網站": row["網站"], "結果": row["結果"],
                  "人工貼的句子找到幾成": found / len(sentences) if text and sentences else None}
        if answers is not None and position < len(answers):
            answer = answers.iloc[position]
            for label, field in (("含答案目標價", "target_price"), ("含答案舊目標價", "previous_target")):
                has = _number_in(answer.get(field), text)
                record[label] = "答案空白" if has is None else ("沒抓到" if not text else ("有" if has else "沒有"))
        rows.append(record)
    return pd.DataFrame(rows)


def summary(comparison):
    """整批的成功率；再分網站看哪些網站抓不到。"""
    total = len(comparison)
    ok = comparison["結果"] == "抓到"
    overall = {"總則數": total, "抓到": int(ok.sum()), "抓到的比例": ok.mean() if total else 0.0}
    if "含答案目標價" in comparison:
        has = comparison["含答案目標價"] == "有"
        overall["含答案目標價的比例"] = has.mean() if total else 0.0
    by_site = (comparison.assign(抓到=ok.astype(int))
               .groupby("網站", dropna=False)["抓到"].agg(["count", "sum"])
               .rename(columns={"count": "則數", "sum": "抓到"}).reset_index()
               .sort_values("則數", ascending=False))
    return pd.DataFrame([overall]), by_site


# ---------------------------------------------------------------
# 6. 存成 news_fetched.md
# ---------------------------------------------------------------
def write_fetched_markdown(fetched, path=None, max_chars=None):
    """存成和 news_raw.md 一樣的格式（## 編號、日期、網址、正文），之後可以直接給 extraction_eval 讀。
    抓不到的那則保留標題列，正文寫「（自動抓不到：原因，請手動貼）」，編號才不會錯位。"""
    path = path or settings.FETCHED_NEWS_FILE
    max_chars = max_chars or settings.FETCH_MAX_CHARS
    blocks = []
    for _, row in fetched.iterrows():
        body = row["正文"][:max_chars] if row["結果"] == "抓到" else f"（自動抓不到：{row['原因']}，請手動貼）"
        blocks.append(f"## {row['編號']}\n日期：{row['日期'] or ''}\n網址：{row['真正網址'] or row['網址']}\n{body}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path
