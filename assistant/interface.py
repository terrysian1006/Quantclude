"""Quantclude 的網頁介面（Gradio Blocks：自己排版，不用預設的聊天框）。

四個分頁：
1. 驗證一則新聞（主線）：貼新聞 → AI 讀新聞 → 你確認或修改 → 程式算 → 白話說明＋Quanclusion 檢查表＋走勢圖
2. 目標價新聞總覽：篩選器（股票、券商、日期、評等）→ 每則新聞後來怎麼了的表、走勢圖、同一天買別的東西的比較圖
3. 問 Quantclude：一個輸入框，AI 自己決定用哪個工具（agent.py）；讀完新聞會停下來讓你確認
4. 這個工具怎麼運作

啟動：launch(build_app(kb))。在 Colab 會給一個完整網頁的網址（share=True，72 小時有效）。
放上 Hugging Face Spaces 時，根目錄的 app.py 會呼叫這裡。
"""
import inspect
import re
from pathlib import Path

import pandas as pd

from . import settings
from . import charts
from . import extraction
from . import target_price as tp
from . import verify as verifier
from . import agent
from . import fetch_article as fetcher

TITLE = "Quantclude"

# 「問 Quantclude」的例子（新聞是虛構的，只用來看流程）
AGENT_EXAMPLES = [
    "高盛 2024 年以後給台積電的目標價，後來碰到了嗎？",
    "2025/01/16 摩根大通那則台積電的新聞，同一天買黃金會怎樣？",
    "（虛構示範，2025/06/10 新聞）摩根士丹利證券昨日出具最新報告，維持台積電（2330）「優於大盤」評等，"
    "並將目標價由 1,500 元調升至 1,800 元。",
    "「滿一年」是什麼意思？跟「一年內碰到」有什麼不同？",
    "明天台積電會漲嗎？",
]

# 示範用的新聞是虛構的，只用來看流程（介面上也標明）
SAMPLE_NEWS = [
    ["（虛構示範）摩根士丹利證券昨日出具最新報告，維持台積電（2330）「優於大盤」評等，"
     "並將目標價由 1,500 元調升至 1,800 元，看好先進製程需求。", "2025/06/10"],
    ["（虛構示範）美系外資指出，台積電 ADR 目標價上調至 300 美元；另一家日系外資則對聯發科給予中立評等，目標價 1,350 元。",
     "2025/06/11"],
]

# 黑底（很多看盤工具都是黑底）。網頁一律用黑底，不跟著電腦的淺色或深色設定變。
# 顏色（老錢風）：底 #0c0e0d、卡片 #141716、象牙白字 #ece4d3、金色強調 #c9a24b；是／否／注意 用綠、紅、橘
# （檢查表的綠＝通過、紅＝沒過；回答裡的報酬照台股習慣：紅＝正、綠＝負）
CSS = """
:root, .light, .dark {
  --qc-paper: #0c0e0d; --qc-card: #141716; --qc-ink: #ece4d3; --qc-muted: #a59c8a;
  --qc-line: #3a3528; --qc-accent: #c9a24b; --qc-good: #3fbf87; --qc-bad: #e35d68; --qc-warn: #e8913a;
  --qc-up: #e35d68; --qc-down: #3fbf87;
}
.gradio-container { background: var(--qc-paper) !important; max-width: 1180px !important; margin: 0 auto !important; }
#qc-header { padding: 28px 4px 12px; border-bottom: 1px solid var(--qc-accent); margin-bottom: 8px; }
#qc-header h1 { font-family: 'Cormorant Garamond', 'Noto Serif TC', serif; font-size: 2.5rem; letter-spacing: .08em; margin: 0; color: var(--qc-accent); }
#qc-header .sub { color: var(--qc-muted); font-size: .92rem; margin-top: 8px; }
.qc-step { font-size: .78rem; font-weight: 700; letter-spacing: .12em; color: var(--qc-accent); }
.qc-card { background: var(--qc-card); border: 1px solid var(--qc-line); border-radius: 10px; padding: 16px 18px; }
.qc-check { width: 100%; border-collapse: collapse; font-size: .92rem; }
.qc-check td { border-bottom: 1px solid var(--qc-line); padding: 8px 6px; vertical-align: top; color: var(--qc-ink); }
.qc-check td.label { font-weight: 600; width: 34%; }
.qc-badge { display: inline-block; min-width: 4.5em; text-align: center; border-radius: 999px; padding: 1px 10px; font-size: .82rem; font-weight: 700; white-space: nowrap; }
.qc-yes { color: var(--qc-good); border: 1px solid var(--qc-good); }
.qc-no { color: var(--qc-bad); border: 1px solid var(--qc-bad); }
.qc-note { color: var(--qc-warn); border: 1px solid var(--qc-warn); }
.qc-title { font-family: 'Noto Serif TC', serif; font-size: 1.15rem; font-weight: 700; color: var(--qc-ink); margin-bottom: 6px; }
.qc-num { color: var(--qc-accent); font-weight: 700; }
.qc-up { color: var(--qc-up); font-weight: 700; }
.qc-down { color: var(--qc-down); font-weight: 700; }
.qc-cite { color: var(--qc-muted); font-size: .8em; border: 1px solid var(--qc-line); border-radius: 4px; padding: 0 4px; white-space: nowrap; }
footer { display: none !important; }
#qc-legal { margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--qc-line); color: var(--qc-muted); font-size: .8rem; line-height: 1.6; }
#qc-legal-full { font-size: .85rem; }
.gradio-container a { color: var(--qc-accent); }
"""

# 開網頁時把頁面切成黑底（Gradio 的深色模式就是在 body 加上 dark）
FORCE_DARK = "() => { document.body.classList.add('dark'); document.documentElement.classList.add('dark'); }"

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;600;700&'
        'family=Noto+Serif+TC:wght@600;700&family=Cormorant+Garamond:ital,wght@0,600;0,700;1,500&display=swap" rel="stylesheet">')

LEGAL_FILE = "LEGAL.zh-TW.md"   # 完整的法律聲明（repo 最上層），網頁最下面的「法律聲明」會讀這個檔案
LEGAL_SHORT = ("本網站僅供學術研究與學習，所有內容（包括 AI 產生的說明）不構成投資建議；"
               "AI 產出可能有誤，請自行核對原始來源。新聞只呈現標題、連結與簡短摘錄，著作權屬原作者；"
               "券商、公司與媒體名稱屬各自的權利人，與本專案無關。")


def legal_text():
    """讀完整的法律聲明；找不到檔案時只顯示簡短版。"""
    path = Path(settings.PROJECT_DIR) / LEGAL_FILE
    if not path.exists():
        return LEGAL_SHORT
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines and lines[0].startswith("# "):     # 標題已經寫在折疊區塊上，不重複
        lines = lines[1:]
    lines = [line for line in lines if "(LEGAL.md)" not in line]   # 切換語言的連結只在 GitHub 上有用，網頁不放
    return "\n".join(lines).strip()


HOW_IT_WORKS = """
### 這個工具怎麼運作

| 步驟 | 誰做 | 為什麼 |
|---|---|---|
| 1. 讀新聞，抽出券商、股票、評等、目標價 | 生成式 AI | 新聞寫法千變萬化，改寫眼前的文字是語言模型的強項 |
| 2. 核對：數字有沒有出現在原文、目標價和股價比例合不合理、券商和股票對不對得上 | 程式 | 語言模型可能幻覺；「有沒有出現在原文」用程式比對就能確定 |
| 3. 核對沒過，把問題告訴 AI 請它重抽 | 生成式 AI＋程式（Reflection） | 用確定的檢查，去管不確定的生成 |
| 4. 你確認或修改抽取結果 | 你 | 真的不確定的地方，由人決定 |
| 5. 算這則新聞和這家券商過去的新聞後來怎麼了：碰到目標價了沒、隔天買到今天的報酬、同一天買 0050 | 程式 | 數字由程式算，所有新聞用同一種算法 |
| 6. 用工具算出的數字寫白話說明 | 生成式 AI | 每個數字標 [工具 n]，沒有的數字不能寫；只描述事實，不判斷準不準 |
| 7. Quanclusion 檢查表 | 程式 | 包括「說明裡的數字是不是都來自工具」「有沒有預測或誇大的用詞」 |

**固定的算法**（所有新聞都一樣，這是說明，不是假設）：

""" + "\n".join(f"- {line}" for line in tp.METHOD_NOTES) + """

**限制**：新聞日通常晚於券商把報告給客戶的日期；只收得到有上新聞的報告；報酬沒扣手續費和稅。非投資建議。

### 問 Quantclude：AI 自己決定用哪個工具

| 步驟 | 誰做 | 為什麼 |
|---|---|---|
| 1. 看工具說明書，決定下一步用哪個工具、參數是什麼（或直接回答） | 生成式 AI（Planning） | 「這句話在問什麼」是語言理解，規則寫不完 |
| 2. 檢查工具名稱和參數：股票、券商、日期在不在新聞表裡、格式對不對 | 程式 | AI 可能選錯或編造參數；沒過就告訴 AI 問題在哪，重選一次 |
| 3. 執行工具 | 程式（Tool Use） | AI 從頭到尾不執行程式，只能從清單裡選 |
| 4. 讀完新聞停下來 | 你 | 驗證的一定是你確認過的說法 |
| 5. 重複 1 到 3，最多 """ + str(settings.AGENT_MAX_STEPS) + """ 步 | 程式 | 停止條件：AI 回答、步數用完、原地打轉、檢查重選後還是沒過 |
| 6. 用工具結果寫回答，程式檢查數字和用詞 | 生成式 AI＋程式（Reflection） | 沒過就請 AI 改一次，還是沒過就直接列出工具結果 |
| 7. 開新對話請第二個 AI 審查回答：講反、推論過頭、漏掉限制、證據沒有的說法、順著問題的前提 | 第二個生成式 AI（多代理）＋程式 | 程式抓不到換個說法的講過頭；審查員只看問題、工具結果和回答，每個意見都要引用原句，對不上的程式丟掉；有意見就請原本的 AI 改一次，改寫版也要過程式檢查 |

**工具說明書**（交給 AI 的就是這一份）：

""" + agent.tool_manual()

CLAIM_HEADERS = ["券商", "股票", "評等", "目標價", "舊目標價", "幣別", "AI 不確定的地方", "程式核對"]


def model_label():
    """介面上顯示目前用的模型（離線模式也標出來）。"""
    return "離線模式（規則版抽取，結論用範本）" if settings.MODEL == "offline" else settings.MODEL


def checklist_html(items):
    """Quanclusion 檢查表 → HTML。"""
    rows = []
    for label, verdict, note in items:
        css = "qc-yes" if verdict in ("是", "已記錄") else "qc-no" if verdict == "否" else "qc-note"
        rows.append(f'<tr><td class="label">{label}</td><td><span class="qc-badge {css}">{verdict}</span></td><td>{note}</td></tr>')
    return ('<div class="qc-card"><div class="qc-title">Quanclusion 可信度檢查</div>'
            f'<table class="qc-check">{"".join(rows)}</table></div>')


def _price_lookup(news_date):
    """抽取核對時用：(股票代號) → 新聞當天的收盤價。下載失敗就不檢查這一項。"""
    def lookup(ticker):
        try:
            prices = verifier.get_prices([str(ticker)])
            table = prices.get(str(ticker))
            if table is None:
                return None
            price, _ = verifier._price_on(table, news_date)
            return price
        except Exception:
            return None
    return lookup


def clean_date(text):
    """把 2025/6/10、2025-06-10、2025年6月10日、20250610 都換成 2025-06-10（程式內部用這種）。空白回傳 ""，看不懂就丟 ValueError。"""
    text = str(text or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"20\d{6}", text):          # 只打數字：20261218
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    found = verifier._DATE_IN_TEXT.fullmatch(text)
    if not found:
        raise ValueError(f"看不懂的日期：{text}")
    year, month, day = (int(part) for part in found.groups())
    return str(pd.Timestamp(year, month, day).date())


def show_date(text):
    """網頁的日期欄位用斜線顯示：2025-06-10 → 2025/06/10。"""
    return str(text or "").replace("-", "/")


def page_date_note(url):
    """日期欄空白、但有網址時，程式從網頁本身標的發佈時間讀日期。回傳 (日期, 說明)。"""
    if not str(url or "").strip():
        return "", ""
    record = fetcher.fetch_article(url)
    if record["發佈日期"]:
        return record["發佈日期"], f"新聞日期 {show_date(record['發佈日期'])} 是程式從網頁標的發佈時間讀到的，請確認。\n\n"
    reason = record["原因"] if record["結果"] != "抓到" and record["原因"] else "網頁沒有標發佈日期"
    return "", f"沒有讀到新聞日期（{reason}），請自己填。\n\n"


def read_news(text, news_date, url=""):
    """步驟 1 → 2：AI 讀新聞，回傳 (可以修改的表, 說明, 新聞日期欄)。"""
    text = (text or "").strip()
    empty = pd.DataFrame(columns=CLAIM_HEADERS)
    if not text:
        return empty, "請先貼一則新聞。", news_date
    try:
        news_date = clean_date(news_date)
    except ValueError:
        return empty, "新聞日期的格式要像 2025/06/10。", news_date
    date_note = ""
    if not news_date:
        news_date, date_note = page_date_note(url)
    try:
        result = extraction.extract(text, price_lookup=_price_lookup(news_date))
    except Exception as error:
        return empty, date_note + f"AI 讀新聞時出錯：{error}", show_date(news_date)
    table = extraction.claims_table(result)
    if table.empty:
        return table, date_note + "沒有找到券商評等或目標價。", show_date(news_date)
    passed = sum(1 for issues in result["issues"] if not issues)
    first_failed = sum(1 for issues in result["first_issues"] if issues)
    note = (f"用 **{result['method']}** 抽到 {len(table)} 筆，程式核對通過 {passed} 筆。"
            + (f"第一次有 {first_failed} 筆沒過核對，已經請 AI 重抽 {result['attempts'] - 1} 次。" if result["attempts"] > 1 else "")
            + "\n\n請檢查表格，有錯直接改，再按「確認，開始驗證」。不想驗證的那一列，把券商欄清空。")
    return table, date_note + note, show_date(news_date)


OUTCOME_COLUMNS = ["新聞日期", "券商", "股票", "評等", "目標價", "前次目標價", "方向", "進場價", "現在價格", "到今天報酬",
                   "離目標價", "碰到日期", "花幾天", "一年內碰到"]


def outcome_display(outcomes, compare=None):
    """news_outcomes() 的表 → 網頁上顯示的表（百分比變文字、網址變連結）。"""
    if outcomes is None or outcomes.empty:
        return pd.DataFrame({"說明": ["沒有符合條件的新聞"]})
    compare = compare or [settings.BENCHMARK]
    columns = OUTCOME_COLUMNS + [c for name in compare for c in (f"同一天買{name}", f"比{name}多") if c in outcomes]
    table = outcomes[columns].copy()
    for column in columns:
        if tp._is_percent(column):
            table[column] = table[column].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")
    for column in ["目標價", "前次目標價", "進場價", "現在價格"]:
        table[column] = table[column].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}" if v >= 100 else f"{v:,.2f}")
    table["花幾天"] = table["花幾天"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    table["碰到日期"] = table["碰到日期"].map(lambda v: "還沒" if v is None or pd.isna(v) else str(v))
    table["原文"] = [f"[連結]({url})" if url else "" for url in outcomes["網址"]]
    return table


def run_verification(table, news_date, url):
    """步驟 3：確認後呼叫工具、寫說明、做檢查表、畫走勢圖。"""
    empty = pd.DataFrame()
    claims = extraction.table_to_claims(table if table is not None else [])
    if not claims:
        return "沒有可以驗證的資料，請先讓 AI 讀新聞或手動填表。", "", "", None, empty
    try:
        news_date = clean_date(news_date)
    except ValueError:
        return "新聞日期的格式要像 2025/06/10。", "", "", None, empty
    skipped = sum(verifier.is_usd(c) for c in claims if c.get("ticker") and c.get("broker"))
    note = f"（{verifier.USD_SKIP_NOTE}）\n\n" if skipped else ""
    try:
        outputs = verifier.verify(claims, news_date, url=url or "")
    except Exception as error:
        return f"驗證時出錯：{error}", "", "", None, empty
    if not outputs:
        return note + "每一筆都要有券商、股票代號和台幣目標價才能驗證。", "", "", None, empty
    first = outputs[0]
    answers = note + "\n\n---\n\n".join(f"#### {o['result']['broker']} × {o['result']['ticker']}\n\n{o['answer']}" for o in outputs)
    evidence = "\n\n".join("\n".join(f"- {line}" for line in o["evidence"].splitlines()) for o in outputs)
    result = first["result"]
    parts = [frame for frame in (result.get("past_outcomes"), result.get("outcome")) if frame is not None and len(frame)]
    if not parts:
        return answers, checklist_html(first["checklist"]), evidence, None, pd.DataFrame({"說明": ["下載不到股價，畫不出圖"]})
    combined = pd.concat(parts, ignore_index=True)
    figure = None
    try:
        prices = verifier.get_prices([result["ticker"]])
        figure = charts.price_with_targets(combined, prices, result["ticker"],
                                           title=f"{tp.stock_label(result['ticker'])}：{result['broker']} 的目標價（含這一則）")
    except Exception as error:
        print("畫圖時出錯：", error)
    return highlight_numbers(answers), checklist_html(first["checklist"]), highlight_numbers(evidence), figure, outcome_display(combined)


# ---------------------------------------------------------------
# 目標價新聞總覽（篩選器、表、兩張圖）
# ---------------------------------------------------------------
def _news_label(row):
    return f"{row['新聞日期']}｜{row['券商']}｜{tp.stock_label(row['股票'])}｜目標價 {row['目標價']:,.0f}"


def overview_choices():
    """篩選器的選項：新聞表裡有的股票和券商。"""
    history = verifier.load_history()
    tickers = sorted(history["ticker"].unique()) if len(history) else []
    brokers = list(dict.fromkeys(history["broker"])) if len(history) else []
    return [tp.stock_label(t) for t in tickers], brokers


def _ticker_from_label(label):
    return str(label).split()[0] if label else ""


def _custom_tickers(text):
    return [t.strip().upper() for t in str(text or "").replace("，", ",").split(",") if t.strip()]


def run_overview(stock, brokers, start, end, ratings, compare, custom):
    """篩選 → (說明, 表, 走勢圖, 比較圖的新聞選單)。"""
    import gradio as gr
    history = verifier.load_history()
    ticker = _ticker_from_label(stock)
    if history.empty or not ticker:
        return "新聞表是空的，先在 data/news_table.csv 放確認過的新聞。", pd.DataFrame(), None, gr.update(choices=[], value=None)
    try:
        start, end = clean_date(start), clean_date(end)
        news = tp.filter_news(history, tickers=[ticker], brokers=brokers or None, start=start or None,
                              end=end or None, ratings=ratings or None)
    except ValueError:
        return "日期的格式要像 2024/01/01。", pd.DataFrame(), None, gr.update(choices=[], value=None)
    compare = list(compare or []) + _custom_tickers(custom)
    prices = verifier.get_prices([ticker] + [c for c in compare if c not in settings.COMPARE_ASSETS])
    outcomes = tp.news_outcomes(news, prices, compare=[c for c in compare if c in prices] or [settings.BENCHMARK])
    if outcomes.empty:
        return "沒有符合條件的新聞。", outcome_display(outcomes), None, gr.update(choices=[], value=None)
    matured = outcomes[outcomes["滿一年"] == "是"]
    note = (f"符合條件的有目標價新聞 **{len(outcomes)} 則**；滿一年的 {len(matured)} 則，其中 "
            f"{int((matured['一年內碰到'] == '是').sum())} 則在一年內碰到目標價；到 {outcomes['現在日期'].max()} 為止碰到的 "
            f"{int((outcomes['碰到目標價'] == '是').sum())} 則（包括還沒滿一年的）。報酬用還原價，沒扣成本。")
    if len(matured) < settings.MIN_SAMPLE:
        note += f" 滿一年的少於 {settings.MIN_SAMPLE} 則，只能當參考。"
    figure = charts.price_with_targets(outcomes, prices, ticker)
    labels = [_news_label(row) for _, row in outcomes.iterrows()]
    # 比較圖預設選最近一則「已滿一年」的新聞（太新的新聞線太短）；都沒滿一年就選最新的
    old = [label for label, (_, row) in zip(labels, outcomes.iterrows()) if row["滿一年"] == "是"]
    table = outcome_display(outcomes, compare=[c for c in compare if c in prices])
    return note, table, figure, gr.update(choices=labels, value=(old or labels)[-1])


def run_compare(stock, news_label, compare, custom):
    """選一則新聞 → 從進場那天開始，每樣東西 1 元變成多少。"""
    ticker = _ticker_from_label(stock)
    if not news_label or not ticker:
        return None
    history = verifier.load_history()
    others = list(compare or []) + _custom_tickers(custom)
    prices = verifier.get_prices([ticker] + [c for c in others if c not in settings.COMPARE_ASSETS])
    outcomes = tp.news_outcomes(tp.filter_news(history, tickers=[ticker]), prices)
    chosen = [row for _, row in outcomes.iterrows() if _news_label(row) == news_label]
    if not chosen or not chosen[0]["進場日"]:
        return None
    row = chosen[0]
    growth = tp.growth_from(prices, row["進場日"], [ticker] + others)
    title = f"{row['新聞日期']} {row['券商']} 目標價 {row['目標價']:,.0f}：隔天（{row['進場日']}）開盤買，1 元變成多少"
    return charts.compare_growth(growth, ticker, tp.target_level(row), title=title, note=charts.GROWTH_NOTE)


# ---------------------------------------------------------------
# 問 Quantclude（A：AI 自己決定用哪個工具）
# ---------------------------------------------------------------
# 回答裡的數字上色：報酬照台股習慣紅＝正、綠＝負；金額、則數、天數用金色；[工具 n] 變成小標籤
_HIGHLIGHT = re.compile(r"(\[(?:工具 \d+|你確認)\])|([+\-−]?\d[\d,]*(?:\.\d+)?)(\s?(?:%|個百分點|元|則|天|倍|筆))")


def highlight_numbers(text):
    """把回答裡的數字包上顏色（只改顯示，不改內容；日期、股票代號不上色）。"""
    def paint(match):
        if match.group(1):
            return f'<span class="qc-cite">{match.group(1)}</span>'
        number, unit = match.group(2), match.group(3)
        kind = "qc-num"
        if unit.strip() in ("%", "個百分點") and number[0] in "+-−":
            kind = "qc-up" if number[0] == "+" else "qc-down"
        return f'<span class="{kind}">{number}{unit}</span>'
    return _HIGHLIGHT.sub(paint, text or "")


def _agent_outputs(state):
    """agent 的狀態 → 網頁上的 (計畫, 確認區要不要顯示, 確認表, 新聞日期, 回答, 檢查表, 工具結果, 圖, 表, 狀態)。"""
    import gradio as gr
    paused = state["status"] == "paused"
    if paused:
        reply = (f"**{state['stop_reason']}**。請檢查下面 AI 讀到的內容，有錯直接改，"
                 "補上新聞日期，再按「確認，繼續」。不想驗證的那一列，把券商欄清空。")
    else:
        reply = highlight_numbers(state["answer"]) + "\n\n---\n\n" + agent.tools_used_text(state)
    table = outcome_display(state["outcomes"]) if state.get("outcomes") is not None else pd.DataFrame()
    claims = state["claims_table"] if state.get("claims_table") is not None else pd.DataFrame(columns=CLAIM_HEADERS)
    return (agent.plan_text(state), gr.update(visible=paused), claims, show_date(state.get("news_date")),
            reply, "" if paused else checklist_html(agent.checklist(state)),
            highlight_numbers("\n".join(f"- {line}" for line in state["evidence"])) or "（沒有用工具）",
            gr.update(value=state.get("figure"), visible=state.get("figure") is not None),
            gr.update(value=table, visible=not table.empty), state)


def ask_agent(question, kb):
    """按「送出」：AI 開始選工具，一直做到回答或停下來等你確認。"""
    question = (question or "").strip()
    if not question:
        state = agent.new_state("", kb=kb)
        state.update(status="done", answer="請輸入一個問題、貼一則新聞或一個網址。")
        return _agent_outputs(state)
    state = agent.new_state(question, kb=kb, price_lookup=_price_lookup)
    try:
        state = agent.run(state)
    except Exception as error:
        state.update(status="done", answer=f"出錯了：{error}")
    return _agent_outputs(state)


def confirm_agent(state, table, news_date):
    """按「確認，繼續」：用你確認過的內容繼續（通常下一步是驗證這則說法）。"""
    if not state or state.get("status") != "paused":
        empty = agent.new_state("")
        empty.update(status="done", answer="目前沒有在等確認的新聞，請先送出一個問題。")
        return _agent_outputs(empty)
    try:
        state = agent.resume(state, table, clean_date(news_date))
    except Exception as error:
        state.update(status="done", answer=f"出錯了：{error}")
    return _agent_outputs(state)


def build_app(kb):
    """建立整個網頁。kb 是 knowledge.build() 建好的知識庫。"""
    import gradio as gr

    blocks_options = {"title": TITLE}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:   # Gradio 5：主題和 CSS 放在這裡
        blocks_options.update(theme=theme(), css=CSS, head=HEAD, js=FORCE_DARK)

    with gr.Blocks(**blocks_options) as app:
        gr.HTML(f'<div id="qc-header"><h1>{TITLE}</h1>'
                f'<div class="sub">會懷疑的台股研究助理：AI 讀說法，程式驗說法。目前使用：{model_label()}。非投資建議。</div></div>')

        with gr.Tab("驗證一則新聞"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    gr.HTML('<div class="qc-step">步驟 1　貼上新聞</div>')
                    news_text = gr.Textbox(label="新聞內容（貼有目標價的那幾句就好）", lines=9,
                                           placeholder="例如：摩根士丹利證券昨日出具報告，維持台積電「優於大盤」評等，目標價調升至……")
                    with gr.Row():
                        news_date = gr.Textbox(label="新聞日期", placeholder="2025/06/10（有網址可以留空）", scale=1)
                        news_url = gr.Textbox(label="網址（選填）", scale=2)
                    read_button = gr.Button("AI 讀新聞", variant="primary")
                    gr.Examples(SAMPLE_NEWS, inputs=[news_text, news_date], label="虛構的示範新聞（只用來看流程）")
                with gr.Column(scale=7):
                    gr.HTML('<div class="qc-step">步驟 2　確認 AI 讀到的內容</div>')
                    claims = gr.Dataframe(headers=CLAIM_HEADERS, interactive=True, wrap=True, label="可以直接修改",
                                          **_widths(gr.Dataframe, ["13%", "8%", "10%", "9%", "9%", "7%", "18%", "26%"]))
                    read_note = gr.Markdown()
                    verify_button = gr.Button("確認，開始驗證", variant="primary")

            gr.HTML('<div class="qc-step" style="margin-top:18px">步驟 3　結論</div>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=6):
                    conclusion = gr.Markdown(elem_classes=["qc-card"])
                with gr.Column(scale=5):
                    checklist = gr.HTML()
            with gr.Accordion("工具算出的數字（AI 只能用這些）", open=False):
                evidence = gr.Markdown()
            gr.HTML('<div class="qc-step" style="margin-top:18px">這家券商的目標價和後來的股價</div>')
            curves = gr.Plot(show_label=False)
            follow_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown", label="這家券商每則新聞後來怎麼了（隔天開盤買，算到今天，沒扣成本）")

            read_button.click(read_news, inputs=[news_text, news_date, news_url], outputs=[claims, read_note, news_date])
            verify_button.click(run_verification, inputs=[claims, news_date, news_url],
                                outputs=[conclusion, checklist, evidence, curves, follow_table])

        with gr.Tab("目標價新聞總覽"):
            stock_choices, broker_choices = overview_choices()
            gr.Markdown("只呈現事實：新聞哪一天出來、券商說多少、後來股價怎麼走、同一天買別的東西會怎樣。\n\n"
                        + "\n".join(f"- {line}" for line in tp.METHOD_NOTES))
            with gr.Row(equal_height=False):
                stock = gr.Dropdown(stock_choices, value=stock_choices[0] if stock_choices else None, label="股票", scale=2)
                start = gr.Textbox(label="新聞日期從", placeholder="2020/01/01", scale=1)
                end = gr.Textbox(label="到", placeholder="（今天）", scale=1)
            brokers = gr.CheckboxGroup(broker_choices, label="券商（沒勾＝全部）")
            ratings = gr.CheckboxGroup(tp.RATING_CHOICES, label="評等（沒勾＝全部）")
            with gr.Row(equal_height=False):
                compare = gr.CheckboxGroup(settings.COMPARE_CHOICES, value=[settings.BENCHMARK], label="同一天買的比較對象", scale=3)
                custom = gr.Textbox(label="其他股票代號（用逗號分開，例如 2317）", scale=2)
            filter_button = gr.Button("篩選", variant="primary")
            overview_note = gr.Markdown()
            overview_chart = gr.Plot(show_label=False)
            overview_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown", label="每則新聞後來怎麼了")
            gr.HTML('<div class="qc-step" style="margin-top:18px">同一天買別的東西</div>')
            news_pick = gr.Dropdown([], label="選一則新聞（篩選後才有選項）")
            compare_button = gr.Button("畫比較圖")
            compare_chart = gr.Plot(show_label=False)

            filter_button.click(run_overview, inputs=[stock, brokers, start, end, ratings, compare, custom],
                                outputs=[overview_note, overview_table, overview_chart, news_pick])
            compare_button.click(run_compare, inputs=[stock, news_pick, compare, custom], outputs=[compare_chart])
            news_pick.change(run_compare, inputs=[stock, news_pick, compare, custom], outputs=[compare_chart])

        with gr.Tab("問 Quantclude"):
            gr.Markdown("問問題、貼一則新聞、或貼一個新聞網址都可以。AI 會自己決定要用哪個工具，"
                        f"程式檢查過才執行，最多 {settings.AGENT_MAX_STEPS} 步；讀完新聞會停下來讓你確認。")
            question = gr.Textbox(label="你的問題、新聞或網址", lines=4)
            ask_button = gr.Button("送出", variant="primary")
            gr.Examples([[q] for q in AGENT_EXAMPLES], inputs=[question], label="例子")
            gr.HTML('<div class="qc-step" style="margin-top:18px">AI 的計畫</div>')
            plan = gr.Markdown(elem_classes=["qc-card"])
            with gr.Group(visible=False) as confirm_box:
                gr.HTML('<div class="qc-step" style="margin-top:12px">確認 AI 讀到的內容</div>')
                agent_claims = gr.Dataframe(headers=CLAIM_HEADERS, interactive=True, wrap=True, label="可以直接修改",
                                            **_widths(gr.Dataframe, ["13%", "8%", "10%", "9%", "9%", "7%", "18%", "26%"]))
                agent_date = gr.Textbox(label="新聞日期", placeholder="2025/06/10")
                confirm_button = gr.Button("確認，繼續", variant="primary")
            gr.HTML('<div class="qc-step" style="margin-top:18px">回答</div>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=6):
                    agent_answer = gr.Markdown(elem_classes=["qc-card"])
                with gr.Column(scale=5):
                    agent_checklist = gr.HTML()
            with gr.Accordion("工具算出的數字（AI 只能用這些）", open=False):
                agent_evidence = gr.Markdown()
            agent_chart = gr.Plot(show_label=False, visible=False)
            agent_table = gr.Dataframe(interactive=False, wrap=True, datatype="markdown", label="相關的新聞後來怎麼了",
                                       visible=False)
            agent_state = gr.State(None)
            outputs = [plan, confirm_box, agent_claims, agent_date, agent_answer, agent_checklist, agent_evidence,
                       agent_chart, agent_table, agent_state]
            ask_button.click(lambda q: ask_agent(q, kb), inputs=[question], outputs=outputs)
            question.submit(lambda q: ask_agent(q, kb), inputs=[question], outputs=outputs)
            confirm_button.click(confirm_agent, inputs=[agent_state, agent_claims, agent_date], outputs=outputs)

        with gr.Tab("怎麼運作"):
            gr.Markdown(HOW_IT_WORKS)

        # 網頁最下面：簡短聲明＋可以展開的完整法律聲明
        gr.HTML(f'<div id="qc-legal">© 2026 Terry Lai。{LEGAL_SHORT}</div>')
        with gr.Accordion("法律聲明", open=False):
            gr.Markdown(legal_text(), elem_id="qc-legal-full")
    return app


def _widths(component, widths):
    """有支援 column_widths 的 Gradio 版本才設定欄寬。"""
    return {"column_widths": widths} if "column_widths" in inspect.signature(component.__init__).parameters else {}


def theme():
    """黑底主題。淺色和深色兩組值都設成黑底，不管 Gradio 用哪一組，看起來都一樣。"""
    import gradio as gr
    base = gr.themes.Base(
        primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.GoogleFont("Noto Sans TC"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_md,
    )
    colors = {
        "body_background_fill": "#0c0e0d", "background_fill_primary": "#141716",
        "background_fill_secondary": "#0c0e0d", "block_background_fill": "#141716",
        "block_label_background_fill": "#1b1f1d", "block_title_text_color": "#ece4d3",
        "block_label_text_color": "#a59c8a", "block_info_text_color": "#a59c8a",
        "border_color_primary": "#3a3528", "border_color_accent": "#c9a24b",
        "body_text_color": "#ece4d3", "body_text_color_subdued": "#a59c8a",
        "input_background_fill": "#101211", "input_border_color": "#3a3528",
        "input_placeholder_color": "#77705f",
        "table_even_background_fill": "#141716", "table_odd_background_fill": "#181b1a",
        "table_border_color": "#3a3528", "table_row_focus": "#2a2619",
        "button_primary_background_fill": "#c9a24b", "button_primary_background_fill_hover": "#dbb868",
        "button_primary_text_color": "#0c0e0d",
        "button_secondary_background_fill": "#1b1f1d", "button_secondary_background_fill_hover": "#252a27",
        "button_secondary_text_color": "#ece4d3", "button_secondary_border_color": "#3a3528",
        "color_accent_soft": "#3a3020", "link_text_color": "#c9a24b",
        "checkbox_background_color": "#101211", "checkbox_border_color": "#5a4a26",
    }
    values = {"block_border_width": "1px"}
    for name, color in colors.items():
        for key in (name, name + "_dark"):
            if hasattr(base, key):          # 不同 Gradio 版本的名稱不完全一樣，沒有的就跳過
                values[key] = color
    return base.set(**values)


def launch(app, **options):
    """啟動網頁。Gradio 6 的主題和 CSS 放在 launch()；Colab 上預設開 share=True（完整網頁的網址）。"""
    import sys
    import gradio as gr
    if "theme" in inspect.signature(gr.Blocks.launch).parameters:
        options.setdefault("theme", theme())
        options.setdefault("css", CSS)
        options.setdefault("head", HEAD)
        options.setdefault("js", FORCE_DARK)
    options.setdefault("share", "google.colab" in sys.modules)
    return app.launch(**options)
