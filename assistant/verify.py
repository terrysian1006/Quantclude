"""驗證一則新的目標價新聞：從「使用者確認過的抽取結果」到「白話結論＋Quanclusion 檢查表」。

流程（期末展示的主線）：
1. AI 讀新聞（extraction.py）→ 使用者在介面上確認或修改。
2. 呼叫工具（target_price.py）：這則新聞後來怎麼了（碰到目標價了沒、隔天買到今天的報酬、同一天買 0050），
   這家券商過去的新聞後來怎麼了；這一則還沒滿一年就記下來，之後再看。只描述事實，沒有策略和檢定。
3. AI 只用工具算出的數字寫白話說明，每個數字標 [工具 n]。
4. Quanclusion 檢查表：由程式檢查，不是 AI 自己說了算。包括「結論裡的數字是不是都來自工具」。

目錄
1. 準備資料：新聞歷史、股價（有快取）
2. 呼叫工具
3. 工具結果 → 給 AI 看的文字
4. 白話結論（AI 或離線範本）
5. Quanclusion 檢查表
6. 一次跑完
"""
import re

import numpy as np
import pandas as pd

from . import settings
from . import target_price as tp

# ---------------------------------------------------------------
# 1. 準備資料
# ---------------------------------------------------------------
_price_cache = {}


def get_prices(tickers, downloader=None):
    """下載股價，下載過的留在記憶體裡，同一次執行不重複下載。downloader 測試時可以換成假的。"""
    downloader = downloader or tp.download_prices
    missing = [str(t) for t in dict.fromkeys(list(tickers) + [settings.BENCHMARK]) if str(t) not in _price_cache]
    if missing:
        # 黃金、白銀、原油第一次下載過就不用再下載
        assets = {name: symbol for name, symbol in settings.COMPARE_ASSETS.items() if name not in _price_cache}
        fresh = downloader([t for t in missing if t != settings.BENCHMARK] or [settings.BENCHMARK], compare_assets=assets)
        _price_cache.update(fresh)
    return _price_cache


_history_cache = {}


def load_history(source=None, refresh=False):
    """讀確認過的新聞表（settings.NEWS_TABLE_FILE）；沒有檔案或是空的，就回傳空表（新聞還沒收時也能用）。"""
    key = str(source or settings.NEWS_TABLE_FILE)
    if refresh or key not in _history_cache:     # 同一次執行只讀一次，網頁每按一次篩選就不用重讀
        try:
            _history_cache[key] = tp.load_news(source)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            _history_cache[key] = pd.DataFrame(columns=tp.REQUIRED_COLUMNS + tp.OPTIONAL_COLUMNS)
    return _history_cache[key]


# ---------------------------------------------------------------
# 2. 呼叫工具
# ---------------------------------------------------------------
def _price_on(table, day):
    pos = int(table.index.searchsorted(pd.Timestamp(day), side="right")) - 1
    return (float(table["close"].iloc[pos]), table.index[pos].date()) if pos >= 0 else (np.nan, None)


def register_pending(row, path=None):
    """還沒到期的說法登記起來（同一則不重複登記）。"""
    path = path or settings.PENDING_CLAIMS_FILE
    try:
        pending = pd.read_csv(path, dtype=str)
    except FileNotFoundError:
        pending = pd.DataFrame(columns=list(row))
    key = (row["news_date"], row["broker"], row["ticker"], str(row["target_price"]))
    exists = any((r["news_date"], r["broker"], r["ticker"], str(r["target_price"])) == key for _, r in pending.iterrows())
    if not exists:
        pending = pd.concat([pending, pd.DataFrame([{k: str(v) for k, v in row.items()}])], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending.to_csv(path, index=False, encoding="utf-8-sig")
    return not exists


def _one_row(claim_row):
    return pd.DataFrame([claim_row])


def run_tools(claim, news_date, history, prices, url=""):
    """一筆確認過的說法 → 工具算出的事實（dict）。只描述發生了什麼，沒有策略和檢定。"""
    broker = tp.normalize_broker(claim["broker"])
    ticker = str(claim["ticker"])
    rating = tp.normalize_rating(claim.get("rating_text"))
    news_day = pd.Timestamp(news_date)
    result = {"broker": broker, "ticker": ticker, "rating": rating if isinstance(rating, str) else tp.NO_RATING,
              "target": claim.get("target_price"), "previous": claim.get("previous_target"),
              "news_date": news_day.date()}

    table = prices.get(ticker)
    claim_row = {"news_date": news_day, "broker": broker, "ticker": ticker, "rating": rating,
                 "target_price": result["target"], "previous_target": result["previous"],
                 "headline": claim.get("headline", ""), "url": url}
    result["claim_row"] = claim_row
    if table is not None and result["target"]:
        price, price_day = _price_on(table, news_day)
        result.update(price_then=price, price_day=price_day, upside=result["target"] / price - 1)
        due = news_day + pd.Timedelta(days=settings.HIT_WINDOW_DAYS)
        result["due_date"] = due.date()
        this = tp.news_outcomes(_one_row(claim_row), prices)
        if len(this):
            first = this.iloc[0]
            result["outcome"] = this
            result.update(entry_day=first["進場日"], entry_price=first["進場價"], now_day=first["現在日期"],
                          now_price=first["現在價格"], return_to_date=first["到今天報酬"], gap=first["離目標價"],
                          hit_day=first["碰到日期"], hit_days=first["花幾天"], within_year=first["一年內碰到"],
                          bench_return=first.get(f"同一天買{settings.BENCHMARK}", np.nan), matured_claim=first["滿一年"])
            if first["滿一年"] == "否":
                result["registered"] = register_pending({"news_date": str(news_day.date()), "broker": broker, "ticker": ticker,
                                                         "rating": result["rating"], "target_price": result["target"],
                                                         "due_date": str(due.date()), "url": url})

    # 這家券商過去的新聞（使用者收集、確認過的新聞表）
    past = history[(history["broker"] == broker) & (history["news_date"] < news_day)] if len(history) else history
    result["past_count"] = len(past)
    result["past_same_stock"] = int((past["ticker"] == ticker).sum()) if len(past) else 0
    if len(past):
        outcomes = tp.news_outcomes(past, prices)
        result["past_outcomes"] = outcomes
        if len(outcomes):
            summary = tp.outcome_summary(outcomes, by="券商").iloc[0]
            result.update(matured=int(summary["滿一年"]), reached=int(summary["一年內碰到"]),
                          not_matured=int(summary["未滿一年"]), young_reached=int(summary["未滿一年已碰到"]),
                          reached_to_date=int(summary["到今天碰到"]),
                          past_with_target=int(summary["則數"]), past_avg_return=summary["平均到今天報酬"],
                          past_avg_bench=summary.get(f"平均同一天買{settings.BENCHMARK}", np.nan),
                          past_beat_bench=int(summary.get(f"幾則贏{settings.BENCHMARK}", 0)))
    return result


# ---------------------------------------------------------------
# 3. 工具結果 → 給 AI 看的文字
# ---------------------------------------------------------------
def _pct(value):
    return "沒有資料" if value is None or pd.isna(value) else f"{value:+.1%}"


def _gap_text(gap, price_word):
    """目標價 ÷ 股價 - 1 → 不會被讀反的句子。只寫「+64.7%」，AI 曾把它寫成「股價比目標價低 64.7%」（12/18）。"""
    if gap is None or pd.isna(gap):
        return f"目標價和{price_word}的差距沒有資料"
    if gap >= 0:
        below = gap / (1 + gap)         # 同一個差距換個方向說：股價比目標價低幾 %
        return (f"目標價比{price_word}高 {gap:.1%}（股價要再漲 {gap:.1%} 才會碰到目標價）；"
                f"換個方向說，{price_word}比目標價低 {below:.1%}")
    return f"{price_word}已經比目標價高（目標價比{price_word}低 {-gap:.1%}）"


def evidence_lines(result):
    """工具結果整理成一條一條，每條有編號 [工具 n]。AI 只能用這些數字。"""
    lines = [f"這則說法：{result['news_date']}，{result['broker']} 對 {result['ticker']}，評等 {result['rating']}，"
             f"目標價 {result['target']:g}" + (f"（前次 {result['previous']:g}）" if result.get("previous") else "")]
    if "price_then" in result:
        same_day = str(result["price_day"]) == str(result["news_date"])
        when = f"新聞當天（{result['price_day']}）" if same_day else f"新聞日當天或之前最近一個交易日（{result['price_day']}，新聞日是 {result['news_date']}）"
        lines.append(f"{when}收盤價 {result['price_then']:.2f}，{_gap_text(result['upside'], '當時股價')}")
    if result.get("entry_day"):
        lines.append(f"新聞隔天（{result['entry_day']}）開盤價 {result['entry_price']:.2f}；股價算到 {result['now_day']}，收盤價 {result['now_price']:.2f}")
        lines.append(f"新聞隔天開盤買，到 {result['now_day']} 的報酬 {_pct(result['return_to_date'])}（還原價，沒扣成本）；"
                     + (f"同一天買 {settings.BENCHMARK} 是 {_pct(result['bench_return'])}" if pd.notna(result.get("bench_return", np.nan))
                        else f"{settings.BENCHMARK} 還沒有 {result['now_day']} 的股價，這次沒辦法和 {settings.BENCHMARK} 比"))
        lines.append(f"到 {result['now_day']}：{_gap_text(result['gap'], '現在股價')}")
        if result.get("hit_day"):
            lines.append(f"這則的目標價在 {result['hit_day']} 收盤碰到，新聞後 {result['hit_days']:.0f} 天")
        else:
            lines.append(f"這則的目標價到 {result['now_day']} 還沒碰到")
        lines.append(f"一年內碰到：{result['within_year']}（一年期限到 {result['due_date']}）")
    elif "price_then" in result:
        lines.append("新聞之後還沒有交易日，沒有進場價")
    lines.append(f"使用者收集的新聞表裡，{result['broker']} 在這則之前總共有 {result['past_count']} 則（從表裡最早一則算起，不是只算過去一年），"
                 f"其中 {result['ticker']} 有 {result['past_same_stock']} 則")
    if "matured" in result:
        lines.append(f"{result['broker']} 過去有目標價的 {result['past_with_target']} 則（不含這一則）中，新聞已經過了一年（滿一年）的 {result['matured']} 則，"
                     f"其中 {result['reached']} 則在一年內碰到目標價；還沒滿一年的 {result['not_matured']} 則，其中已經碰到的 {result['young_reached']} 則")
        if pd.notna(result.get("past_avg_bench", np.nan)):
            lines.append(f"{result['broker']} 過去有目標價的 {result['past_with_target']} 則（不含這一則）新聞，每則都在新聞隔天開盤買、一直放到 {result.get('now_day', '今天')}，平均報酬 {_pct(result['past_avg_return'])}（不是隔天一天的報酬），"
                         f"同一天買 {settings.BENCHMARK} 平均 {_pct(result['past_avg_bench'])}，"
                         f"{result['past_with_target']} 則裡有 {result['past_beat_bench']} 則比 {settings.BENCHMARK} 多")
        else:
            lines.append(f"{result['broker']} 過去有目標價的 {result['past_with_target']} 則（不含這一則）新聞，每則都在新聞隔天開盤買、一直放到 {result.get('now_day', '今天')}，平均報酬 {_pct(result['past_avg_return'])}（不是隔天一天的報酬）；"
                         f"{settings.BENCHMARK} 還沒有最新一天的股價，這次沒辦法和 {settings.BENCHMARK} 比")
    return [f"[工具 {n}] {line}" for n, line in enumerate(lines, 1)]


# ---------------------------------------------------------------
# 4. 白話結論
# ---------------------------------------------------------------
CONCLUSION_PROMPT = """你是 Quantclude，一個會懷疑的台股研究助理。使用者貼了一則目標價新聞，程式已經算好【工具結果】。

請用繁體中文寫 150 到 250 字的白話說明，只描述事實：
1. 先說這則新聞後來怎麼了：碰到目標價了沒、新聞隔天買到今天的報酬、和同一天買 0050 比多或少。
2. 再說這家券商過去的新聞：滿一年的有幾則在一年內碰到、平均報酬和 0050 比。
3. 只能用【工具結果】裡的數字，句子後面標 [工具 n]。【工具結果】沒有的數字一律不寫，也不要自己計算。
4. 滿一年的少於 5 則時，要明白說「樣本太少，只能當參考」。
5. 不要判斷券商準不準，不要預測之後會不會漲，不要叫使用者買或賣。提醒報酬沒扣手續費和稅。
6. 最後一行寫「非投資建議。」"""


def offline_conclusion(result):
    """沒有金鑰時的範本結論（也是 AI 結論的對照組）。"""
    lines = evidence_lines(result)
    if result.get("matured", 0) < settings.MIN_SAMPLE:
        head = f"樣本太少，只能當參考：{result['broker']} 過去滿一年的目標價只有 {result.get('matured', 0)} 則。"
    else:
        head = f"{result['broker']} 過去滿一年的目標價 {result['matured']} 則，有 {result['reached']} 則在一年內碰到。"
    return (head + "\n\n" + "\n".join(f"- {line}" for line in lines)
            + "\n\n報酬沒扣手續費和稅。（離線範本，沒有呼叫 AI）\n\n非投資建議。")


def ai_conclusion(result, ask=None, feedback=None):
    """請 AI 寫結論。feedback 是程式檢查出來的問題（重寫時用）。"""
    if ask is None:
        from .chat import ask_model as ask
    evidence = "\n".join(evidence_lines(result))
    request = f"【工具結果】\n{evidence}\n\n請寫說明。"
    if feedback:
        request += f"\n\n上一版的問題（程式檢查出來的）：{feedback}。請改正，只用【工具結果】裡的數字。"
    messages = [{"role": "system", "content": CONCLUSION_PROMPT}, {"role": "user", "content": request}]
    return ask(messages, temperature=settings.TEMPERATURE,
               max_tokens=getattr(settings, "CONCLUSION_MAX_TOKENS", settings.MAX_TOKENS))


def cut_off(answer):
    """結論沒寫完：提示詞要求最後一行寫「非投資建議。」，沒有就代表寫到一半被切掉（或格式不對）。"""
    return "非投資建議" not in (answer or "").strip()[-20:]


# ---------------------------------------------------------------
# 5. Quanclusion 檢查表
# ---------------------------------------------------------------
_NUMBER_IN_TEXT = re.compile(r"-?\d[\d,]*\.?\d*%?")


# 連字號除了一般的 -，也認得 AI 常用的不換行連字號（‑）、短破折號（–）、長破折號（—）和減號（−）
_DATE_IN_TEXT = re.compile(r"(20\d\d)\s*[-‐‑‒–—−/.年]\s*(\d{1,2})\s*[-‐‑‒–—−/.月]\s*(\d{1,2})\s*日?")


_SHORT_DATE = re.compile(r"(?<![\d.])(1[0-2]|0?[1-9])\s*[-‐‑‒–—−/月]\s*(3[01]|[12]\d|0?[1-9])\s*日?(?![\d.%])")


def _dates(text):
    """把 2025/6/10、2025年6月10日、2025-06-10 都換成 2025-06-10。"""
    return {f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in _DATE_IN_TEXT.findall(text or "")}


def _canon(number):
    """數字統一寫法再比：去掉千分位逗號和小數點後多餘的 0，所以 2090.00、2,090、2090 算同一個數。"""
    number = number.replace(",", "")
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    return number


def numbers_not_from_tools(answer, evidence):
    """結論裡出現、但工具結果裡沒有的數字（工具編號、年份這類不算）。
    日期先統一格式再比，2025/06/10 和 2025-06-10 算同一天；工具結果裡沒有的日期整個列出來。"""
    known_dates = _dates(evidence)
    extra_dates = []
    def drop_date(match):
        y, m, d = match.groups()
        day = f"{y}-{int(m):02d}-{int(d):02d}"
        if day not in known_dates:
            extra_dates.append(day)
        return " "
    answer = _DATE_IN_TEXT.sub(drop_date, answer or "")
    # 沒寫年份的日期（12-18、12/18、12月18日）：月和日和工具結果裡某一天一樣才算日期，不然當成一般數字照樣檢查
    # （12/18 真的發生過：AI 寫「12-18」，程式把它拆成 12 和 -18，說 -18 不在工具結果裡）
    known_month_days = {day[5:] for day in known_dates}
    def drop_short_date(match):
        m, d = match.groups()
        return " " if f"{int(m):02d}-{int(d):02d}" in known_month_days else match.group(0)
    answer = _SHORT_DATE.sub(drop_short_date, answer)
    evidence = _DATE_IN_TEXT.sub(" ", evidence or "")
    allowed = {settings.BENCHMARK}
    percents = set()                     # 有 % 的數字要和工具結果裡「有 % 的數字」對得上，不能拿「6 則」的 6 冒充 6%
    for token in _NUMBER_IN_TEXT.findall(evidence):
        clean = token.replace(",", "")
        allowed |= {clean, clean.rstrip("%"), token, _canon(clean.rstrip("%"))}
        if clean.endswith("%"):
            percents.add(_canon(clean.rstrip("%").lstrip("-")))
    extra = []
    body = re.sub(r"\[(工具 \d+|你確認)\]", "", answer)
    for token in _NUMBER_IN_TEXT.findall(body):
        clean = token.replace(",", "").rstrip("%").rstrip(".")
        if not clean:
            continue
        if token.endswith("%"):
            if _canon(clean.lstrip("-")) not in percents:
                extra.append(token)
            continue
        if clean in {"0", "1", "5", "12", "365"}:
            continue
        if clean not in allowed and token.replace(",", "") not in allowed and _canon(clean) not in allowed:
            extra.append(token)
    return extra_dates + extra


_PRICE_BELOW = re.compile(r"股價[^。，；\n]{0,8}比目標價(?:還|仍)?低[約大概]*\s*([\d.]+)\s*%")
_TARGET_ABOVE = re.compile(r"目標價比[^。，；\n]{0,6}高 ([\d.]+)%")


def direction_problems(answer, evidence):
    """「目標價比股價高 64.7%」被寫成「股價比目標價低 64.7%」：數字在工具結果裡，意思卻反了（12/18、12/19 都發生過）。"""
    above = {_canon(n) for n in _TARGET_ABOVE.findall(evidence or "")}
    wrong = [n for n in _PRICE_BELOW.findall(answer or "") if _canon(n) in above]
    # 說明的寫法刻意避開「股價…比目標價低 n%」，不然這句話被放進備用回答時，又會被自己抓到
    return [f"方向寫反：工具說目標價比股價高 {n}%，回答卻寫成股價低於目標價 {n}%；要說股價低多少，請用工具結果裡「換個方向說」那個數字" for n in wrong]


OVERCLAIM_WORDS = ["很準", "不準", "有效", "值得跟", "可以跟", "建議買", "建議賣", "穩賺", "一定", "會漲", "會跌"]


def quanclusion(result, answer, evidence):
    """可信度檢查表：每一項由程式判斷，回傳 [(項目, 結果, 說明)]。"""
    extra = numbers_not_from_tools(answer, evidence)
    reversed_ = direction_problems(answer, evidence)
    matured = result.get("matured", 0)
    overclaim = [w for w in OVERCLAIM_WORDS if w in answer.replace("準不準", "")]   # 「不判斷準不準」是保留的說法，不算
    claim_old = result.get("matured_claim")
    return [
        ("數字都來自工具", "是" if not (extra or reversed_) else "否",
         "說明裡的數字都在工具結果裡" if not (extra or reversed_)
         else "；".join(([f"工具結果裡沒有：{', '.join(extra)}"] if extra else []) + reversed_)),
        ("有和 0050 比", "是" if pd.notna(result.get("bench_return", np.nan)) else "否",
         f"同一天開盤買 {settings.BENCHMARK}，算到同一天" if pd.notna(result.get("bench_return", np.nan))
         else f"{settings.BENCHMARK} 還沒有 {result.get('now_day', '')} 的股價（Yahoo 有時晚一天更新），這次沒辦法比"),
        ("樣本有幾則", "是" if matured >= settings.MIN_SAMPLE else "少",
         f"這家券商過去滿一年的 {matured} 則、還沒滿一年的 {result.get('not_matured', 0)} 則（少於 {settings.MIN_SAMPLE} 則只能當參考）"),
        ("報酬有沒有扣成本", "注意", "沒有扣手續費和證交稅；用還原價，股息有算進去"),
        ("股價算到哪一天", str(result.get("now_day", "沒有資料")), "「到今天的報酬」會隨著哪一天看而改變"),
        ("這則滿一年了嗎", "已滿一年" if claim_old == "是" else "未滿一年，已記下" if claim_old == "否" else "無法判斷",
         f"一年期限 {result.get('due_date', '')}"),
        ("沒有誇大或預測的用詞", "是" if not overclaim else "否", "沒有" if not overclaim else f"出現：{', '.join(overclaim)}"),
        ("已知限制", "注意", "新聞日通常晚於報告日；只收得到有上新聞的報告"),
    ]


# ---------------------------------------------------------------
# 6. 一次跑完
# ---------------------------------------------------------------
USD_MARKS = ("USD", "US$", "美元", "美金")
USD_SKIP_NOTE = "美元（ADR）目標價那一列沒有驗證：美元目標價不能直接和台股股價比"


def is_usd(claim):
    """目標價是美元（例如 ADR）：不能直接和台股股價比，驗證時跳過。"""
    return str(claim.get("target_currency") or "").strip().upper() in USD_MARKS


def verify(claims, news_date, history=None, prices=None, url="", ask=None, downloader=None):
    """確認過的抽取結果 → 每筆的 {result, evidence, answer, checklist}。"""
    history = load_history() if history is None else history
    tickers = {str(c["ticker"]) for c in claims if c.get("ticker")} | set(history["ticker"].unique() if len(history) else [])
    prices = prices if prices is not None else get_prices(sorted(tickers), downloader)
    outputs = []
    for claim in claims:
        if not claim.get("ticker") or not claim.get("broker") or is_usd(claim):
            continue
        result = run_tools(claim, news_date, history, prices, url)
        evidence = "\n".join(evidence_lines(result))
        if settings.MODEL == "offline":
            answer = offline_conclusion(result)
        else:
            try:
                answer = ai_conclusion(result, ask)
                problems = []
                extra = numbers_not_from_tools(answer, evidence)
                if extra:
                    problems.append(f"這些數字不在工具結果裡：{', '.join(extra)}")
                problems += direction_problems(answer, evidence)
                if cut_off(answer):
                    problems.append("上一版沒寫完，最後一行要寫「非投資建議。」")
                if problems:  # Reflection：程式檢查出問題，就把問題告訴 AI 重寫一次
                    answer = ai_conclusion(result, ask, feedback="；".join(problems))
                if cut_off(answer):   # 重寫還是沒寫完：明白標出來，不要讓人以為這就是全部
                    answer = answer.rstrip() + "\n\n**（AI 的說明沒寫完，請以下面的工具結果為準）**\n\n非投資建議。"
            except RuntimeError as error:
                answer = f"**{error}**\n\n" + offline_conclusion(result)
        outputs.append({"result": result, "evidence": evidence, "answer": answer,
                        "checklist": quanclusion(result, answer, evidence)})
    return outputs
