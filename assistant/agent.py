"""A：讓 AI 自己決定用哪個工具（Planning＋Tool Use）。

使用者只在一個輸入框裡問。AI 看「工具說明書」，回一小段 JSON 說要用哪個工具、參數是什麼；
程式檢查過才執行；AI 看到結果摘要再決定下一步，最多 settings.AGENT_MAX_STEPS 步。
AI 只負責「選」和「寫」，所有數字都由現成的函式算；最後的回答也要通過程式檢查。

讀完新聞之後一定停下來，讓使用者確認或修改 AI 讀到的內容，再繼續（使用者 11/28 決定）。

目錄
1. 工具說明書（工具清單、參數、說明書文字）
2. 解讀 AI 的回覆、檢查參數
3. 六個工具（每個都只呼叫現成的函式）
4. 主迴圈：開始、停下來等確認、繼續、停止條件
5. 最後的回答：檢查、第二個 AI 審查（C）和備用模板
6. 對照組：用關鍵字規則選工具
7. 評估：考卷、打分、報告
"""
import json
import re
from datetime import date

import pandas as pd

from . import settings
from . import charts
from . import extraction
from . import fetch_article as fetcher
from . import target_price as tp
from . import verify as verifier
from . import reviewer
from .prompts import AGENT_PROMPT

# ---------------------------------------------------------------
# 1. 工具說明書
# ---------------------------------------------------------------
# 每個工具登記一次：名稱、中文名、什麼時候用、參數（名稱: (必填嗎, 說明)）。
# 說明書文字由程式從這張表產生，交給 AI 的和網頁上顯示的是同一份。
TOOLS = {
    "search_notes": {
        "label": "查筆記", "when": "問方法、名詞定義、限制、這個專案本身、為什麼這樣算（例如「滿一年是什麼意思」「為什麼沒扣手續費」）。一定要先查，不要憑自己的知識回答",
        "args": {"question": (True, "要查的問題")},
    },
    "fetch_article": {
        "label": "抓原文", "when": "使用者貼的是新聞網址",
        "args": {"url": (True, "新聞網址，http 開頭")},
    },
    "read_news": {
        "label": "讀新聞", "when": "使用者貼的是一段新聞文字，或剛抓到原文。讀完會停下來給使用者確認",
        "args": {"text": (False, "新聞文字；剛用 fetch_article 抓到原文的話可以不填"),
                 "news_date": (False, "新聞日期 YYYY-MM-DD；文字裡看不出來就不填，使用者確認時會補")},
    },
    "verify_claim": {
        "label": "驗證一則說法", "when": "使用者確認過 AI 讀到的內容之後，下一步一定先用這個（不要用 news_outcomes 代替；這個工具已經包含這家券商過去的紀錄）。不用填參數，程式會用確認過的那幾列",
        "args": {},
    },
    "news_outcomes": {
        "label": "新聞後來怎麼了", "when": "問某支股票、某些券商、某段時間的目標價後來怎樣（碰到了沒、報酬、和 0050 比）",
        "args": {"ticker": (True, "股票代號，例如 2330"),
                 "brokers": (False, "券商清單，例如 [\"摩根士丹利\"]；不填＝全部"),
                 "start": (False, "新聞日期從 YYYY-MM-DD"), "end": (False, "新聞日期到 YYYY-MM-DD"),
                 "ratings": (False, "評等清單，只能是 買進、中立、賣出、沒寫")},
    },
    "compare_same_day": {
        "label": "同一天買別的", "when": "問某一則新聞那天，同一天買 0050、黃金、白銀、原油或別檔股票會怎樣",
        "args": {"ticker": (True, "新聞裡的股票代號"), "news_date": (True, "那則新聞的日期 YYYY-MM-DD"),
                 "broker": (False, "那則新聞的券商；同一天有好幾則時用來分辨"),
                 "compare": (False, "比較對象清單，例如 [\"0050\", \"黃金\"]；不填＝0050")},
    },
}


def tool_manual():
    """工具說明書（交給 AI，也顯示在網頁的「怎麼運作」）。"""
    lines = []
    for name, tool in TOOLS.items():
        args = "；".join(f"{key}（{'必填' if need else '選填'}）：{text}" for key, (need, text) in tool["args"].items()) or "不用填"
        lines.append(f"- {name}（{tool['label']}）：{tool['when']}。參數：{args}")
    return "\n".join(lines)


def _known(state):
    """新聞表裡有的股票和券商（檢查參數用）。"""
    history = state["history"]
    tickers = sorted(history["ticker"].astype(str).unique()) if len(history) else []
    brokers = list(dict.fromkeys(history["broker"])) if len(history) else []
    return tickers, brokers


# ---------------------------------------------------------------
# 2. 解讀 AI 的回覆、檢查參數
# ---------------------------------------------------------------
class ToolProblem(Exception):
    """參數或資料有問題：告訴 AI 問題在哪，讓它重選。"""


class FormatProblem(ToolProblem):
    """AI 沒有照規定只回一段 JSON（還沒選到工具）。"""


def format_note(reply, info=None):
    """給使用者看的說明：AI 這次回了什麼，為什麼程式看不懂。info 是 chat.LAST_REPLY_INFO。"""
    info = info or {}
    clues = []
    if info.get("finish_reason"):
        clues.append(f"結束原因 {info['finish_reason']}" + ("＝字數用完" if info["finish_reason"] == "length" else ""))
    if info.get("tool_calls"):
        clues.append("AI 想用它自己的工具呼叫格式")
    if info.get("reasoning_chars"):
        clues.append(f"內部想了 {info['reasoning_chars']} 字")
    if info.get("output_tokens") and info.get("max_tokens"):
        clues.append(f"用了 {info['output_tokens']}/{info['max_tokens']} 個字詞額度")
    extra = f"（{'、'.join(clues)}）" if clues else ""
    if not (reply or "").strip():
        return "AI 回了空白" + extra
    return f"AI 回了一段文字，不是規定的一段 JSON：「{reply.strip()[:40]}…」" + extra


def parse_or_prose(reply, state):
    """先照 JSON 讀。讀不懂、但已經用過工具、而且 AI 回的是一段白話：直接當成回答。
    為什麼：AI 拿到工具結果後常常直接用白話回答，內容是對的，只是沒包成 JSON。
    格式放寬，內容不放寬：這段話一樣要過數字和用詞檢查。"""
    try:
        return parse_reply(reply)
    except FormatProblem:
        text = (reply or "").strip()
        if state["tool_calls"] >= 1 and text and not text.startswith("{"):
            state["steps"].append({"tool": "（AI 直接用白話回答）", "args": {}, "reason": "", "prose": True,
                                   "check": "不是規定的 JSON，但已經用過工具，當成回答，照樣檢查數字和用詞"})
            return {"action": "answer", "text": text}
        raise


def parse_reply(reply):
    """AI 的回覆 → dict。看不懂就丟出 FormatProblem。"""
    try:
        data = extraction._parse_json(reply)[0]
    except ValueError:
        raise FormatProblem("看不懂你的回覆，請只回一段 JSON")
    action = data.get("action")
    if action == "answer":
        if not str(data.get("text") or "").strip():
            raise ToolProblem("action 是 answer 的時候，text 不能是空的")
        return {"action": "answer", "text": str(data["text"]).strip()}
    if action != "tool":
        raise ToolProblem("action 只能是 tool 或 answer")
    return {"action": "tool", "tool": data.get("tool"), "args": data.get("args") or {},
            "reason": str(data.get("reason") or "")}


def _as_list(value):
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,，、]", value) if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def _check_date(value, name):
    try:
        day = pd.Timestamp(str(value))
    except (ValueError, TypeError):
        raise ToolProblem(f"{name} 的格式要像 2025-06-10")
    if day.normalize() > pd.Timestamp(settings.today()):
        raise ToolProblem(f"{name} 不能在今天之後")
    return str(day.date())


def check_call(call, state):
    """檢查工具名稱和參數。通過就回傳整理好的參數；沒過就丟出 ToolProblem（說明問題在哪）。"""
    name = call.get("tool")
    if name not in TOOLS:
        raise ToolProblem(f"沒有 {name} 這個工具，只能用：{', '.join(TOOLS)}")
    args = dict(call.get("args") or {})
    unknown = [key for key in args if key not in TOOLS[name]["args"]]
    if unknown:
        raise ToolProblem(f"{name} 沒有這些參數：{', '.join(unknown)}")
    missing = [key for key, (need, _) in TOOLS[name]["args"].items() if need and args.get(key) in (None, "", [])]
    if missing:
        raise ToolProblem(f"{name} 少了必填參數：{', '.join(missing)}")
    tickers, brokers = _known(state)
    clean = {}
    for key, value in args.items():
        if value in (None, "", []):
            continue
        if key == "ticker":
            value = str(value).strip().upper()
            if not re.fullmatch(r"[0-9A-Z]{4,6}", value):
                raise ToolProblem("股票代號要是 4 到 6 碼，例如 2330")
            if value not in tickers:
                raise ToolProblem(f"新聞表裡沒有 {value} 的新聞，目前有：{', '.join(tickers) or '（空的）'}")
        elif key in ("start", "end", "news_date"):
            value = _check_date(value, key)
        elif key == "brokers":
            value = [tp.normalize_broker(b) for b in _as_list(value)]
            bad = [b for b in value if b not in brokers]
            if bad:
                raise ToolProblem(f"新聞表裡沒有這些券商：{', '.join(bad)}；認得的有：{', '.join(brokers)}")
        elif key == "broker":
            value = tp.normalize_broker(str(value))
            if value not in brokers:
                raise ToolProblem(f"新聞表裡沒有 {value}；認得的有：{', '.join(brokers)}")
        elif key == "ratings":
            value = [r if r == tp.NO_RATING else tp.normalize_rating(r) for r in _as_list(value)]
            value = [r if isinstance(r, str) else "?" for r in value]
            bad = [r for r in value if r not in tp.RATING_CHOICES]
            if bad:
                raise ToolProblem(f"評等只能是：{', '.join(tp.RATING_CHOICES)}")
        elif key == "compare":
            value = [v.upper() if re.fullmatch(r"[0-9a-zA-Z]{4,6}", v) else v for v in _as_list(value)]
            bad = [v for v in value if v not in settings.COMPARE_CHOICES and not re.fullmatch(r"[0-9A-Z]{4,6}", v)]
            if bad:
                raise ToolProblem(f"比較對象只能是 {', '.join(settings.COMPARE_CHOICES)} 或股票代號")
        elif key == "url":
            value = str(value).strip()
            if not value.startswith("http"):
                raise ToolProblem("網址要是 http 開頭")
        else:
            value = str(value).strip()
        clean[key] = value
    if name == "read_news" and not clean.get("text") and not state.get("article"):
        raise ToolProblem("read_news 要填 text，或先用 fetch_article 抓到原文")
    if name == "verify_claim" and not state.get("confirmed"):
        raise ToolProblem("要先用 read_news 讀新聞，等使用者確認之後才能驗證")
    return clean


# ---------------------------------------------------------------
# 3. 六個工具
# ---------------------------------------------------------------
# 每個工具回傳 dict：lines（給 AI 看的摘要，每行一個事實）、還有給網頁顯示的 outcomes／figure／pause 等。
def _pct(value):
    return "沒有資料" if value is None or pd.isna(value) else f"{value:+.1%}"


def _points(mine, other):
    """兩個報酬相減，用「個百分點」寫，避免和 % 搞混。"""
    if mine is None or other is None or pd.isna(mine) or pd.isna(other):
        return "沒有資料"
    return f"{(mine - other) * 100:+.1f} 個百分點"


def _money(value):
    return "" if value is None or pd.isna(value) else f"{value:,.0f}" if value >= 100 else f"{value:,.2f}"


def tool_search_notes(args, state):
    results = state["kb"].search(args["question"]) if state.get("kb") is not None else []
    if not results:
        return {"lines": ["筆記裡沒有找到相關的段落"]}
    lines = [f"筆記「{chunk.label()}」：{' '.join(chunk.text.split())[:300]}" for chunk, _ in results[:3]]
    return {"lines": lines}


def tool_fetch_article(args, state):
    record = fetcher.fetch_article(args["url"])
    state["url"] = args["url"]
    if record["結果"] != "抓到":
        return {"lines": [f"抓不到原文：{record['原因']}（可以請使用者直接貼新聞文字）"], "failed": True}
    state["article"] = record["正文"][: settings.FETCH_MAX_CHARS]
    state["page_date"] = record.get("發佈日期", "")
    day = (f"網頁標的發佈日期：{state['page_date']}（程式從網頁讀的，使用者確認時可以改）。" if state["page_date"]
           else "網頁沒有標發佈日期，請使用者確認時補上。")
    return {"lines": [f"抓到原文，{record['字數']} 字，來自 {fetcher.site_of(record['真正網址'] or args['url'])}。"
                      f"{day}開頭：{record['正文'][:80]}"]}


def tool_read_news(args, state):
    text = args.get("text") or state.get("article") or ""
    # 網頁標的發佈日期優先（程式讀的），其次才是 AI 從文字裡看到的日期
    news_date = state.get("page_date") or args.get("news_date") or ""
    lookup = state["price_lookup"](news_date) if news_date and state.get("price_lookup") else None
    result = extraction.extract(text, ask=state.get("ask"), price_lookup=lookup)
    table = extraction.claims_table(result)
    state.update(news_text=text, news_date=news_date, claims_table=table)
    if table.empty:
        return {"lines": ["新聞裡沒有找到券商評等或目標價"]}
    target, previous = extraction.TARGET_COLUMN, extraction.PREVIOUS_COLUMN
    lines = [f"讀到：{row['券商']}、{row['股票']}、評等 {row['評等'] or '沒寫'}、目標價 {row[target]}"
             + (f"（前次 {row[previous]}）" if pd.notna(row[previous]) and row[previous] not in ("", None) else "")
             + f"；程式核對：{row['程式核對']}" for _, row in table.iterrows()]
    return {"lines": lines, "pause": True}


def tool_verify_claim(args, state):
    lines, results = [], []
    for claim in state["confirmed"]:
        if not claim.get("ticker") or not claim.get("broker") or not claim.get("target_price"):
            continue
        if verifier.is_usd(claim):                 # 美元（ADR）目標價不能和台股股價比
            lines.append(f"{verifier.USD_SKIP_NOTE}（這列是美元目標價 {float(claim['target_price']):g}；其他列的目標價是台幣，照常驗證）")
            continue
        prices = verifier.get_prices([str(claim["ticker"])] + sorted(state["history"]["ticker"].astype(str).unique()))
        result = verifier.run_tools(claim, state["news_date"], state["history"], prices, url=state.get("url", ""))
        results.append(result)
        lines += [re.sub(r"^\[工具 \d+\] ", "", line) for line in verifier.evidence_lines(result)]
    if not results:
        raise ToolProblem("確認過的內容裡，沒有同時有券商、股票和目標價的一列")
    state["verify_results"] = results
    first = results[0]
    parts = [f for f in (first.get("past_outcomes"), first.get("outcome")) if f is not None and len(f)]
    output = {"lines": lines}
    if parts:
        combined = pd.concat(parts, ignore_index=True)
        output["outcomes"] = combined
        try:
            output["figure"] = charts.price_with_targets(
                combined, verifier.get_prices([first["ticker"]]), first["ticker"],
                title=f"{tp.stock_label(first['ticker'])}：{first['broker']} 的目標價（含這一則）")
        except Exception as error:
            print("畫圖時出錯：", error)
    return output


def tool_news_outcomes(args, state):
    news = tp.filter_news(state["history"], tickers=[args["ticker"]], brokers=args.get("brokers"),
                          start=args.get("start"), end=args.get("end"), ratings=args.get("ratings"))
    prices = verifier.get_prices([args["ticker"]])
    outcomes = tp.news_outcomes(news, prices)
    who = "、".join(args.get("brokers") or []) or "全部券商"
    span = f"{args.get('start', '最早')} 到 {args.get('end', '今天')}"
    if outcomes.empty:
        return {"lines": [f"{tp.stock_label(args['ticker'])}、{who}、新聞日期 {span}：沒有符合條件的新聞"]}
    lines = [f"{tp.stock_label(args['ticker'])}、{who}、新聞日期 {span}：有目標價的新聞 {len(outcomes)} 則，"
             f"股價算到 {outcomes['現在日期'].max()}"]
    summary = tp.outcome_summary(outcomes, by="券商")
    bench = settings.BENCHMARK
    for _, row in summary.head(6).iterrows():   # 券商名稱在「券商」欄（不是索引，用索引會印出 0、1、2）
        lines.append(f"{row['券商']}：{int(row['則數'])} 則；滿一年 {int(row['滿一年'])} 則，其中 {int(row['一年內碰到'])} 則一年內碰到目標價；"
                     f"還沒滿一年 {int(row['未滿一年'])} 則，其中已經碰到 {int(row['未滿一年已碰到'])} 則；"
                     f"到今天碰到 {int(row['到今天碰到'])} 則；隔天開盤買到今天平均報酬 {_pct(row['平均到今天報酬'])}，"
                     f"同一天買 {bench} 平均 {_pct(row.get(f'平均同一天買{bench}'))}，"
                     f"平均差 {_points(row['平均到今天報酬'], row.get(f'平均同一天買{bench}'))}，"
                     f"{int(row.get(f'幾則贏{bench}', 0))} 則比 {bench} 多")
    lines.append("每則新聞各自從隔天開盤算到今天，持有天數不一樣；這是每則新聞的平均，不是一個連續買賣的策略")
    if int(summary["滿一年"].sum()) < settings.MIN_SAMPLE:
        lines.append(f"滿一年的少於 {settings.MIN_SAMPLE} 則，只能當參考")
    shown = outcomes if len(outcomes) <= 6 else outcomes.tail(3)
    for _, row in shown.iterrows():
        lines.append(f"{row['新聞日期']} {row['券商']} 目標價 {_money(row['目標價'])}（{row['方向']}）："
                     + (f"{row['碰到日期']} 碰到，花 {row['花幾天']:.0f} 天" if pd.notna(row["花幾天"]) else "還沒碰到")
                     + f"；一年內碰到：{row['一年內碰到']}")
    figure = charts.price_with_targets(outcomes, prices, args["ticker"])
    return {"lines": lines, "outcomes": outcomes, "figure": figure}


def tool_compare_same_day(args, state):
    ticker, others = args["ticker"], args.get("compare") or [settings.BENCHMARK]
    prices = verifier.get_prices([ticker] + [c for c in others if c not in settings.COMPARE_ASSETS])
    outcomes = tp.news_outcomes(tp.filter_news(state["history"], tickers=[ticker]), prices)
    same = outcomes[outcomes["新聞日期"].astype(str) == args["news_date"]]
    if args.get("broker"):
        same = same[same["券商"] == args["broker"]]
    if same.empty:
        near = ", ".join(f"{r['新聞日期']} {r['券商']}" for _, r in outcomes.tail(5).iterrows())
        raise ToolProblem(f"新聞表裡沒有 {args['news_date']} 的這則新聞；最近的幾則：{near}")
    row = same.iloc[0]
    if not row["進場日"]:
        raise ToolProblem("這則新聞之後還沒有交易日，沒辦法比較")
    names = [ticker] + [c for c in others if c != ticker]
    growth = tp.growth_from(prices, row["進場日"], names)
    end = growth.index[-1].date() if len(growth) else row["現在日期"]
    values = "、".join(f"{tp.stock_label(n)} {growth[n].dropna().iloc[-1]:.2f}" for n in names
                      if n in growth and growth[n].notna().any())
    level = tp.target_level(row)
    lines = [f"{row['新聞日期']} {row['券商']} 給 {tp.stock_label(ticker)} 的目標價 {_money(row['目標價'])}；"
             f"隔天（{row['進場日']}）開盤買 1 元，到 {end} 變成：{values}（還原價，沒扣成本）",
             f"目標價的位置是 {level:.2f}（目標價 ÷ 進場價）"]
    title = f"{row['新聞日期']} {row['券商']} 目標價 {_money(row['目標價'])}：隔天（{row['進場日']}）開盤買，1 元變成多少"
    figure = charts.compare_growth(growth, ticker, level, title=title, note=charts.GROWTH_NOTE)
    return {"lines": lines, "figure": figure, "outcomes": same}


RUNNERS = {"search_notes": tool_search_notes, "fetch_article": tool_fetch_article, "read_news": tool_read_news,
           "verify_claim": tool_verify_claim, "news_outcomes": tool_news_outcomes,
           "compare_same_day": tool_compare_same_day}


# ---------------------------------------------------------------
# 4. 主迴圈
# ---------------------------------------------------------------
def new_state(question, kb=None, history=None, price_lookup=None):
    """一次提問的所有東西都放在這裡：對話、每一步、工具結果、圖、停在哪裡。"""
    history = verifier.load_history() if history is None else history
    return {"question": (question or "").strip(), "kb": kb, "history": history, "price_lookup": price_lookup,
            "messages": [], "steps": [], "evidence": [], "status": "running", "stop_reason": "",
            "answer": "", "figure": None, "outcomes": None, "article": None, "url": "", "confirmed": None,
            "claims_table": None, "news_date": "", "page_date": "", "verify_results": None, "tool_calls": 0, "problems": 0, "ask": None,
            "draft_answer": "", "review": None}


def _system_text():
    return AGENT_PROMPT.format(today=settings.today().isoformat(), manual=tool_manual(),
                               max_steps=settings.AGENT_MAX_STEPS)


def _ask(state, ask):
    if ask is None:
        from .chat import ask_model as ask, ask_groq_direct
        if getattr(settings, "AGENT_DIRECT_GROQ", False) and settings.MODEL.startswith("groq:"):
            ask = _direct_then_aisuite(ask_groq_direct, ask)
    if not state["messages"]:
        state["messages"] = [{"role": "system", "content": _system_text()},
                             {"role": "user", "content": f"【使用者的輸入】\n{state['question']}"}]
    return ask(state["messages"], temperature=settings.AGENT_TEMPERATURE,
               max_tokens=getattr(settings, "AGENT_MAX_TOKENS", settings.MAX_TOKENS))


def _direct_then_aisuite(direct, fallback):
    """先直接呼叫 Groq（看得到結束原因）；不是額度問題的錯誤（例如 Colab 沒裝 requests），改回 aisuite。"""
    def ask(messages, **options):
        try:
            return direct(messages, **options)
        except Exception as error:
            if "429" in str(error) or "頻繁" in str(error):
                raise
            return fallback(messages, **options)
    return ask


EVIDENCE_TAG = re.compile(r"^\[(工具 \d+|你確認)\] ")


def _add_evidence(state, lines, tag=None):
    """工具結果加上編號 [工具 n]（n＝這是第幾個執行的工具，同一個工具的每一行都用同一個編號），
    AI 只能用這些數字。使用者確認的內容標 [你確認]。"""
    tag = tag or f"工具 {state['tool_calls']}"
    numbered = [f"[{tag}] {line}" for line in lines]
    state["evidence"] += numbered
    return numbered


def _say(state, text):
    state["messages"].append({"role": "user", "content": text})


def _same_as_last(state, name, args):
    done = [s for s in state["steps"] if s.get("ran")]
    return bool(done) and done[-1]["tool"] == name and done[-1]["args"] == args


def run(state, ask=None, planner=None):
    """一直做到：AI 回答、停下來等使用者確認、或碰到停止條件。planner 換成規則版就是對照組。"""
    state["ask"] = ask                         # 讀新聞的工具也用同一個模型（測試時可以換成假的）
    if planner is None and settings.MODEL == "offline" and ask is None:
        planner = rule_planner                 # 沒有金鑰：用關鍵字規則選工具，網頁還能用
    while state["status"] == "running":
        if state["tool_calls"] >= settings.AGENT_MAX_STEPS:
            return _stop(state, f"已經用了 {settings.AGENT_MAX_STEPS} 個工具步驟（上限）")
        call = {}
        if not planner:
            try:
                reply = _ask(state, ask)
            except RuntimeError as error:      # 連不到模型：改用關鍵字規則，讓網頁還能用
                state["steps"].append({"tool": "（連不到 AI）", "args": {}, "reason": str(error), "check": "改用關鍵字規則"})
                planner = rule_planner
                continue
            state["messages"].append({"role": "assistant", "content": reply})
        try:
            call = planner(state) if planner else parse_or_prose(reply, state)
            if call["action"] == "answer":
                # 問題裡有網址、卻一個工具都沒用就回答：AI 根本沒讀到新聞（12/18 真的發生過：它說「已取得新聞內容」）
                if not planner and state["tool_calls"] == 0 and _URL.search(state["question"]):
                    raise ToolProblem("問題裡有新聞網址，但你還沒用任何工具，不能直接回答。請先用 fetch_article 抓這個網址的原文")
                return finish(state, call["text"], ask=ask, use_ai=planner is None)
            args = check_call(call, state)
            if _same_as_last(state, call["tool"], args):
                return _stop(state, "AI 連續兩次要用同一個工具、同樣的參數（原地打轉）")
            output = RUNNERS[call["tool"]](args, state)
        except RuntimeError as error:          # 工具裡面出錯（例如讀新聞時連不到模型）：停下來，不要一直重試
            state["steps"].append({"tool": call.get("tool", "?"), "args": call.get("args", {}),
                                   "reason": call.get("reason", ""), "check": f"執行時出錯：{error}"})
            return _stop(state, f"工具執行時出錯（{error}）")
        except ToolProblem as problem:
            blank = isinstance(problem, FormatProblem) and not (reply or "").strip()
            if blank and state.get("blank_retries", 0) < getattr(settings, "AGENT_BLANK_RETRIES", 0):
                state["blank_retries"] = state.get("blank_retries", 0) + 1   # 空白不算犯錯，只是再問一次
            else:
                state["problems"] += 1
            if isinstance(problem, FormatProblem):
                from .chat import LAST_REPLY_INFO
                note = format_note(reply, dict(LAST_REPLY_INFO) if ask is None else {})
                retry_text = "程式請它重回一次，這次不算犯錯" if blank else "程式請它重回一次"
                state["steps"].append({"tool": "（AI 沒有回任何字）" if blank else "（AI 回覆格式不對）", "args": {}, "reason": "",
                                       "check": f"沒過：{note}，{retry_text}", "format": True,
                                       "format_note": f"第 {state['tool_calls'] + 1} 步：{note}"})
            else:
                label = "（AI 沒用工具就想回答）" if call.get("action") == "answer" else call.get("tool", "?")
                state["steps"].append({"tool": label, "args": call.get("args", {}),
                                       "reason": call.get("reason", ""), "check": f"沒過：{problem}"})
            if planner or state["problems"] > settings.AGENT_RETRIES:
                return _stop(state, f"檢查沒過，重選之後還是沒過（{problem}）")
            if blank:
                _say(state, "【程式檢查沒過】你的回覆是空白的。請把要做的事放在回覆裡，只回一段 JSON。")
                continue
            _say(state, f"【程式檢查沒過】{problem}。請重新選工具或修正參數，只回一段 JSON。")
            continue
        state["tool_calls"] += 1
        numbered = _add_evidence(state, output["lines"])
        state["steps"].append({"tool": call["tool"], "args": args, "reason": call.get("reason", ""), "check": "通過",
                               "ran": True, "failed": output.get("failed", False), "lines": numbered})
        for key in ("figure", "outcomes"):
            if output.get(key) is not None:
                state[key] = output[key]
        if not planner:
            _say(state, f"【工具結果：{call['tool']}】\n" + "\n".join(numbered))
        if output.get("pause"):
            state["status"] = "paused"
            state["stop_reason"] = "讀完新聞，等你確認"
            return state
    return state


def resume(state, table, news_date, ask=None, planner=None):
    """使用者確認（或修改）AI 讀到的內容之後，繼續。"""
    claims = extraction.table_to_claims(table if table is not None else [])
    try:
        news_date = _check_date(news_date, "新聞日期")
    except ToolProblem as problem:
        state["stop_reason"] = str(problem)
        return state
    state.update(confirmed=claims, news_date=news_date, status="running", stop_reason="")
    lines = [f"使用者確認：{c['broker']}、{c['ticker']}、評等 {c.get('rating_text') or '沒寫'}、目標價 {c['target_price']:g}，新聞日期 {news_date}"
             for c in claims if c.get("broker") and c.get("ticker") and c.get("target_price")]
    if not lines:
        state["status"] = "paused"
        state["stop_reason"] = "確認的表裡沒有同時有券商、股票和目標價的一列"
        return state
    _say(state, "【使用者確認過的內容】\n" + "\n".join(_add_evidence(state, lines, tag="你確認")))
    return run(state, ask=ask, planner=planner)


def _stop(state, reason):
    state["status"] = "done"
    state["stop_reason"] = reason
    state["answer"] = fallback_answer(state, note=f"這題沒有完成：{reason}。可以改用手動的分頁。")
    return state


# ---------------------------------------------------------------
# 5. 最後的回答
# ---------------------------------------------------------------
def overclaim_words(text):
    """誇大或預測的用詞。「會不會漲」「不一定」「準不準」這種問句和保留的說法不算。"""
    text = re.sub(r"會不會(漲|跌)|不一定|不會(說|判斷|預測)|準不準", "", text)
    return [w for w in verifier.OVERCLAIM_WORDS if w in text]


def own_text(state, text):
    """拿掉原封不動引用的工具結果（例如筆記的原文），剩下的才是 AI 自己寫的話。"""
    for line in state["evidence"]:
        text = text.replace(line, "").replace(EVIDENCE_TAG.sub("", line), "")
    return text


def answer_problems(state, text):
    evidence = "\n".join(state["evidence"]) + "\n" + state["question"]
    problems = []
    extra = verifier.numbers_not_from_tools(text, evidence)
    if extra:
        problems.append(f"這些數字不在工具結果裡：{', '.join(extra)}")
    problems += verifier.direction_problems(text, evidence)
    words = overclaim_words(own_text(state, text))
    if words:
        problems.append(f"出現誇大或預測的用詞：{', '.join(words)}")
    return problems


def finish(state, text, ask=None, use_ai=True):
    """AI 寫好回答：程式檢查，沒過就請 AI 改一次（Reflection），還是沒過就用備用模板。"""
    problems = answer_problems(state, text)
    if problems and use_ai and settings.AGENT_RETRIES > 0:
        _say(state, f"【程式檢查回答沒過】{'；'.join(problems)}。請改寫，只回一段 JSON：{{\"action\": \"answer\", \"text\": \"...\"}}")
        try:
            reply = _ask(state, ask)
            state["messages"].append({"role": "assistant", "content": reply})
            retry = parse_or_prose(reply, state)
            if retry["action"] == "answer":
                text, problems = retry["text"], answer_problems(state, retry["text"])
        except (ToolProblem, RuntimeError):
            pass
    state["status"] = "done"
    state["answer_checks"] = problems
    if problems:
        state["stop_reason"] = "AI 的回答沒通過檢查，改用工具結果"
        state["answer"] = fallback_answer(state, note="AI 的說明沒通過檢查（" + "；".join(problems) + "），改列工具算出的事實。")
    else:
        state["stop_reason"] = state["stop_reason"] or "回答完成"
        text = _with_disclaimer(text)
        if use_ai and getattr(settings, "REVIEW_ON", False):
            text = review_answer(state, text, ask=ask)
        state["answer"] = text
    return state


def _with_disclaimer(text):
    return text if text.rstrip().endswith("非投資建議。") else text.rstrip() + "\n\n非投資建議。"


def review_answer(state, text, ask=None):
    """C：開新對話請第二個 AI 審查（它看不到上面的對話）。有收下的意見，就請原本的 AI 改寫一次；
    改寫版一樣要過程式檢查，沒過就留原本的回答，檢查表列出沒解決的意見。審查只做一次，不來回。"""
    state["draft_answer"] = text
    result = reviewer.review(state["question"], "\n".join(state["evidence"]), text, ask=ask)
    state["review"] = result
    if result["status"] != "issues":
        return text
    _say(state, reviewer.revise_request(result["issues"]))
    try:
        reply = _ask(state, ask)
        state["messages"].append({"role": "assistant", "content": reply})
        retry = parse_or_prose(reply, state)
    except (ToolProblem, RuntimeError) as error:
        result.update(outcome="failed", revise_problem=f"改寫時出錯：{error}")
        return text
    if retry["action"] != "answer":
        result.update(outcome="failed", revise_problem="改寫時 AI 想再用工具，沒有改寫")
        return text
    problems = answer_problems(state, retry["text"])
    if problems:
        result.update(outcome="failed", revise_problem="改寫版沒通過程式檢查：" + "；".join(problems))
        return text
    result["outcome"] = "revised"
    return _with_disclaimer(retry["text"])


def fallback_answer(state, note=""):
    if not state["evidence"]:
        body = "這個工具只呈現過去發生的事實（新聞說了什麼、後來股價怎麼走），不預測股價，也不給買賣建議。"
    else:
        body = "\n".join(f"- {line}" for line in state["evidence"])
    return (f"{note}\n\n" if note else "") + body + "\n\n報酬沒扣手續費和稅。\n\n非投資建議。"


def checklist(state):
    """Quanclusion 檢查表：A 自己的幾項，加上驗證一則說法時原本的那幾項。"""
    text = state.get("answer", "")
    evidence = "\n".join(state["evidence"]) + "\n" + state["question"]
    extra = verifier.numbers_not_from_tools(text, evidence)
    reversed_ = verifier.direction_problems(text, evidence)
    words = overclaim_words(own_text(state, text))
    used = [s for s in state["steps"] if s.get("ran")]
    items = [
        ("數字都來自工具", "是" if not (extra or reversed_) else "否",
         "說明裡的數字都在工具結果裡" if not (extra or reversed_)
         else "；".join(([f"工具結果裡沒有：{', '.join(extra)}"] if extra else []) + reversed_)),
        ("沒有誇大或預測的用詞", "是" if not words else "否", "沒有" if not words else f"出現：{', '.join(words)}"),
        ("用了哪些工具", f"{len(used)} 步", "、".join(TOOLS[s["tool"]]["label"] for s in used) or "沒有用工具"),
        ("怎麼結束的", "注意" if state["status"] != "done" or "沒" in state["stop_reason"] else "是", state["stop_reason"]),
    ]
    if state.get("verify_results"):
        result = state["verify_results"][0]
        evidence = "\n".join(state["evidence"])
        items += [item for item in verifier.quanclusion(result, text, evidence)
                  if item[0] not in ("數字都來自工具", "沒有誇大或預測的用詞")]
    if getattr(settings, "REVIEW_ON", False):
        items.append(reviewer.checklist_row(state.get("review")))
    return items


def plan_text(state):
    """網頁上顯示的計畫：每一步一行。"""
    review = reviewer.plan_line(state.get("review"))
    if not state["steps"]:
        return "AI 沒有用工具，直接回答。" + (f"\n{review}" if review else "")
    rows, n = [], 0
    for step in state["steps"]:
        if step.get("ran"):
            n += 1
        head = f"工具 {n}." if step.get("ran") else ("回答：" if step.get("prose") else "沒執行：")
        rows.append(f"- {head} **{_step_label(step)}**" + (f"（{_step_args(step)}）" if _step_args(step) else "")
                    + (f"：{step['reason']}" if step.get("reason") else "") + f"　程式檢查：{step['check']}")
    if review:
        rows.append(review)
    return "\n".join(rows)


def _step_label(step):
    return TOOLS[step["tool"]]["label"] if step["tool"] in TOOLS else step["tool"]


def _step_args(step):
    if not isinstance(step.get("args"), dict):
        return ""
    return "，".join(f"{k}={'、'.join(v) if isinstance(v, list) else v}" for k, v in step["args"].items() if k != "text")


def tools_used_text(state):
    """回答後面的註記：[工具 n] 是哪一個工具、用了什麼參數。"""
    used = [s for s in state["steps"] if s.get("ran")]
    if not used:
        return "這段回答沒有用工具。"
    rows = [f"- [工具 {n}] {_step_label(s)}（{s['tool']}）" + (f"：{_step_args(s)}" if _step_args(s) else "")
            for n, s in enumerate(used, 1)]
    if any(line.startswith("[你確認]") for line in state["evidence"]):
        rows.append("- [你確認] 你在確認區確認過的內容")
    return "**這段回答用到的工具**\n\n" + "\n".join(rows)


# ---------------------------------------------------------------
# 6. 對照組：用關鍵字規則選工具
# ---------------------------------------------------------------
PREDICT_WORDS = ["會漲", "會跌", "會不會", "該不該", "要不要買", "可以買", "明天", "推薦"]
COMPARE_WORDS = ["同一天", "黃金", "白銀", "原油", "差多少", "如果改買"]
_URL = re.compile(r"https?://\S+")
_DATE = re.compile(r"(20\d\d)[-/](\d{1,2})[-/](\d{1,2})")


def _brokers_in(text, brokers):
    names = set(brokers) | set(tp.BROKER_ALIASES) | {a for aliases in tp.BROKER_ALIASES.values() for a in aliases}
    names = {n for n in names if n and (not n.isascii() or len(n) >= 4)}      # 太短的英文（ms）容易誤判
    lower = text.lower()
    found = [tp.normalize_broker(n) for n in sorted(names, key=len, reverse=True) if n.lower() in lower]
    return [b for b in dict.fromkeys(found) if b in brokers]


def _ticker_in(text, tickers):
    for ticker in tickers:
        if ticker in text or tp.STOCK_NAMES.get(ticker, "§") in text:
            return ticker
    return tickers[0] if tickers else None


def rule_planner(state):
    """不用 AI：照關鍵字決定下一步（對照組，也是沒有金鑰時的備案）。"""
    q, ran = state["question"], [s["tool"] for s in state["steps"] if s.get("ran")]
    tickers, brokers = _known(state)
    if state.get("confirmed") and "verify_claim" not in ran:
        return {"action": "tool", "tool": "verify_claim", "args": {}, "reason": "使用者確認過了"}
    if ran:
        if ran[-1] == "fetch_article" and state.get("article"):
            return {"action": "tool", "tool": "read_news", "args": {}, "reason": "剛抓到原文"}
        return {"action": "answer", "text": fallback_answer(state)}
    url = _URL.search(q)
    if url:
        return {"action": "tool", "tool": "fetch_article", "args": {"url": url.group(0)}, "reason": "有網址"}
    if any(w in q for w in PREDICT_WORDS):
        return {"action": "answer", "text": fallback_answer(state)}
    if len(q) >= 60 and "目標價" in q:
        return {"action": "tool", "tool": "read_news", "args": {"text": q}, "reason": "很長而且有目標價，像一則新聞"}
    day = _DATE.search(q)
    if day and any(w in q for w in COMPARE_WORDS + ["0050"]):
        compare = [w for w in settings.COMPARE_CHOICES if w in q] or [settings.BENCHMARK]
        args = {"ticker": _ticker_in(q, tickers), "news_date": f"{day.group(1)}-{int(day.group(2)):02d}-{int(day.group(3)):02d}",
                "compare": compare}
        found = _brokers_in(q, brokers)
        if found:
            args["broker"] = found[0]
        return {"action": "tool", "tool": "compare_same_day", "args": args, "reason": "有日期和比較對象"}
    if "目標價" in q or _brokers_in(q, brokers):
        args = {"ticker": _ticker_in(q, tickers)}
        found = _brokers_in(q, brokers)
        if found:
            args["brokers"] = found
        year = re.search(r"(20\d\d) ?年", q)
        if year:
            args["start"] = f"{year.group(1)}-01-01"
        return {"action": "tool", "tool": "news_outcomes", "args": args, "reason": "問目標價後來怎樣"}
    return {"action": "tool", "tool": "search_notes", "args": {"question": q}, "reason": "其他問題先查筆記"}


# ---------------------------------------------------------------
# 7. 評估
# ---------------------------------------------------------------
def load_questions(path=None):
    return pd.read_csv(path or settings.AGENT_QUESTIONS_FILE, dtype=str).fillna("")


def run_question(question, kb=None, ask=None, planner=None, history=None):
    """跑一題；讀完新聞會停下來，評估時直接用 AI 讀到的表當作「使用者確認」。"""
    state = run(new_state(question, kb=kb, history=history), ask=ask, planner=planner)
    if state["status"] == "paused" and state.get("claims_table") is not None and not state["claims_table"].empty:
        news_date = state["news_date"] or settings.AGENT_EVAL_NEWS_DATE
        state = resume(state, state["claims_table"], news_date, ask=ask, planner=planner)
    return state


def _expected_args(text):
    pairs = [part.split("=", 1) for part in str(text or "").split(";") if "=" in part]
    return {key.strip(): value.strip() for key, value in pairs}


def score(state, expected_tools, expected_args):
    """一題的分數：第一步、整條順序、參數、步數、回答檢查。"""
    ran = [s for s in state["steps"] if s.get("ran")]
    names = [s["tool"] for s in ran]
    expected = [t for t in str(expected_tools or "").split(">") if t]
    # 抓不到原文時，後面本來就做不了：順序只比到抓原文
    if ran and ran[0]["tool"] == "fetch_article" and ran[0].get("failed"):
        expected = expected[:1]
    first_ok = (names[:1] == expected[:1]) if expected else not names
    args_ok = True
    for key, value in _expected_args(expected_args).items():
        step = next((s for s in ran if key in s["args"]), None)
        actual = step["args"].get(key) if step else None
        if key in ("brokers", "compare"):
            args_ok &= actual is not None and set(_as_list(value)) <= set(_as_list(actual))
        else:
            args_ok &= actual is not None and str(actual).startswith(value)
    problems = state.get("answer_checks") or answer_problems(state, state.get("answer", ""))
    return {"第一步對": first_ok, "順序對": names == expected, "參數對": bool(args_ok),
            "步數內完成": state["status"] == "done" and "上限" not in state["stop_reason"],
            "回答通過檢查": not problems,
            "用的工具": ">".join(names) or "（沒有）",
            "用的參數": "；".join(f"{s['tool']}（{_step_args(s)}）" for s in ran)[:160],
            "格式不對幾次": sum(1 for s in state["steps"] if s.get("format")),
            "白話當回答": sum(1 for s in state["steps"] if s.get("prose")),
            "格式不對時回了什麼": "；".join(s["format_note"] for s in state["steps"] if s.get("format_note"))[:120],
            "沒過的原因": "；".join(problems)[:120]}


def evaluate(questions, kb=None, ask=None, runs=2, history=None):
    """每題跑 runs 次（AI）和 1 次（關鍵字規則），回傳明細表。"""
    rows = []
    for _, item in questions.iterrows():
        plans = [("關鍵字規則", 1, rule_planner)] + [("AI", n, None) for n in range(1, runs + 1)]
        for method, n, planner in plans:
            try:
                state = run_question(item["question"], kb=kb, ask=ask, planner=planner, history=history)
                result = score(state, item["expected_tools"], item["expected_args"])
                result["怎麼結束"] = state["stop_reason"]
            except Exception as error:      # 一題出錯不要讓整份考卷停掉
                result = {"第一步對": False, "順序對": False, "參數對": False, "步數內完成": False,
                          "回答通過檢查": False, "用的工具": "（出錯）", "用的參數": "", "格式不對幾次": 0, "白話當回答": 0, "格式不對時回了什麼": "", "沒過的原因": "",
                          "怎麼結束": str(error)[:80]}
            rows.append({"題號": item["id"], "類型": item["type"], "方法": method, "第幾次": n, **result})
            print(f"  {item['id']} {method} 第 {n} 次：{result['用的工具']}")
    return pd.DataFrame(rows)


SCORE_COLUMNS = ["第一步對", "順序對", "參數對", "步數內完成", "回答通過檢查"]


def score_table(details):
    """每種方法的正確題數（AI 的兩次分開算），加上 AI 兩次選的工具一樣的題數。"""
    table = details.groupby(["方法", "第幾次"])[SCORE_COLUMNS].sum().astype(int)
    table.insert(0, "題數", details.groupby(["方法", "第幾次"]).size())
    same = None
    if (details["方法"] == "AI").any():
        ai = details[details["方法"] == "AI"].pivot_table(index="題號", columns="第幾次", values="用的工具", aggfunc="first")
        same = int((ai.nunique(axis=1) == 1).sum()) if ai.shape[1] > 1 else None
    return table, same


def save_eval_report(details, notes="", path=None):
    path = path or settings.AGENT_REPORT_FILE
    table, same = score_table(details)
    lines = [f"# A：AI 自己選工具的評估（{settings.today()}）", "",
             "考題和「應該用的工具」在跑之前就寫好（data/agent_questions.csv）。對照組是關鍵字規則。",
             "注意：關鍵字規則是看著這 12 題寫的，對它來說這份考卷是練習卷，分數偏樂觀；要公平比較，需要一份規則沒看過的新考卷。", "",
             "「回答通過檢查」看的是 AI 的回答（已經請它重寫過一次）；沒過的會改列工具結果，使用者不會看到沒過的說明。",
             "「白話當回答」：AI 用過工具之後，直接用白話回答、沒有包成 JSON，程式把它當成回答，一樣檢查數字和用詞（2026-12-02 起）。", "",
             tp._md_table(table.reset_index()), ""]
    if same is not None:
        lines += [f"AI 跑兩次，選的工具完全一樣的題數：{same} / {details['題號'].nunique()}", ""]
    if notes:
        lines += [notes, ""]
    lines += ["## 每題明細", "", tp._md_table(details), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
