"""AI 讀新聞：從沒有固定格式的中文新聞裡，抽出「哪家券商、哪檔股票、什麼評等、目標價多少」。

為什麼這一步交給生成式 AI：新聞的寫法千變萬化（「大摩」「摩根士丹利」「美系外資」，
「上看」「調升至」「喊到」），用固定規則很難抓全；改寫、整理眼前的文字正是語言模型擅長的事。
為什麼還要程式核對：語言模型是「預測下一個字」，可能把數字寫錯，或寫成它記得的數字（幻覺）。
「這個數字有沒有出現在原文裡」用程式比對就能確定，所以用確定的檢查，去管不確定的生成（Reflection）。

目錄
1. 給 AI 的指示
2. 規則版抽取（對照組，也是沒有金鑰時的替代品）
3. AI 抽取
4. 程式核對
5. 抽取＋核對＋重抽（Reflection）
   5A. 分流：哪幾則要人看
   5B. 對照實驗：一次只改一個地方
6. 轉成新聞表的格式
7. 讀 news_raw.md、評測正確率
"""
import json
import re

import numpy as np
import pandas as pd

from . import settings
from .target_price import BROKER_ALIASES, OTHER_BROKERS, normalize_broker, normalize_rating

# 常見股票的名稱，用來核對「股票有沒有出現在原文」。要驗證別的股票，加在這裡
STOCK_NAMES = {
    "2330": ["台積電", "台積", "臺積電", "臺積", "TSMC"], "2317": ["鴻海"], "2454": ["聯發科"], "2308": ["台達電"],
    "2382": ["廣達"], "2303": ["聯電"], "3711": ["日月光投控", "日月光"], "2881": ["富邦金"],
    "2882": ["國泰金"], "2891": ["中信金"], "2412": ["中華電"], "3008": ["大立光"], "2357": ["華碩"],
    "3034": ["聯詠"], "2379": ["瑞昱"], "6669": ["緯穎"], "3017": ["奇鋐"], "3443": ["創意"],
    "3037": ["欣興"], "2345": ["智邦"],
}

FIELDS = ["broker", "broker_named", "ticker", "stock_name", "rating_text", "target_price",
          "target_currency", "previous_target", "report_date_hint", "quote", "uncertain"]


# ---------------------------------------------------------------
# 1. 給 AI 的指示
# ---------------------------------------------------------------
# 第 1 版（11/24）：第一、二次正式評測用的版本，留著才能比較前後
EXTRACTION_PROMPT_V1 = """你是財經新聞的資料整理員。從【新聞】裡找出每一則「券商對某檔股票給的評等或目標價」，整理成 JSON。

規則：
1. 只能用【新聞】裡寫的內容，不要用你自己記得的數字或事件。數字照原文抄。
2. 一篇新聞講到好幾家券商或好幾檔股票，就輸出好幾筆，每一筆的券商和股票要對得上。
3. 新的目標價和舊的目標價要分清楚：「從 1,500 調升至 1,800」新的是 1800，舊的是 1500。
4. 寫「美系外資」「某外資」「法人」這種沒有名字的，broker 照抄，broker_named 填 false。
5. 目標價的幣別：台股填 "TWD"；寫美元或是 ADR 的填 "USD"；看不出來填 "unknown"。
6. 「上看兩千」這種寫法，target_price 填 2000，並在 uncertain 裡寫「原文是上看，不是明確目標價」。目標價是區間時填上限，並在 uncertain 說明。
7. quote 一定要是【新聞】裡一字不差的一句話（包含目標價的那句）。
8. 有任何不確定的地方，寫在 uncertain（字串清單）；沒有就給空清單。
9. 沒有任何券商評等或目標價時，輸出空清單 []。

只輸出 JSON，不要任何說明文字。格式：
[{"broker": "大摩", "broker_named": true, "ticker": "2330", "stock_name": "台積電", "rating_text": "優於大盤",
  "target_price": 1800, "target_currency": "TWD", "previous_target": 1500, "report_date_hint": "昨日",
  "quote": "（原文那一句）", "uncertain": []}]
欄位沒有資料填 null。ticker 不知道就填 null，不要猜。"""

# 第 2 版（11/26）：依第二次評測錯的「類型」加上選擇規則。
# 注意：這些類型是從考卷的錯題看出來的，所以第 2 版在同一份考卷上的分數會偏樂觀，
# 要用新的一批盲填考卷才量得公平（見 00_final_project_overview.md 6.9）。
# 範例是自己編的句子，不是考卷或資料裡的新聞。
_RULES_ONLY = """

選擇規則（一篇新聞有好幾個數字時，照這個順序判斷）：
10. 新聞有標題時，標題提到的第一家券商那一筆放在最前面；其他家照第 2 條另外輸出。
11. 同一家券商在文章裡有好幾次目標價（例如去年、上次、這次），target_price 只填這篇報導說的最新一次，前一次填 previous_target。
12. 「市場共識」「平均目標價」「法人預估」「多家外資」不是某一家券商給的，不能當成券商的目標價；只有這種數字時 target_price 填 null，並在 uncertain 寫出來。
13. 評等用內文裡的正式用詞（例如「優於大盤」「加碼」「買進」「中立」）。標題的口語（例如「喊買」「看好」「力挺」）只有在內文完全沒有正式用詞時才用，並在 uncertain 註明。"""

_EXAMPLES = """

範例一（自己編的）：
【新聞】標題：甲證券大升 A 公司目標價。甲證券表示，將 A 公司目標價由 800 元調升至 950 元，維持「買進」評等；市場共識目標價約 900 元。
輸出：[{"broker": "甲證券", "broker_named": true, "ticker": null, "stock_name": "A 公司", "rating_text": "買進",
  "target_price": 950, "target_currency": "TWD", "previous_target": 800, "report_date_hint": null,
  "quote": "甲證券表示，將 A 公司目標價由 800 元調升至 950 元，維持「買進」評等", "uncertain": []}]

範例二（自己編的）：
【新聞】標題：乙外資喊買 B 公司。乙外資報告給予 B 公司「加碼」評等，目標價 120 元；丙證券則看 110 元。
輸出：[{"broker": "乙外資", "broker_named": true, "ticker": null, "stock_name": "B 公司", "rating_text": "加碼",
  "target_price": 120, "target_currency": "TWD", "previous_target": null, "report_date_hint": null,
  "quote": "乙外資報告給予 B 公司「加碼」評等，目標價 120 元", "uncertain": []},
 {"broker": "丙證券", "broker_named": true, "ticker": null, "stock_name": "B 公司", "rating_text": null,
  "target_price": 110, "target_currency": "TWD", "previous_target": null, "report_date_hint": null,
  "quote": "丙證券則看 110 元", "uncertain": ["原文是「看」，沒有寫明是目標價"]}]"""

_SELECTION_RULES = _RULES_ONLY + _EXAMPLES
EXTRACTION_PROMPT_V2 = EXTRACTION_PROMPT_V1.replace("\n\n只輸出 JSON", _SELECTION_RULES + "\n\n只輸出 JSON")

# 實驗用（11/26 晚）：v2 拿掉兩則範例，只留選擇規則。用來分辨 v2 變準是靠規則還是靠範例
EXTRACTION_PROMPT_V2_RULES = EXTRACTION_PROMPT_V1.replace("\n\n只輸出 JSON", _RULES_ONLY + "\n\n只輸出 JSON")

# 第 3 版（11/27）：對照實驗顯示範例沒有量得到的幫助，所以從「只有規則」出發，再加一條：
# 原文沒寫股票時不要猜，推測寫在 uncertain。AI 可以建議，但正式欄位只收原文寫的，推測交給人確認
_RULE_GUESS = """
14. 原文沒有寫股票名稱或代號時，ticker 和 stock_name 都填 null，不要猜。如果從內文看得出可能是哪一檔，寫在 uncertain，格式：「推測股票：台積電（2330），理由：內文提到晶圓代工龍頭」。"""
EXTRACTION_PROMPT_V3 = EXTRACTION_PROMPT_V1.replace("\n\n只輸出 JSON", _RULES_ONLY + _RULE_GUESS + "\n\n只輸出 JSON")

PROMPTS = {"v1": EXTRACTION_PROMPT_V1, "v2": EXTRACTION_PROMPT_V2, "v2_rules": EXTRACTION_PROMPT_V2_RULES,
           "v3": EXTRACTION_PROMPT_V3}


def extraction_prompt(version=None):
    """依 settings.PROMPT_VERSION 回傳要用的指示（沒設定就用 v2）。"""
    version = version or getattr(settings, "PROMPT_VERSION", "v2")
    if version not in PROMPTS:
        raise ValueError(f"沒有這個 prompt 版本：{version}（可以用 {list(PROMPTS)}）")
    return PROMPTS[version]


EXTRACTION_PROMPT = EXTRACTION_PROMPT_V1   # 舊程式相容用；實際呼叫一律走 extraction_prompt()

RETRY_PROMPT = """程式核對了你剛才的結果，發現這些問題：
{issues}

請重新閱讀【新聞】，修正後輸出完整的 JSON（同樣的格式）。真的無法確定的，寫在 uncertain，不要硬填。"""


# ---------------------------------------------------------------
# 2. 規則版抽取（對照組）
# ---------------------------------------------------------------
_NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
_TARGET_PATTERNS = [
    rf"目標價[^0-9。，,；]{{0,12}}?(?:由|從)\s*{_NUMBER}\s*元?[^0-9。]{{0,10}}?(?:調升|調高|上修|調降|下修|調至|升至|降至|至|到)\s*{_NUMBER}",
    rf"目標價[^0-9。；]{{0,15}}?{_NUMBER}",
]


def _to_number(text):
    return float(str(text).replace(",", "")) if text is not None else np.nan


def rule_based_extract(text):
    """不用 AI 的抽取：只認得「目標價…數字」和券商別名。用來和 AI 比較，也當作離線模式。"""
    text = str(text)
    broker = next((alias for name, aliases in BROKER_ALIASES.items() for alias in aliases
                   if len(alias) > 2 or not alias.isascii() if alias in text), None)
    ticker = next((code for code, names in STOCK_NAMES.items() if code in text or any(n in text for n in names)), None)
    target, previous = np.nan, np.nan
    for index, pattern in enumerate(_TARGET_PATTERNS):
        match = re.search(pattern, text)
        if match:
            if index == 0:
                previous, target = _to_number(match.group(1)), _to_number(match.group(2))
            else:
                target = _to_number(match.group(1))
            break
    rating_text = next((word for word in ["優於大盤", "加碼", "買進", "增持", "中立", "持有", "劣於大盤", "減碼", "賣出"]
                        if word in text), None)
    if broker is None and np.isnan(target):
        return []
    return [{"broker": broker, "broker_named": broker is not None, "ticker": ticker,
             "stock_name": STOCK_NAMES.get(ticker, [None])[0] if ticker else None,
             "rating_text": rating_text, "target_price": None if np.isnan(target) else target,
             "target_currency": "unknown", "previous_target": None if np.isnan(previous) else previous,
             "report_date_hint": None, "quote": None, "uncertain": ["規則版，沒有判斷能力"]}]


# ---------------------------------------------------------------
# 3. AI 抽取
# ---------------------------------------------------------------
def _parse_json(reply):
    """從模型的回答裡取出 JSON 清單。

    模型有時會加 ```json、前後說明，或在 JSON 後面又多寫一段（例如再附一個清單），
    所以從第一個 [ 或 { 開始，只讀「第一段完整的 JSON」，後面多的不管。
    """
    text = re.sub(r"```(?:json)?", "", reply or "").strip()
    decoder = json.JSONDecoder()
    for position, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            data, _ = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list) and all(isinstance(item, dict) for item in data):
            return data
    raise ValueError("模型沒有回傳看得懂的 JSON")


def _clean(claim):
    """補齊欄位、整理型別。"""
    record = {field: claim.get(field) for field in FIELDS}
    for field in ["target_price", "previous_target"]:
        try:
            record[field] = None if record[field] in (None, "") else float(str(record[field]).replace(",", ""))
        except ValueError:
            record[field] = None
    if record["ticker"] is not None:
        record["ticker"] = str(record["ticker"]).strip().upper().replace(".TW", "")
    if not isinstance(record["uncertain"], list):
        record["uncertain"] = [str(record["uncertain"])] if record["uncertain"] else []
    record["broker_named"] = bool(record["broker_named"]) if record["broker_named"] is not None else True
    return record


# 美股 ADR 代號對回台股代號
ADR_CODES = {"TSM": "2330", "UMC": "2303", "ASX": "3711"}


def _fill_ticker(record, text):
    """AI 常常只寫「台積電」不寫代號，或寫 ADR 的「TSM」。這是固定的對照，交給程式補：
    代號空白時，從原文的股票名稱對回代號；ADR 代號換成台股代號。"""
    ticker = record.get("ticker")
    if ticker in ADR_CODES:
        record["ticker"] = ADR_CODES[ticker]
    elif not ticker:
        # AI 填的股票名稱也要真的出現在原文，才拿來對代號；不然等於把 AI 的猜測當成事實
        names = [record.get("stock_name")] if record.get("stock_name") and record.get("stock_name") in text else []
        for code, words in STOCK_NAMES.items():
            if any(name in words for name in names) or code in text or any(word in text for word in words):
                record["ticker"] = code
                break
    return record


def ai_extract(text, ask=None, extra_messages=None, prompt_version=None, temperature=None, model=None):
    """請 AI 抽取。ask 是呼叫模型的函式（預設 chat.ask_model；測試時可以換成假的）。
    temperature、model 不填就用 settings 的值（對照實驗才會改）。回傳 (抽取結果清單, 對話紀錄)。"""
    if ask is None:
        from .chat import ask_model as ask
    messages = [{"role": "system", "content": extraction_prompt(prompt_version)},
                {"role": "user", "content": f"【新聞】\n{text}"}]
    messages += extra_messages or []
    temperature = settings.EXTRACTION_TEMPERATURE if temperature is None else temperature
    options = {"model": model} if model else {}          # 沒指定模型就不傳，假的 ask 函式才不會出錯
    reply = ask(messages, temperature=temperature, max_tokens=settings.EXTRACTION_MAX_TOKENS, **options)
    claims = [_fill_ticker(_clean(c), text) for c in _parse_json(reply)]
    return claims, messages + [{"role": "assistant", "content": reply}]


# ---------------------------------------------------------------
# 4. 程式核對
# ---------------------------------------------------------------
def _number_forms(value):
    """1800 → ["1800", "1,800"]；1800.5 → ["1800.5", "1,800.5"]。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    whole = int(value) if float(value).is_integer() else None
    forms = {f"{value:g}"}
    if whole is not None:
        forms |= {str(whole), f"{whole:,}"}
    return list(forms)


_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def _chinese_number_hint(value, text):
    """「上看兩千」「千元」這類寫法：數字找不到時，看看原文有沒有中文數字的說法。"""
    words = {1000: ["千元", "一千"], 2000: ["兩千", "二千"], 3000: ["三千"], 1500: ["一千五"]}
    return any(w in text for w in words.get(int(value), [])) if value and float(value).is_integer() else False


def check_claim(claim, text, price_then=None):
    """程式核對一筆抽取結果，回傳問題清單（空清單＝通過）。"""
    issues = []
    target, previous = claim.get("target_price"), claim.get("previous_target")
    # 「3，800」（全形逗號）、「３８００」（全形數字）先換成半形，才找得到數字
    digits = re.sub(r"(?<=\d)[，､](?=\d{3})", ",", text.translate(_FULLWIDTH_DIGITS))
    if target is not None and not any(form in digits for form in _number_forms(target)) \
            and not _chinese_number_hint(target, text):
        issues.append(f"目標價 {target:g} 沒有出現在原文裡")
    if previous is not None and not any(form in digits for form in _number_forms(previous)):
        issues.append(f"前次目標價 {previous:g} 沒有出現在原文裡")
    if target is not None and previous is not None and target == previous:
        issues.append("本次和前次目標價一樣，可能把同一個數字填了兩次")
    quote = claim.get("quote")
    if quote and quote not in text:
        issues.append("引用的句子不是原文一字不差的句子")
    broker = claim.get("broker")
    if broker and broker not in text:
        issues.append(f"券商「{broker}」沒有出現在原文裡")
    if claim.get("broker_named", True) and broker and normalize_broker(broker) not in BROKER_ALIASES:
        if any(name.lower() in str(broker).lower() for name in OTHER_BROKERS):
            issues.append(f"「{broker}」不在這次驗證的五家券商裡")
        else:
            issues.append(f"「{broker}」不在已知券商名單（如果是不具名外資，broker_named 應該是 false）")
    ticker = claim.get("ticker")
    if not ticker:
        guesses = [u for u in claim.get("uncertain") or [] if "推測股票" in str(u)]
        issues.append("沒有股票代號，原文可能沒寫股票名，要人確認" + ("（AI " + "；".join(guesses) + "）" if guesses else ""))
    if ticker and ticker in STOCK_NAMES and not (ticker in text or any(n in text for n in STOCK_NAMES[ticker])):
        issues.append(f"股票 {ticker} 的代號和名稱都沒有出現在原文裡")
    if claim.get("rating_text") and pd.isna(normalize_rating(claim["rating_text"])):
        issues.append(f"評等「{claim['rating_text']}」不認得，要人工確認是買進、中立還是賣出")
    if target is not None and price_then:
        ratio = target / price_then
        low, high = settings.TARGET_RATIO_RANGE
        if not low <= ratio <= high:
            issues.append(f"目標價是當時股價的 {ratio:.2f} 倍，可能是美元（ADR）或抽錯")
    if claim.get("target_currency") == "USD":
        issues.append("幣別是美元，不能直接和台股股價比")
    return issues


# ---------------------------------------------------------------
# 5. 抽取＋核對＋重抽
# ---------------------------------------------------------------
# 這幾種問題重讀原文也改不了（例如目標價本來就是美元），交給人確認，不請 AI 重抽
HUMAN_ONLY_MARKERS = ["沒有股票代號", "倍，可能是美元", "幣別是美元", "不認得", "不在已知券商名單", "不在這次驗證的五家"]


def _fixable(issues):
    """AI 重讀原文就有機會改正的問題。"""
    return [i for i in issues if not any(marker in i for marker in HUMAN_ONLY_MARKERS)]

def extract(text, ask=None, price_lookup=None, retries=None, method="ai", prompt_version=None,
            temperature=None, model=None):
    """抽取並核對。核對沒過就把問題告訴 AI，請它重抽（最多 retries 次）。

    price_lookup：函式 (ticker) → 當時股價，用來檢查目標價合不合理；不給就不檢查這一項。
    回傳 dict：claims（最後結果）、issues（每筆的問題）、first_claims／first_issues（第一次的結果，評測用）、attempts。
    """
    retries = settings.EXTRACTION_RETRIES if retries is None else retries

    def review(claims):
        return [check_claim(c, text, price_lookup(c.get("ticker")) if price_lookup and c.get("ticker") else None)
                for c in claims]

    if method == "rule" or (method == "ai" and settings.MODEL == "offline"):
        claims = [_clean(c) for c in rule_based_extract(text)]
        issues = review(claims)
        return {"claims": claims, "issues": issues, "first_claims": claims, "first_issues": issues,
                "attempts": 0, "method": "規則版"}

    claims, messages = ai_extract(text, ask, prompt_version=prompt_version, temperature=temperature, model=model)
    issues = review(claims)
    first_claims, first_issues, attempts = claims, issues, 1
    while any(_fixable(found) for found in issues) and attempts <= retries:
        listed = "\n".join(f"- 第 {n} 筆：{problem}" for n, found in enumerate(issues, 1) for problem in _fixable(found))
        claims, messages = ai_extract(text, ask, messages[2:] + [{"role": "user", "content": RETRY_PROMPT.format(issues=listed)}],
                                      prompt_version=prompt_version, temperature=temperature, model=model)
        issues = review(claims)
        attempts += 1
    return {"claims": claims, "issues": issues, "first_claims": first_claims, "first_issues": first_issues,
            "attempts": attempts, "method": "AI"}


# ---------------------------------------------------------------
# 5A. 分流：哪幾則要人看（改進循環用）
# ---------------------------------------------------------------
# 想法：同一則新聞 AI 跑兩次、再加上規則版和程式核對。大家都一樣、又沒有警告的，
# 先接受（每批抽查一成）；不一樣的才給人看。這樣人工會花在最可能錯的地方。
TRIAGE_LEVELS = ["一定要看", "建議看", "先接受"]
_TRIAGE_FIELDS = {"broker": "券商", "ticker": "股票", "rating_text": "評等", "target_price": "目標價", "previous_target": "前次目標價"}


def _main_claim(claims, broker=None):
    """一則新聞的主要那一筆：和指定券商（通常是標題第一家）同一家的；沒有就第一筆。"""
    if broker:
        same = [c for c in claims if normalize_broker(c.get("broker")) == normalize_broker(broker)]
        if same:
            return same[0]
    return claims[0] if claims else {}


def _key(claim, field):
    value = claim.get(field)
    if field == "broker":
        return normalize_broker(value) if value else None
    if field == "rating_text":
        rating = normalize_rating(value) if value else np.nan
        return None if pd.isna(rating) else rating
    if field in ("target_price", "previous_target"):
        number = pd.to_numeric(value, errors="coerce")
        return None if pd.isna(number) else float(number)
    return str(value).strip() if value else None


def triage(runs, rule_claims=None, issues=None, broker=None):
    """runs：AI 每一次的抽取結果（清單的清單）；rule_claims：規則版結果；issues：最後一次的核對問題。
    broker：標題第一家券商（可不給）。回傳 (等級, 理由清單)。"""
    reasons = []
    mains = [_main_claim(claims, broker) for claims in runs]
    if not mains or not mains[0]:
        return "一定要看", ["AI 沒有抽到任何一筆"]
    for field, label in _TRIAGE_FIELDS.items():
        values = {_key(m, field) for m in mains}
        if len(values) > 1:
            shown = "、".join(sorted(f"{v:g}" if isinstance(v, float) else str(v) for v in values))
            reasons.append(f"AI 幾次的{label}不一樣（{shown}）")
    last = runs[-1]
    if issues and last:
        main = _main_claim(last, broker)
        found = issues[last.index(main)] if main in last and last.index(main) < len(issues) else []
        if found:
            reasons.append("程式核對有警告：" + "；".join(found))
    if reasons:
        return "一定要看", reasons
    if rule_claims:
        rule_main = _main_claim(rule_claims, broker)
        rule_target, ai_target = _key(rule_main, "target_price"), _key(mains[0], "target_price")
        if rule_target is not None and rule_target != ai_target:
            shown = "AI 沒有抽到目標價" if ai_target is None else f"AI 是 {ai_target:g}"
            return "建議看", [f"規則版的目標價是 {rule_target:g}，{shown}"]
    return "先接受", []


def triage_table(details, levels):
    """評測用：每個分流等級有幾則、裡面 AI 錯了幾則。
    details：evaluate() 的明細（只看算分的）；levels：{編號: 等級}。"""
    scored = details[details["算不算分"] == "算"].copy()
    scored["分流"] = scored["編號"].map(levels)
    scored["整則全對"] = (scored[list(EVAL_FIELDS)] == "對").all(axis=1)
    rows = []
    for level in TRIAGE_LEVELS:
        part = scored[scored["分流"] == level]
        rows.append({"分流": level, "則數": len(part), "AI 錯的則數": int((~part["整則全對"]).sum())})
    table = pd.DataFrame(rows)
    table["佔算分則數"] = table["則數"] / max(len(scored), 1)
    return table


# ---------------------------------------------------------------
# 5B. 對照實驗：一次只改一個地方，看正確率變多少
# ---------------------------------------------------------------
# 每一組實驗只改一個地方（溫度、有沒有範例、哪個模型），其他都和「基準」一樣，
# 這樣正確率的差別才能說是那一個地方造成的。只看 AI 第一次的結果（不重抽），省額度也比較乾淨。
def run_variant(items, answers, prompt_version=None, temperature=None, model=None, only_scored=True,
                pause=2, max_errors=3, ask=None, label=""):
    """用同一份考卷跑一組設定。回傳 (結果 {編號: 抽取結果清單}, 狀態)。
    連續 max_errors 則出錯（例如今天的免費額度用完、模型下架）就停下這一組，狀態寫「沒跑完」。"""
    import time
    answers = answers.reset_index(drop=True)
    predictions, errors, done, last_error = {}, 0, 0, ""
    for position, item in enumerate(items):
        answer = answers.iloc[position] if position < len(answers) else pd.Series(dtype=object)
        if only_scored and not is_scored(answer):
            predictions[item["number"]] = []          # 不算分的照樣佔一格，編號才不會錯位
            continue
        try:
            claims, _ = ai_extract(item["text"], ask, prompt_version=prompt_version, temperature=temperature, model=model)
            errors, done = 0, done + 1
        except Exception as error:
            claims, errors, last_error = [], errors + 1, str(error)[:120]
            print(f"  {label} 第 {item['number']} 則出錯：{last_error}")
            if errors >= max_errors:
                return predictions, f"沒跑完（連續 {errors} 則出錯：{last_error}）"
        predictions[item["number"]] = claims
        if pause:
            time.sleep(pause)
    return predictions, f"跑完 {done} 則"


def all_correct_by_item(details):
    """每則算分的考卷，五欄是不是全對：{編號: True/False}。"""
    scored = details[details["算不算分"] == "算"]
    flags = (scored[list(EVAL_FIELDS)] == "對").all(axis=1)
    return dict(zip(scored["編號"], flags))


def experiment_table(details, base, changes=None, dates=None):
    """每組實驗一列：跑的日期、整則全對、目標價、評等的正確率，以及和基準比「修好幾則、弄壞幾則」。
    details：compare_methods 回傳的明細 {實驗名稱: 明細表}；base：基準那一組的名稱；
    dates：{實驗名稱: 跑的日期}（不同天跑的組別合在一起比時，看得出哪組是哪天跑的）。"""
    base_flags = all_correct_by_item(details[base])
    rows = []
    for name, table in details.items():
        flags = all_correct_by_item(table)
        total = len(flags)
        row = {"跑的日期": (dates or {}).get(name, ""), "實驗": name, "只改了什麼": (changes or {}).get(name, ""), "算分則數": total,
               "整則全對": sum(flags.values()) / total if total else np.nan}
        scored = table[table["算不算分"] == "算"]
        for label in ("目標價", "評等", "券商"):
            row[label] = (scored[label] == "對").mean() if total else np.nan
        if name != base:
            row["修好"] = sum(1 for n, ok in flags.items() if ok and not base_flags.get(n, False))
            row["弄壞"] = sum(1 for n, ok in flags.items() if not ok and base_flags.get(n, False))
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("修好", "弄壞"):
        if column in table:
            table[column] = table[column].map(lambda v: "" if pd.isna(v) else int(v))   # 則數是整數；基準那一列留空
    return table


def same_answers(first, second, answers):
    """兩組結果「主要那一筆」五個欄位都一樣的比例（只看算分的考卷）。用來看溫度高時每次答得一不一樣。"""
    answers = answers.reset_index(drop=True)
    same, total = 0, 0
    for position, number in enumerate(first):
        if position >= len(answers) or not is_scored(answers.iloc[position]) or number not in second:
            continue
        broker = answers.iloc[position].get("broker")
        a, b = _main_claim(first[number], broker), _main_claim(second[number], broker)
        fields = ["broker", "ticker", "rating_text", "target_price", "previous_target"]
        same += all(_key(a, f) == _key(b, f) for f in fields)
        total += 1
    return same / total if total else np.nan


def save_experiment_report(table, status, notes="", agreement=None, path=None):
    """存成 EXTRACTION_EXPERIMENTS.md。status：{實驗名稱: 設定與狀態}。"""
    from .target_price import _md_table
    path = path or settings.EXPERIMENT_REPORT_FILE
    percent = {"整則全對", "目標價", "評等", "券商"}
    parts = [f"# AI 抽取對照實驗\n\n產生時間：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n",
             "## 規則\n\n- 同一份考卷（練習卷），每組只改一個地方，其他和基準一樣；只看 AI 第一次的結果，不重抽。\n"
             "- 「修好／弄壞」：和基準比，這組多答對、多答錯的則數。\n"
             "- 這份考卷已經拿來改過指示，所以分數只能比「哪一組比較好」，不能當正式正確率；選出來的版本要用新考卷再考一次。\n",
             "## 結果\n\n" + _md_table(table, percent)]
    if agreement:
        parts.append("## 兩次答得一不一樣\n\n" + "\n".join(f"- {k}：{v:.0%}" for k, v in agreement.items() if pd.notna(v)))
    parts.append("## 每組的設定\n\n" + "\n".join(f"- {k}：{v}" for k, v in status.items()))
    if notes:
        parts.append("## 我的觀察\n\n" + notes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------
# 6. 轉成新聞表的格式
# ---------------------------------------------------------------
TABLE_COLUMNS = ["news_date", "broker", "ticker", "rating", "target_price", "previous_target", "headline", "url"]


def to_news_rows(claims, news_date, url="", headline=""):
    """抽取結果 → 新聞表（和 target_price_news.csv 一樣的欄位），給目標價工具用。"""
    rows = []
    for claim in claims:
        rows.append({
            "news_date": news_date, "broker": claim.get("broker"), "ticker": claim.get("ticker"),
            "rating": claim.get("rating_text"), "target_price": claim.get("target_price"),
            "previous_target": claim.get("previous_target"), "headline": headline or (claim.get("quote") or "")[:60],
            "url": url,
        })
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


# 確認表的欄位名稱。目標價分成「這次」和「同一家券商上一次」，看的人才知道舊的是誰的、多舊
TARGET_COLUMN = "本次目標價"
PREVIOUS_COLUMN = "該券商前次目標價"
CLAIM_COLUMNS = ["券商", "股票", "評等", TARGET_COLUMN, PREVIOUS_COLUMN, "幣別", "AI 不確定的地方", "程式核對"]


def broker_display(name):
    """表上只顯示券商名字：「高盛證券」→「高盛」、「元大投顧」→「元大」（和程式比對時用的名字一樣）。"""
    short = normalize_broker(name)
    return "" if pd.isna(short) else str(short)


def claims_table(result):
    """給介面顯示、讓使用者修改的表：一筆一列，最後一欄是程式核對的結果。"""
    rows = []
    for claim, problems in zip(result["claims"], result["issues"]):
        rows.append({
            "券商": broker_display(claim.get("broker")), "股票": claim.get("ticker") or "", "評等": claim.get("rating_text") or "",
            TARGET_COLUMN: claim.get("target_price"), PREVIOUS_COLUMN: claim.get("previous_target"),
            "幣別": claim.get("target_currency") or "", "AI 不確定的地方": "；".join(claim.get("uncertain") or []),
            "程式核對": "通過" if not problems else "；".join(problems),
        })
    return pd.DataFrame(rows, columns=CLAIM_COLUMNS)


def table_to_claims(table):
    """使用者在介面上改過的表 → 抽取結果（確認後用這份去算）。舊的欄位名稱（目標價、舊目標價）也讀得懂。"""
    claims = []
    for _, row in pd.DataFrame(table).iterrows():
        if not str(row.get("券商", "")).strip() and not str(row.get("股票", "")).strip():
            continue
        def number(value):
            try:
                return None if value in (None, "") or pd.isna(value) else float(str(value).replace(",", ""))
            except (TypeError, ValueError):
                return None
        target = row.get(TARGET_COLUMN, row.get("目標價"))
        previous = row.get(PREVIOUS_COLUMN, row.get("舊目標價"))
        claims.append({"broker": str(row.get("券商", "")).strip() or None, "ticker": str(row.get("股票", "")).strip() or None,
                       "rating_text": str(row.get("評等", "")).strip() or None, "target_price": number(target),
                       "previous_target": number(previous), "target_currency": str(row.get("幣別", "")) or "unknown",
                       "quote": None, "uncertain": []})
    return claims


# ---------------------------------------------------------------
# 7. 讀 news_raw.md、評測正確率
# ---------------------------------------------------------------
def parse_raw_markdown(text):
    """讀 news_raw.md：每則以「## 編號」開頭，裡面可以有「日期：」「網址：」兩行，其餘是原文。
    回傳 [{number, news_date, url, text}, ...]。"""
    # Word、Google 文件轉成 md 時，會把 # : . ~ _ & 這些符號前面加上反斜線（例如 \#\#1），先拿掉
    text = re.sub(r"\\([#:.~_&*\-\[\]()!<>=+|])", r"\1", text)
    # 「<!-- ... -->」是給人看的提示（例如 collect_news 產生的標題提示），不算原文
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Google 文件會把「日期：」和「網址：」接在同一行，先拆開
    text = re.sub(r"[ \t]+(網址|url)\s*[:：]", r"\n\1：", text, flags=re.IGNORECASE)
    items = []
    for block in re.split(r"(?m)^\s*##\s*", text)[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        number = lines[0].strip()
        date, url, body = None, "", []
        for line in lines[1:]:
            stripped = line.strip()
            label = re.match(r"^(日期|網址|內容|date|url|text)\s*[:：]\s*(.*)$", stripped, re.IGNORECASE)
            if label and label.group(1).lower() in ("日期", "date"):
                date = label.group(2).strip().replace("/", "-")
            elif label and label.group(1).lower() in ("網址", "url"):
                url = label.group(2).strip()
                link = re.match(r"^\[(.*?)\]\((.*?)\)", url)     # Google 文件會變成 [網址](網址)
                if link:
                    url = link.group(2)
            elif label:                                   # 「內容：」後面就是原文
                if label.group(2).strip():
                    body.append(label.group(2).strip())
            elif stripped:
                body.append(stripped)
        items.append({"number": number, "news_date": date, "url": url, "text": "\n".join(body)})
    return items


EXCLUDE_NOTE_WORDS = ["圖片", "不算"]


def _excluded(note):
    """標準答案的備註寫了「圖片」或「不算」，這則就不算進正確率。"""
    return any(word in str(note) for word in EXCLUDE_NOTE_WORDS)


def is_scored(answer):
    """這一列答案算不算分：人工盲填（不是 AI 預填）、而且備註沒寫「圖片」「不算」。和 evaluate() 的規則一樣。"""
    note = str(answer.get("note", "") if pd.notna(answer.get("note", np.nan)) else "")
    source = str(answer.get("answer_source", "") if pd.notna(answer.get("answer_source", np.nan)) else "")
    return "AI" not in source and not _excluded(note)


EVAL_FIELDS = {"券商": "broker", "股票": "ticker", "評等": "rating", "目標價": "target_price", "舊目標價": "previous_target"}


def _same(field, predicted, answer):
    if field == "broker":
        return normalize_broker(predicted) == normalize_broker(answer) if pd.notna(answer) else pd.isna(predicted) or not predicted
    if field == "rating":
        return normalize_rating(predicted) == normalize_rating(answer) if pd.notna(normalize_rating(answer)) else pd.isna(normalize_rating(predicted))
    if field in ("target_price", "previous_target"):
        a = pd.to_numeric(answer, errors="coerce")
        p = pd.to_numeric(predicted, errors="coerce")
        return (pd.isna(a) and pd.isna(p)) or (pd.notna(a) and pd.notna(p) and abs(a - p) < 1e-6)
    # 答案留空（例如原文沒寫股票名）會讀成 NaN，要當成空白，AI 也留空才算對
    blank = lambda value: "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()
    return blank(predicted) == blank(answer)


def evaluate(predictions, answers):
    """比對抽取結果和標準答案（使用者自己填的 target_price_news.csv，第 n 列對 news_raw.md 的 ## n）。

    predictions：{編號: 抽取結果清單}。一則新聞對一列答案；新聞裡有好幾家券商時，拿和答案同一家的那一筆比。
    回傳 (各欄位正確率表, 每則的明細表)。
    """
    answers = answers.reset_index(drop=True)
    details = []
    for position, (number, claims) in enumerate(predictions.items()):
        if position >= len(answers):
            break
        answer = answers.iloc[position]
        # 一則新聞有好幾家券商時，拿和答案同一家券商的那一筆比；找不到才用第一筆
        same_broker = [c for c in claims if normalize_broker(c.get("broker")) == normalize_broker(answer.get("broker"))]
        first = same_broker[0] if same_broker else (claims[0] if claims else {})
        predicted = {"broker": first.get("broker"), "ticker": first.get("ticker"), "rating": first.get("rating_text"),
                     "target_price": first.get("target_price"), "previous_target": first.get("previous_target")}
        currency = str(first.get("target_currency") or "").upper()
        if currency in ("USD", "US$", "美元", "美金"):
            # 標準答案只填台幣目標價（美元的留空），AI 有標出是美元就算它沒有給台幣目標價
            predicted["target_price"] = predicted["previous_target"] = None
        record = {"編號": number, "抽到幾筆": len(claims)}
        note = str(answer.get("note", "") if pd.notna(answer.get("note", np.nan)) else "")
        source = str(answer.get("answer_source", "") if pd.notna(answer.get("answer_source", np.nan)) else "")
        if "AI" in source:                       # AI 預填、人核對的答案不能拿來評 AI 自己
            record["算不算分"] = "不算（答案是 AI 預填）"
        else:
            record["算不算分"] = "不算（" + note + "）" if _excluded(note) else "算"
        for label, field in EVAL_FIELDS.items():
            record[label] = "對" if _same(field, predicted[field], answer.get(field)) else f"錯（抽到 {predicted[field]}，答案 {answer.get(field)}）"
        details.append(record)
    details = pd.DataFrame(details)
    # 備註寫「圖片」或「不算」的那幾則（例如目標價只在圖片裡），明細照列，但不算進正確率
    scored = details[details["算不算分"] == "算"] if not details.empty else details
    summary = []
    for label in EVAL_FIELDS:
        if scored.empty:
            break
        correct = int((scored[label] == "對").sum())
        summary.append({"欄位": label, "對": correct, "總數": len(scored), "正確率": correct / len(scored)})
    if not scored.empty:
        all_right = int((scored[list(EVAL_FIELDS)] == "對").all(axis=1).sum())
        summary.append({"欄位": "整則全對", "對": all_right, "總數": len(scored), "正確率": all_right / len(scored)})
    return pd.DataFrame(summary), details


def compare_methods(results_by_method, answers):
    """多種抽取方法一起比：{方法名稱: {編號: 抽取結果清單}} → 一張「方法 × 欄位」正確率表＋每種方法的明細。"""
    rows, all_details = [], {}
    for method, predictions in results_by_method.items():
        summary, details = evaluate(predictions, answers)
        all_details[method] = details
        row = {"方法": method}
        for _, item in summary.iterrows():
            row[item["欄位"]] = item["正確率"]
        rows.append(row)
    return pd.DataFrame(rows), all_details


def save_eval_report(comparison, details, notes="", path=None, triage=None):
    """存成 EXTRACTION_REPORT.md（之後放進知識庫，AI 就能引用自己的正確率）。"""
    from .target_price import _md_table
    path = path or settings.EXTRACTION_REPORT_FILE
    percent = set(comparison.columns) - {"方法"}
    parts = [f"# AI 抽取正確率報告\n\n產生時間：{pd.Timestamp.now():%Y-%m-%d %H:%M}\n模型：{settings.MODEL}，溫度 {settings.EXTRACTION_TEMPERATURE}，抽取指示 {getattr(settings, 'PROMPT_VERSION', 'v1')}\n",
             "## 規則\n\n- 標準答案：使用者自己填的 target_price_news.csv，第 n 列對 news_raw.md 的 ## n。\n"
             "- 標準答案備註寫「圖片」或「不算」的（例如目標價只出現在圖片裡），明細照列，不算進正確率。\n"
             "- 答案來源是「AI 預填」（AI 先填、人核對）的，不算進正確率；只用人工盲填的答案評 AI。\n"
             "- 每則新聞取 AI 抽到的、和答案同一家券商的那一筆比對（找不到才用第一筆）。目標價和舊目標價要完全一樣才算對；券商和評等先統一名稱再比。\n"
             "- 股票代號：AI 沒寫代號時，程式用原文的股票名稱補上（固定對照，不靠 AI）。目標價是美元等外幣的，當作沒有台幣目標價。\n"
             "- 三種方法：規則版（不用 AI）、AI 第一次（沒有核對）、AI＋程式核對＋重抽（Reflection）。\n",
             "## 各欄位正確率\n\n" + _md_table(comparison, percent)]
    if triage is not None:
        parts.append("## 分流：哪幾則要人看\n\n同一則新聞 AI 跑兩次以上，加上規則版和程式核對。「一定要看」＝AI 幾次不一樣或核對有警告；"
                     "「建議看」＝只有規則版的目標價不一樣；「先接受」＝都一樣。好的分流是：錯的都落在要看的那兩格，先接受的幾乎沒有錯。\n\n"
                     + _md_table(triage, {"佔算分則數"}))
    for method, table in details.items():
        parts.append(f"## 明細：{method}\n\n" + _md_table(table))
    if notes:
        parts.append("## 觀察\n\n" + notes)
    parts.append("## 限制\n\n- 新聞只有使用者收集的幾十則，正確率的誤差很大。\n- 標準答案是一個人填的，本身也可能有錯。\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(parts), encoding="utf-8")
    return path
