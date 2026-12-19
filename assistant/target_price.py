"""目標價新聞工具（第 2 版：只呈現事實，不放策略和檢定）。

回答的問題：
1. 新聞哪一天出來、券商說多少、後來股價怎麼走？
2. 如果新聞隔天跟著買，到今天的報酬多少、離目標價還差多遠、碰到目標價了沒？
3. 同一天改買 0050、黃金、白銀、原油或別檔股票，會怎樣？

所有新聞用同一種算法（見第 4 節 METHOD_NOTES），沒有我自己設計的進出場規則，也沒有 t 檢定。
第 1 版的策略、t 檢定和測試登記簿已移出公開的 repo。
圖在 charts.py。數字都由這個檔案算，AI 只負責解釋。

目錄
1. 名稱整理：券商別名、評等用詞
2. 讀新聞表
3. 下載股價（yfinance）
4. 每則新聞後來怎麼了：進場價、到今天的報酬、碰到目標價了沒、篩選器、依券商整理
5. 同一天買別的東西：1 元變成多少
6. 報告和表格顯示
"""
import re

import numpy as np
import pandas as pd

from . import settings


# ---------------------------------------------------------------
# 1. 名稱整理
# ---------------------------------------------------------------
# 同一家券商在新聞裡有好幾種叫法，統一成一個名字
BROKER_ALIASES = {
    "摩根士丹利": ["大摩", "摩根士丹利", "morgan stanley", "ms"],
    "摩根大通": ["小摩", "摩根大通", "摩通", "jpmorgan", "jp morgan", "jpm", "摩根大通證券"],
    "高盛": ["高盛", "goldman", "goldman sachs"],
    "美銀": ["美銀", "美國銀行", "美林", "美銀證券", "bofa", "bank of america", "merrill", "merrill lynch"],
    "花旗": ["花旗", "花旗環球", "citi", "citigroup"],
}

# 新聞常出現、但不在這次驗證範圍的券商。認得它們，AI 抽到時就不會被當成「不認得的名字」
OTHER_BROKERS = ["瑞銀", "麥格理", "野村", "里昂", "凱基", "元大", "富邦", "國泰", "群益", "永豐", "統一",
                 "滙豐", "匯豐", "巴克萊", "德意志", "瑞信", "大和", "美系外資", "日系外資", "Aletheia",
                 "Aletheia Capital", "Bernstein", "UBS", "Macquarie", "Nomura", "CLSA", "HSBC"]

# 圖上用英文（Colab 的圖預設沒有中文字型，中文會變成方塊）
BROKER_ENGLISH = {
    "摩根士丹利": "Morgan Stanley", "摩根大通": "JPMorgan", "高盛": "Goldman Sachs",
    "美銀": "BofA", "花旗": "Citi",
}

# 圖和表上顯示的股票名稱（沒列到的只顯示代號）
STOCK_NAMES = {"2330": "台積電", "2317": "鴻海", "2454": "聯發科", "0050": "元大台灣50"}


def stock_label(ticker):
    """2330 → 「2330 台積電」；黃金這類比較對象照原樣。"""
    name = STOCK_NAMES.get(str(ticker))
    return f"{ticker} {name}" if name else str(ticker)


# 各家評等用詞不一樣，統一成三種：買進、中立、賣出
RATING_WORDS = {
    "買進": ["買進", "買入", "加碼", "優於大盤", "增持", "跑贏大盤", "強力買進",
             "buy", "overweight", "outperform", "strong buy"],
    "中立": ["中立", "中性", "持有", "持平", "同步大盤", "neutral", "hold",
             "equal-weight", "equal weight", "market perform", "in-line"],
    "賣出": ["賣出", "減碼", "劣於大盤", "減持", "落後大盤",
             "sell", "underweight", "underperform"],
}

_BROKER_LOOKUP = {alias.lower(): name for name, aliases in BROKER_ALIASES.items() for alias in aliases}
_RATING_LOOKUP = {word.lower(): rating for rating, words in RATING_WORDS.items() for word in words}


_BROKER_SUFFIXES = ["證券投資顧問", "證券公司", "證券", "投顧", "集團", "銀行", "公司"]


def normalize_broker(name):
    """「大摩」「Morgan Stanley」「摩根士丹利證券」都變成「摩根士丹利」；不認得的照原樣保留。"""
    if pd.isna(name) or not str(name).strip():
        return np.nan
    text = str(name).strip()
    if text.lower() in _BROKER_LOOKUP:
        return _BROKER_LOOKUP[text.lower()]
    shorter = text
    for suffix in _BROKER_SUFFIXES:          # 去掉「證券」「投顧」這類後綴再找一次
        if shorter.endswith(suffix):
            shorter = shorter[: -len(suffix)].strip()
    if shorter.lower() in _BROKER_LOOKUP:
        return _BROKER_LOOKUP[shorter.lower()]
    for alias, broker in _BROKER_LOOKUP.items():   # 「美系外資摩根士丹利」這種：名稱裡包含已知的中文別名
        if not alias.isascii() and len(alias) >= 2 and alias in text:
            return broker
    return shorter or text      # 不認得的：去掉「投顧」「證券」後綴的名字（「元大投顧」→「元大」）


def normalize_rating(word):
    """「優於大盤」「overweight」都變成「買進」；不認得或空白回傳 NaN。"""
    if pd.isna(word) or not str(word).strip():
        return np.nan
    text = str(word).strip().lower()
    if text in _RATING_LOOKUP:
        return _RATING_LOOKUP[text]
    # 「加碼(Overweight)」：去掉括號裡的英文；「首選股, 增持」：拆開，用第一個認得的
    text = re.sub(r"[（(].*?[)）]", "", text).strip()
    for part in re.split(r"[,，、/／]", text):
        if part.strip() in _RATING_LOOKUP:
            return _RATING_LOOKUP[part.strip()]
    # 「買進評等」「首選買進」「維持買入評級」：去掉前後的修飾字再查一次
    text = re.sub(r"(評等|評級|建議)$", "", text)
    text = re.sub(r"^(維持|重申|首選|調升至|調降至|升至|降至|給予|予)", "", text)
    return _RATING_LOOKUP.get(text.strip(), np.nan)


def english_label(broker):
    return BROKER_ENGLISH.get(broker, broker)


# ---------------------------------------------------------------
# 2. 讀新聞表
# ---------------------------------------------------------------
REQUIRED_COLUMNS = ["news_date", "broker", "ticker", "rating", "target_price"]
OPTIONAL_COLUMNS = ["previous_target", "headline", "url", "note", "answer_source"]


# Excel 存 csv 常用 Big5（cp950），Google 試算表下載是 UTF-8；依序試，哪一種讀得通就用哪一種
CSV_ENCODINGS = ["utf-8-sig", "cp950", "big5", "utf-16"]


def read_csv_any(source, **options):
    """讀 csv，自動試幾種中文常見的編碼。全部都失敗才報錯。"""
    if hasattr(source, "read_bytes") or (isinstance(source, str) and not source.startswith("http")):
        from pathlib import Path
        if Path(source).read_bytes()[:2] == b"PK":     # zip、xlsx、Numbers 檔都是 PK 開頭
            raise ValueError(f"{source} 不是 csv（看起來是 zip、Excel 或 Numbers 檔）。請上傳 csv，或用 Google 試算表下載成 csv")
    last_error = None
    for encoding in CSV_ENCODINGS:
        try:
            return pd.read_csv(source, encoding=encoding, **options)
        except (UnicodeDecodeError, UnicodeError) as error:
            last_error = error
    raise ValueError(f"讀不懂 {source} 的編碼（試過 {CSV_ENCODINGS}）。請用 Google 試算表打開，再下載成 csv") from last_error


def load_news(source=None):
    """讀新聞表（csv 檔或 Google 試算表的 csv 網址），整理名稱、去掉重複，回傳 DataFrame。"""
    source = source or settings.NEWS_TABLE_FILE
    news = read_csv_any(source, dtype={"ticker": str})
    news.columns = [str(c).strip() for c in news.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in news.columns]
    if missing:
        raise ValueError(f"新聞表少了這幾欄：{missing}。第一列要是 {REQUIRED_COLUMNS + OPTIONAL_COLUMNS}")
    for column in OPTIONAL_COLUMNS:
        if column not in news.columns:
            news[column] = np.nan

    raw_rating = news["rating"].copy()
    news["news_date"] = _parse_dates(news["news_date"])
    news["broker"] = news["broker"].map(normalize_broker)
    news["ticker"] = news["ticker"].fillna("").astype(str).str.strip().str.upper()
    news["rating"] = news["rating"].map(normalize_rating)
    news["target_price"] = pd.to_numeric(news["target_price"], errors="coerce")
    news["previous_target"] = pd.to_numeric(news["previous_target"], errors="coerce")

    unknown = sorted({str(w) for w, r in zip(raw_rating, news["rating"]) if pd.notna(w) and str(w).strip() and pd.isna(r)})
    if unknown:
        print(f"（提醒）這些評等用詞不認得，當作沒填：{unknown}。可以加到 RATING_WORDS")

    bad = news["news_date"].isna() | news["broker"].isna() | (news["ticker"] == "")
    if bad.any():
        print(f"（提醒）{int(bad.sum())} 列缺日期、券商或股票代號，先跳過")
    news = news[~bad].sort_values(["news_date", "broker", "ticker"]).reset_index(drop=True)

    before = len(news)
    news = _drop_repeats(news, settings.DEDUP_DAYS)
    if len(news) < before:
        print(f"同一則消息被好幾家媒體報導：去掉 {before - len(news)} 列重複，只留最早那一則")
    return news


def _parse_dates(values):
    """日期可以混用 2025-03-05 和 2025/3/5。pandas 預設只照第一列的格式讀，其他格式會變成空白，所以逐列判斷。"""
    text = values.astype(str).str.strip().str.replace("/", "-", regex=False).str.replace(".", "-", regex=False)
    try:
        return pd.to_datetime(text, errors="coerce", format="mixed")
    except (TypeError, ValueError):   # 舊版 pandas 沒有 format="mixed"
        return text.map(lambda v: pd.to_datetime(v, errors="coerce"))


def _drop_repeats(news, days):
    """同券商、同股票、同評等、同目標價，在 days 天內又出現，只留最早那一則。"""
    keep, last_seen = [], {}
    for index, row in news.iterrows():
        key = (row["broker"], row["ticker"], row["rating"], row["target_price"])
        previous = last_seen.get(key)
        if previous is not None and (row["news_date"] - previous).days <= days:
            continue
        last_seen[key] = row["news_date"]
        keep.append(index)
    return news.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------
# 3. 下載股價
# ---------------------------------------------------------------
def yahoo_symbol(ticker):
    """台股代號加 .TW（2330 → 2330.TW）；已經有 . = ^ 的（GC=F、6488.TWO）照原樣。"""
    text = str(ticker).strip().upper()
    if any(mark in text for mark in ".=^"):
        return text
    return f"{text}.TW" if text[:4].isdigit() else text


def _download_one(symbol, start):
    import yfinance as yf
    try:
        raw = yf.download(symbol, start=start, auto_adjust=False, progress=False, multi_level_index=False)
    except TypeError:   # 舊版 yfinance 沒有 multi_level_index
        raw = yf.download(symbol, start=start, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw


def price_table(raw):
    """把 yfinance 的表整理成固定欄位。
    close 沒有還原除權息（判斷有沒有碰到目標價用）；adj_ 開頭的有還原（算報酬用）。"""
    table = pd.DataFrame({
        "open": raw["Open"], "high": raw["High"], "low": raw["Low"], "close": raw["Close"],
        "adj_close": raw["Adj Close"] if "Adj Close" in raw else raw["Close"],
    }).astype(float)
    table.index = pd.to_datetime(table.index)
    if table.index.tz is not None:
        table.index = table.index.tz_localize(None)
    table.index = table.index.normalize()
    table = table[table["close"] > 0].dropna(subset=["close", "adj_close"])
    table = table[~table.index.duplicated(keep="last")].sort_index()
    # Yahoo 的台股偶爾開盤價是 0 或空白，這時候用收盤價代替
    for column in ["open", "high", "low"]:
        bad = table[column].isna() | (table[column] <= 0)
        table.loc[bad, column] = table.loc[bad, "close"]
    factor = table["adj_close"] / table["close"]
    table["adj_open"] = table["open"] * factor
    return table


def to_twd(table, fx_table):
    """美元報價換成台幣：每天的價格乘上當天（或前一天）的匯率。"""
    rate = fx_table["close"].reindex(table.index, method="ffill")
    converted = table.copy()
    for column in ["open", "high", "low", "close", "adj_close", "adj_open"]:
        converted[column] = table[column] * rate
    return converted.dropna(subset=["close"])


def download_prices(tickers, start=None, compare_assets=None):
    """下載股價，回傳 {名稱: 價格表}。

    tickers：新聞表裡的股票代號，例如 ["2330"]；0050 會自動加上。
    compare_assets：{中文名: Yahoo 代號}，預設用 settings.COMPARE_ASSETS（黃金、白銀、原油），會換成台幣。
    """
    start = start or settings.TARGET_START
    compare_assets = settings.COMPARE_ASSETS if compare_assets is None else compare_assets
    prices = {}
    for ticker in dict.fromkeys(list(tickers) + [settings.BENCHMARK]):
        symbol = yahoo_symbol(ticker)
        raw = _download_one(symbol, start)
        if raw is None and symbol.endswith(".TW"):
            raw = _download_one(symbol + "O", start)   # 上櫃股票是 .TWO
        if raw is None:
            print(f"（提醒）下載不到 {ticker}，先跳過")
            continue
        prices[str(ticker)] = price_table(raw)

    if compare_assets:
        fx_raw = _download_one(settings.USD_TWD, start)
        fx = price_table(fx_raw) if fx_raw is not None else None
        for name, symbol in compare_assets.items():
            raw = _download_one(symbol, start)
            if raw is None:
                print(f"（提醒）下載不到 {name}（{symbol}），先跳過")
                continue
            table = price_table(raw)
            prices[name] = to_twd(table, fx) if fx is not None else table
        if fx is None:
            print("（提醒）下載不到美元匯率，黃金、白銀、原油維持美元報價")

    for name, table in prices.items():
        print(f"{name}：{table.index[0].date()} ～ {table.index[-1].date()}，{len(table)} 天")
    return prices




def save_prices(prices, folder=None):
    """把下載的股價存成 csv（一樣東西一個檔），方便備份或傳給別人核對。
    這是 Yahoo 的公開報價，不是我自己的資料庫；不要放進公開的 GitHub。"""
    folder = folder or settings.PRICE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in prices.items():
        table.to_csv(folder / f"{name}.csv", index_label="date", encoding="utf-8-sig")
    print(f"股價存到 {folder}，共 {len(prices)} 個檔")
    return folder


def load_prices(folder=None):
    """讀 save_prices() 存的 csv（沒有網路時用）。"""
    folder = folder or settings.PRICE_FOLDER
    prices = {}
    for path in sorted(folder.glob("*.csv")):
        table = pd.read_csv(path, index_col="date", parse_dates=["date"], encoding="utf-8-sig")
        prices[path.stem] = table.astype(float)
    return prices


# ---------------------------------------------------------------
# 4. 每則新聞後來怎麼了
# ---------------------------------------------------------------
# 固定算法（所有新聞都一樣，畫面上也會寫出來）：
#   進場：新聞隔一個交易日的開盤價（新聞沒有寫幾點，所以一律隔天開盤）
#   報酬：用還原價算，股息有算進去；沒有扣手續費和證交稅
#   碰到目標價：新聞日之後，收盤價（沒有還原）碰到目標價的第一天
#   目標價低於當時股價（看跌）時，收盤價跌到目標價以下才算碰到
METHOD_NOTES = [
    "進場價：新聞隔一個交易日的開盤價（新聞沒有寫幾點，所以一律隔天開盤）。",
    "到今天的報酬：用還原價算，股息有算進去；沒有扣手續費和證交稅。",
    "碰到目標價：新聞日之後，收盤價（沒有還原）第一次碰到目標價的那一天。目標價比新聞當天股價低的（方向寫「看跌」），跌到目標價才算碰到。",
    "一年內碰到：新聞日之後 365 天內有沒有碰到；新聞還沒滿 365 天、也還沒碰到的寫「未滿一年」。「滿一年」只看新聞日到今天有沒有超過 365 天。",
    "同一天買別的：同一天開盤買 0050（或黃金、白銀、原油、別檔股票），到同一天為止的報酬。黃金、白銀、原油換成台幣。",
]


# 新聞沒寫評等時顯示的字（篩選器也用這個字）
NO_RATING = "沒寫"
RATING_CHOICES = ["買進", "中立", "賣出", NO_RATING]


def _last_on_or_before(dates, day):
    """dates 裡最後一個 <= day 的位置（沒有就回傳 -1）。"""
    return int(dates.searchsorted(pd.Timestamp(day), side="right")) - 1


def _first_after(dates, day):
    """dates 裡第一個 > day 的位置（新聞可能是收盤後才出來，所以用隔天）。"""
    return int(dates.searchsorted(pd.Timestamp(day), side="right"))


def _first_on_or_after(dates, day):
    """dates 裡第一個 >= day 的位置。"""
    return int(dates.searchsorted(pd.Timestamp(day), side="left"))


def _return_between(table, start_day, end_day):
    """從 start_day（或之後第一個交易日）開盤買，到 end_day（或之前最後一個交易日）收盤，用還原價。"""
    if table is None or start_day is None:
        return np.nan
    start = _first_on_or_after(table.index, start_day)
    end = _last_on_or_before(table.index, end_day)
    if start >= len(table) or end < start:
        return np.nan
    return table["adj_close"].iloc[end] / table["adj_open"].iloc[start] - 1


def news_outcomes(news, prices, compare=None, as_of=None):
    """每則有目標價的新聞一列：進場價、現在價格、到今天的報酬、離目標價多遠、碰到了沒、同一天買別的。

    compare：要比較的對象名稱（prices 裡的 key），預設只有 0050。
    as_of：算到哪一天，預設是股價的最後一天（「今天」）。
    """
    compare = [settings.BENCHMARK] if compare is None else list(compare)
    window = pd.Timedelta(days=settings.HIT_WINDOW_DAYS)
    rows = []
    for row in news.itertuples(index=False):
        table = prices.get(row.ticker)
        if table is None or pd.isna(row.target_price):
            continue
        if as_of is not None:
            table = table.loc[:pd.Timestamp(as_of)]
        dates = table.index
        base_pos = _last_on_or_before(dates, row.news_date)
        if base_pos < 0 or len(table) == 0:
            continue
        base = table["close"].iloc[base_pos]
        now_day, now_price = dates[-1], table["close"].iloc[-1]
        entry_pos = _first_after(dates, row.news_date)
        has_entry = entry_pos < len(table)
        entry_day = dates[entry_pos] if has_entry else None

        upward = row.target_price >= base
        after = table.loc[dates > row.news_date, "close"]
        reached = (after >= row.target_price) if upward else (after <= row.target_price)
        hit_day = reached.idxmax() if reached.any() else None
        matured = now_day >= row.news_date + window
        if hit_day is not None and hit_day - row.news_date <= window:
            within_year = "是"
        elif matured:
            within_year = "否"
        else:
            within_year = "未滿一年"

        record = {
            "新聞日期": row.news_date.date(), "券商": row.broker, "股票": row.ticker,
            "評等": row.rating if isinstance(row.rating, str) else NO_RATING,
            "目標價": row.target_price,
            "前次目標價": row.previous_target if pd.notna(row.previous_target) else np.nan,
            "新聞當天收盤": round(float(base), 2),
            "方向": "看漲" if upward else "看跌",
            "進場日": entry_day.date() if has_entry else None,
            "進場價": round(float(table["open"].iloc[entry_pos]), 2) if has_entry else np.nan,
            "現在日期": now_day.date(), "現在價格": round(float(now_price), 2),
            "到今天報酬": _return_between(table, entry_day, now_day) if has_entry else np.nan,
            "離目標價": row.target_price / now_price - 1,
            "碰到目標價": "是" if hit_day is not None else "還沒",
            "碰到日期": hit_day.date() if hit_day is not None else None,
            "花幾天": (hit_day - row.news_date).days if hit_day is not None else np.nan,
            "一年內碰到": within_year,
            "滿一年": "是" if matured else "否",
        }
        for name in compare:
            other = prices.get(name)
            value = _return_between(other, entry_day, now_day) if has_entry and other is not None else np.nan
            # 台股（像 0050）和這檔股票同一個交易所，應該有同一天的股價。Yahoo 偶爾晚一天更新，
            # 這時候不要偷偷算到前一天（兩邊算到不同天就不公平），改成「沒有資料」
            if pd.notna(value) and str(name)[:4].isdigit() and other.index[-1] < now_day:
                value = np.nan
            record[f"同一天買{name}"] = value
            record[f"比{name}多"] = record["到今天報酬"] - value if pd.notna(value) else np.nan
        record["標題"] = row.headline if isinstance(row.headline, str) else ""
        record["網址"] = row.url if isinstance(row.url, str) else ""
        rows.append(record)
    return pd.DataFrame(rows)


def filter_news(news, tickers=None, brokers=None, start=None, end=None, ratings=None):
    """篩選器：股票、券商（可以多選）、新聞日期範圍、評等。沒選的條件就不篩。"""
    keep = pd.Series(True, index=news.index)
    if tickers:
        keep &= news["ticker"].isin([str(t) for t in tickers])
    if brokers:
        keep &= news["broker"].isin(brokers)
    if start:
        keep &= news["news_date"] >= pd.Timestamp(start)
    if end:
        keep &= news["news_date"] <= pd.Timestamp(end)
    if ratings:
        keep &= news["rating"].fillna(NO_RATING).isin(ratings)
    return news[keep].reset_index(drop=True)


def outcome_summary(outcomes, by="券商", compare=None):
    """依券商（或股票）整理：幾則、滿一年的有幾則在一年內碰到、到今天平均報酬、同一天買 0050 平均報酬。
    只是把上面那張表加總，沒有檢定。"""
    if outcomes is None or outcomes.empty:
        return pd.DataFrame()
    compare = [settings.BENCHMARK] if compare is None else list(compare)
    rows = []
    for name, group in outcomes.groupby(by, sort=False):
        matured = group[group["滿一年"] == "是"]
        young = group[group["滿一年"] == "否"]
        record = {
            by: name, "則數": len(group),
            "滿一年": len(matured), "一年內碰到": int((matured["一年內碰到"] == "是").sum()),
            "未滿一年": len(young), "未滿一年已碰到": int((young["碰到目標價"] == "是").sum()),
            "到今天碰到": int((group["碰到目標價"] == "是").sum()),
            "平均到今天報酬": group["到今天報酬"].mean(),
        }
        for asset in compare:
            column = f"同一天買{asset}"
            if column in group:
                record[f"平均同一天買{asset}"] = group[column].mean()
                record[f"幾則贏{asset}"] = int((group[f"比{asset}多"] > 0).sum())
        rows.append(record)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# 5. 同一天買別的東西：1 元變成多少
# ---------------------------------------------------------------
def growth_from(prices, entry_day, names, end_day=None):
    """從 entry_day 開盤買進，每樣東西每天變成多少（1 元起算，用還原價）。

    回傳 DataFrame：列是日期（第一樣東西的交易日），欄是名稱。
    黃金這類不同交易日曆的，用前一個交易日的價格補上。
    """
    names = [n for n in dict.fromkeys(names) if n in prices]
    if not names:
        return pd.DataFrame()
    calendar = prices[names[0]].index
    calendar = calendar[calendar >= pd.Timestamp(entry_day)]
    if end_day is not None:
        calendar = calendar[calendar <= pd.Timestamp(end_day)]
    columns = {}
    for name in names:
        table = prices[name]
        start = _first_on_or_after(table.index, entry_day)
        if start >= len(table):
            continue
        value = table["adj_close"].iloc[start:] / table["adj_open"].iloc[start]
        columns[name] = value.reindex(calendar.union(value.index)).ffill().reindex(calendar)
    return pd.DataFrame(columns)


def target_level(outcome_row):
    """目標價換成「1 元變成多少」：目標價 ÷ 進場價（都沒有還原）。"""
    entry = outcome_row.get("進場價")
    return outcome_row["目標價"] / entry if entry and pd.notna(entry) else np.nan


# ---------------------------------------------------------------
# 6. 報告和表格顯示
# ---------------------------------------------------------------
def _md_table(table, percent=(), digits=2):
    """DataFrame 轉成 md 表格（不用另外裝 tabulate）。"""
    if table is None or table.empty:
        return "（沒有資料）"
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    for _, row in table.iterrows():
        cells = []
        for column, value in row.items():
            if isinstance(value, (float, np.floating)):
                if pd.isna(value):
                    cells.append("")
                elif column in percent:
                    cells.append(f"{value:.1%}")
                else:
                    cells.append(f"{value:.{digits}f}")
            elif value is None:
                cells.append("")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _is_percent(column):
    return (column in {"到今天報酬", "離目標價", "平均到今天報酬", "碰到比例"}
            or str(column).startswith(("同一天買", "比", "平均同一天買")))


REPORT_COLUMNS = ["新聞日期", "券商", "評等", "目標價", "方向", "進場價", "現在價格", "到今天報酬", "離目標價",
                  "碰到日期", "花幾天", "一年內碰到", "滿一年"]


def save_report(news, outcomes, summary, path=None):
    """存成 TARGET_PRICE_REPORT.md：之後放進知識庫，AI 就能引用這些數字。只有事實，沒有策略和檢定。"""
    path = path or settings.TARGET_REPORT_FILE
    first, last = news["news_date"].min().date(), news["news_date"].max().date()
    as_of = outcomes["現在日期"].max() if len(outcomes) else ""
    compare_columns = [c for c in outcomes.columns if str(c).startswith(("同一天買", "比"))]
    detail = outcomes[[c for c in REPORT_COLUMNS + compare_columns if c in outcomes.columns]] if len(outcomes) else outcomes
    old = outcomes[outcomes["滿一年"] == "是"] if len(outcomes) else outcomes
    matured = len(old)
    hit = int((old["一年內碰到"] == "是").sum()) if len(old) else 0
    notes = "\n".join(f"- {line}" for line in METHOD_NOTES)
    text = f"""# 目標價新聞後來怎麼了

產生時間：{pd.Timestamp.now():%Y-%m-%d %H:%M}
股價算到：{as_of}（「到今天的報酬」會隨著哪一天看而改變）
新聞：{len(news)} 則，{first} ～ {last}，券商 {news['broker'].nunique()} 家，股票 {news['ticker'].nunique()} 檔
已滿一年的有 {matured} 則，其中 {hit} 則在一年內碰到目標價。

## 算法（所有新聞都一樣）

{notes}

## 1. 依券商整理

{_md_table(summary, [c for c in summary.columns if _is_percent(c)])}

## 2. 每一則

{_md_table(detail, [c for c in detail.columns if _is_percent(c)])}

## 限制

- 新聞日通常比券商把報告給客戶的日子晚，所以「隔天開盤進場」是一般讀者看到新聞以後最早能買的時間。
- 報酬沒有扣手續費和證交稅。
- 只收得到有上新聞的報告。
- 這段期間的走勢只代表這段期間，樣本少時不要推論到以後。
- 非投資建議。
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def styled(table):
    """在筆記本裡顯示：百分比欄位顯示成 %，其他數字留兩位小數，網址可以點。"""
    formats = {}
    for column in table.columns:
        if _is_percent(column):
            formats[column] = "{:+.1%}"
        elif column == "花幾天":
            formats[column] = "{:.0f}"
        elif pd.api.types.is_float_dtype(table[column]):
            formats[column] = "{:,.2f}"
    if "網址" in table.columns:
        formats["網址"] = lambda url: f'<a href="{url}" target="_blank">原文</a>' if url else ""
    return table.style.format(formats, na_rep="")
