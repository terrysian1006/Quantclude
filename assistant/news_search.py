"""收集目標價新聞的候選清單（collect_news.ipynb 用）。

程式只負責「找」：用 Google 新聞的 RSS 分段搜尋，整理成一張候選清單（日期、標題、媒體、網址）。
「答」要人來：標準答案（券商、評等、目標價）一定由人讀原文後自己填，
不讓程式或 AI 先填，否則評測會偏向 AI（人會被先看到的答案影響）。

只存標題和網址，不自動下載新聞全文（著作權）。

目錄
1. 搜尋條件
2. 下載與解析 RSS
3. 整理：去重複、合併同一份報告、標出已經收過的
4. 建議挑哪幾則
5. 產生填寫用的檔案、填完後合併
"""
import email.utils
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import settings
from .extraction import STOCK_NAMES, parse_raw_markdown
from .target_price import BROKER_ALIASES, normalize_broker, read_csv_any


# ---------------------------------------------------------------
# 1. 搜尋條件
# ---------------------------------------------------------------
RSS_ADDRESS = "https://news.google.com/rss/search?q={query}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"

# Google 新聞 RSS 一次最多回傳約 100 則；到 100 則代表可能被截斷，要把期間切短
RSS_LIMIT = 100


def periods(start_year=None, end=None, months=None):
    """把搜尋期間切成一段一段（預設半年一段），回傳 [(開始日, 結束日), ...]。"""
    start = pd.Timestamp(f"{start_year or settings.SEARCH_START_YEAR}-01-01")
    end = pd.Timestamp(end) if end else pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    step = pd.DateOffset(months=months or settings.SEARCH_MONTHS)
    result = []
    while start < end:
        stop = min(start + step, end)
        result.append((start.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        start = stop
    return result


def build_query(name, stock, start, end):
    """例如「大摩 台積電 目標價 after:2021-01-01 before:2021-07-01」。"""
    return f"{name} {stock} 目標價 after:{start} before:{end}"


def rss_url(query):
    return RSS_ADDRESS.format(query=urllib.parse.quote(query))


# ---------------------------------------------------------------
# 2. 下載與解析 RSS
# ---------------------------------------------------------------
def fetch(url, get=None):
    """下載一個 RSS 網址，回傳文字。get 可以換成假的下載函式（測試用）。"""
    if get is None:
        import requests
        get = requests.get
    response = get(url, headers={"User-Agent": settings.USER_AGENT}, timeout=20)
    response.raise_for_status()
    return response.text


def parse_rss(xml_text):
    """把 RSS 文字變成 [{news_date, title, source, link}, ...]。日期換成台灣時間。"""
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        source = (item.findtext("source") or "").strip()
        # 標題後面通常會接「 - 媒體名稱」，拿掉
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        published = item.findtext("pubDate")
        news_date = pd.NaT
        if published:
            try:
                moment = email.utils.parsedate_to_datetime(published)
                news_date = pd.Timestamp(moment).tz_convert("Asia/Taipei").tz_localize(None).normalize()
            except (TypeError, ValueError):
                pass
        items.append({"news_date": news_date, "title": title, "source": source,
                      "link": (item.findtext("link") or "").strip()})
    return items


def search(brokers=None, stock=None, start_year=None, end=None, months=None, pause=None, get=None):
    """每家券商 × 每個叫法 × 每一段期間搜一次。

    回傳 (raw, log)：
      raw：所有搜到的新聞（還沒整理）
      log：每次搜尋的條件和搜到幾則，用來檢查有沒有被截斷、日期條件有沒有生效
    """
    brokers = brokers or settings.SEARCH_BROKERS
    stock = stock or settings.SEARCH_STOCK
    pause = settings.SEARCH_PAUSE_SECONDS if pause is None else pause
    spans = periods(start_year, end, months)
    rows, log = [], []
    total = sum(len(names) for names in brokers.values()) * len(spans)
    done = 0
    for broker, names in brokers.items():
        for name in names:
            for start, stop in spans:
                query = build_query(name, stock, start, stop)
                done += 1
                try:
                    items = parse_rss(fetch(rss_url(query), get=get))
                    error = ""
                except Exception as problem:            # 網路斷掉、被擋：記下來，繼續搜下一個
                    items, error = [], f"{type(problem).__name__}: {problem}"[:120]
                inside = [i for i in items if pd.notna(i["news_date"])
                          and pd.Timestamp(start) <= i["news_date"] < pd.Timestamp(stop)]
                for item in items:
                    rows.append({"search_broker": broker, "search_name": name,
                                 "period_start": start, "period_end": stop, **item})
                log.append({"券商": broker, "搜尋用詞": name, "期間": f"{start} ~ {stop}",
                            "搜到": len(items), "日期在期間內": len(inside),
                            "可能被截斷": len(items) >= RSS_LIMIT, "錯誤": error})
                if done % 10 == 0 or done == total:
                    print(f"已搜尋 {done}/{total}")
                if pause:
                    time.sleep(pause)
    raw = pd.DataFrame(rows, columns=["search_broker", "search_name", "period_start", "period_end",
                                      "news_date", "title", "source", "link"])
    log = pd.DataFrame(log)
    if not log.empty:
        found = log["搜到"].sum()
        inside = log["日期在期間內"].sum()
        if found and inside / found < 0.5:
            print(f"（提醒）搜到的 {found} 則裡只有 {inside} 則的日期在搜尋期間內，"
                  "Google 可能沒有套用 after:／before: 條件，歷史新聞要手動補")
        if log["可能被截斷"].any():
            print(f"（提醒）{int(log['可能被截斷'].sum())} 次搜尋到了上限 {RSS_LIMIT} 則，"
                  "可以把 settings.SEARCH_MONTHS 改小（例如 3）再搜一次")
        if (log["錯誤"] != "").all():
            print("（提醒）每一次搜尋都失敗，看 log 的「錯誤」欄。常見原因：沒有網路、被 Google 暫時擋下（等一下再跑）")
    return raw, log


# ---------------------------------------------------------------
# 3. 整理
# ---------------------------------------------------------------
_NUMBER = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\s*[%％年月日季週周天倍])")
_HARD_WORDS = ["%", "％", "ADR", "美元", "區間", "至", "~", "～"]
_TARGET_WORDS = ["目標價", "目標", "上看", "喊", "推估", "合理價"]
# 標題有這些字，常常是在講別檔股票（供應鏈、概念股），台積電只是陪襯
_OTHER_STOCK_WORDS = ["檔", "供應鏈", "概念股", "族群", "台廠", "類股", "潛力股", "黑馬", "大廠", "這家", "歐元", "艾司摩爾", "ASML", "輝達", "超微"]
# 不在 5 家名單裡的外資：標題只提到它們，就不是我們要的券商
OTHER_BROKERS = ["里昂", "瑞銀", "麥格理", "野村", "滙豐", "匯豐", "德意志", "巴克萊", "大和", "伯恩斯坦", "傑富瑞", "富瑞"]
# 「上調萬潤目標價」這種：目標價前面緊接的是別的公司名稱
_TARGET_OF = re.compile(r"(?:上調|調升|上修|下調|調降|下修|給予?|喊|重申|維持|將|把|、)([\u4e00-\u9fff]{2,4}?)(?:的)?目標價")


def title_numbers(title):
    """標題裡可能是目標價的數字（排除百分比、年份、日期、倍數）。"""
    numbers = []
    for match in _NUMBER.finditer(str(title)):
        value = float(match.group(1).replace(",", ""))
        if value >= 10:
            numbers.append(int(value) if value.is_integer() else value)
    return numbers


def brokers_in_title(title):
    """標題裡提到哪幾家券商（統一名稱）。"""
    text = str(title).lower()
    found = []
    for broker, aliases in BROKER_ALIASES.items():
        for alias in aliases:
            if len(alias) < 2 or (alias.isascii() and len(alias) < 4):   # 「ms」這種太短，容易誤判
                continue
            if alias.lower() in text and broker not in found:
                found.append(broker)
    return found


def _stock_words(stock):
    for names in STOCK_NAMES.values():
        if stock in names:
            return names
    return [stock]


def relevance(title, broker, stock=None):
    """判斷一則標題適不適合當標準答案，回傳 (看起來相關, 不相關的原因)。

    要同時符合：標題有這檔股票、有「目標價」這類字、有搜尋的那家券商、不像是在講別檔股票。
    這只是幫你先篩一輪的經驗規則，最後還是要你點開確認。
    """
    title = str(title)
    stock_words = _stock_words(stock or settings.SEARCH_STOCK)
    found = brokers_in_title(title)
    if not any(w in title for w in stock_words):
        return False, "標題沒有這檔股票"
    if not any(w in title for w in _TARGET_WORDS):
        return False, "標題沒有目標價"
    if broker not in found:
        others = [b for b in OTHER_BROKERS if b in title]
        return False, (f"標題講的是{others[0]}" if others else "標題沒寫是哪家券商")
    other_names = [n for names in STOCK_NAMES.values() for n in names if n not in stock_words and n in title]
    target_of = [m for m in _TARGET_OF.findall(title) if not any(w in m or m in w for w in stock_words) and m not in sum(BROKER_ALIASES.values(), [])]
    if other_names or target_of or any(w in title for w in _OTHER_STOCK_WORDS):
        return False, "可能是別檔股票的目標價"
    return True, ""


def _mark(data, stock=None):
    """依標題補上：標題裡的券商、看起來相關、不相關的原因、難題。"""
    data["標題裡的券商"] = data["標題"].map(brokers_in_title)
    judged = [relevance(t, b, stock) for t, b in zip(data["標題"], data["券商"])]
    data["看起來相關"] = [ok for ok, _ in judged]
    data["不相關的原因"] = [why for _, why in judged]
    data["難題"] = [("好幾家券商" if len(found) > 1 else "") or ("有百分比、區間或美元" if any(w in t for w in _HARD_WORDS) else "")
                  for found, t in zip(data["標題裡的券商"], data["標題"])]
    return data


def _group(data, dedup_days=None):
    """合併同一份報告：只在「看起來相關」的新聞之間比。同一家券商、dedup_days 天內、標題數字有重疊；
    或其中一則標題沒寫數字、而且相差不到 1 天。不相關的新聞各自一組。"""
    dedup_days = dedup_days or settings.DEDUP_DAYS
    data = data.sort_values(["券商", "新聞日期"]).reset_index(drop=True)
    days = pd.to_datetime(data["新聞日期"])
    keys = data["標題"].astype(str).str.replace(r"\s+", "", regex=True)
    group_ids, next_id, last = [], 1, {}            # last：券商 → [(日期, 數字集合, 標題, 組號), ...]
    for broker, day, numbers, key, relevant in zip(data["券商"], days, data["標題數字"], keys, data["看起來相關"].astype(bool)):
        numbers = set(numbers)
        assigned = None
        for seen_day, seen_numbers, seen_key, gid in (last.get(broker, []) if relevant else []):
            if pd.isna(day) or pd.isna(seen_day):
                continue
            gap = abs((day - seen_day).days)
            same = (numbers and numbers & seen_numbers) or (not numbers and key == seen_key)
            # 有一則標題沒寫數字、而且相差不到 1 天：多半是同一份報告的不同寫法
            if (gap <= dedup_days and same) or (gap <= 1 and (not numbers or not seen_numbers)):
                assigned = gid
                break
        if assigned is None:
            assigned, next_id = next_id, next_id + 1
        if relevant:
            last.setdefault(broker, []).append((day, numbers, key, assigned))
        group_ids.append(assigned)
    data["同一份報告"] = group_ids
    data["這份報告第幾則"] = data.groupby("同一份報告").cumcount() + 1
    return data


def refresh(candidates, existing=None, stock=None):
    """用新的規則重新判斷一份已經存好的候選清單（不用重新搜尋）。"""
    data = candidates.copy()
    data["挑選"] = data["挑選"].fillna("") if "挑選" in data else ""
    data["備註"] = data["備註"].fillna("") if "備註" in data else ""
    data["標題數字"] = data["標題"].map(title_numbers)
    data = _mark(data, stock)
    data = _group(data)
    if "已經收過" in data:
        data["已經收過"] = data["已經收過"].astype(str).str.lower().isin(["true", "1"])
    if existing is not None and len(existing):
        data = _mark_existing(data, existing)
    return data[CANDIDATE_COLUMNS].reset_index(drop=True)


def _mark_existing(data, existing):
    have = existing.copy()
    have["news_date"] = pd.to_datetime(have["news_date"], errors="coerce")
    have["broker"] = have["broker"].map(normalize_broker)
    days = pd.to_datetime(data["新聞日期"])
    data["已經收過"] = [
        bool(((have["broker"] == broker) & ((have["news_date"] - day).abs() <= pd.Timedelta(days=settings.DEDUP_DAYS))).any())
        for broker, day in zip(data["券商"], days)
    ]
    return data


CANDIDATE_COLUMNS = ["挑選", "券商", "新聞日期", "標題", "媒體", "網址", "看起來相關", "不相關的原因", "難題",
                     "標題數字", "標題裡的券商", "同一份報告", "這份報告第幾則", "已經收過", "備註"]


def tidy(raw, existing=None, stock=None, dedup_days=None):
    """把搜尋結果整理成候選清單。

    1. 同一個網址只留一則；日期不在搜尋期間內的拿掉（那一段期間自己的搜尋會再抓到）
    2. 標題裡有股票名稱、「目標價」這類字、搜尋的那家券商，而且不像在講別檔股票，才標成「看起來相關」（relevance）
    3. 同一家券商、7 天內、標題數字有重疊 → 視為同一份報告被好幾家媒體轉載，最早那則是代表
    4. 和已經收過的新聞表比：同一家券商、7 天內 → 已經收過
    """
    stock = stock or settings.SEARCH_STOCK
    dedup_days = dedup_days or settings.DEDUP_DAYS
    if raw.empty:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    data = raw.copy()
    data["news_date"] = pd.to_datetime(data["news_date"])
    inside = (data["news_date"] >= pd.to_datetime(data["period_start"])) & (data["news_date"] < pd.to_datetime(data["period_end"]))
    data = data[inside | data["news_date"].isna()]
    data = data.drop_duplicates("link").copy()
    data["_key"] = data["title"].str.replace(r"\s+", "", regex=True)
    data = data.sort_values("news_date").drop_duplicates(["_key", "news_date"])

    found_brokers = data["title"].map(brokers_in_title)
    # 標題只提到一家券商就用那一家；沒提到或提到好幾家，先用搜尋時的券商
    data["券商"] = [found[0] if len(found) == 1 else searched
                  for found, searched in zip(found_brokers, data["search_broker"])]
    data["標題數字"] = data["title"].map(title_numbers)
    # 同一個新聞可能被兩家券商的搜尋都抓到：同券商同網址只留一則
    data = data.sort_values(["券商", "news_date"]).drop_duplicates(["券商", "link"]).reset_index(drop=True)

    data["挑選"] = ""
    data["備註"] = ""
    data = data.rename(columns={"news_date": "新聞日期", "title": "標題", "source": "媒體", "link": "網址"})
    data["新聞日期"] = data["新聞日期"].dt.strftime("%Y-%m-%d")
    data = _mark(data, stock)
    data = _group(data, dedup_days)
    data["已經收過"] = False
    if existing is not None and len(existing):
        data = _mark_existing(data, existing)
    return data[CANDIDATE_COLUMNS].reset_index(drop=True)


def overview(candidates):
    """每家券商：搜到幾則、看起來相關的幾則、合併後幾份報告、已經收過幾份。"""
    if candidates.empty:
        return pd.DataFrame()
    relevant = candidates[candidates["看起來相關"].astype(bool)]
    table = pd.DataFrame({
        "搜到": candidates.groupby("券商").size(),
        "看起來相關": relevant.groupby("券商").size(),
        "合併後幾份報告": relevant.groupby("券商")["同一份報告"].nunique(),
        "已經收過": relevant[relevant["這份報告第幾則"] == 1].groupby("券商")["已經收過"].sum(),
    }).fillna(0).astype(int)
    return table


# ---------------------------------------------------------------
# 4. 建議挑哪幾則
# ---------------------------------------------------------------
def suggest(candidates, per_broker=None, hard_per_broker=2):
    """每家券商挑 per_broker 份報告（每份只取最早那則），先放幾則難題，其餘按年份輪流挑，
    讓舊新聞少的年份也有份（不然 2026 年的新聞最多，會把名額吃光）。

    只決定「讀哪幾則」，不填答案，所以不會讓答案偏向 AI。
    挑完會在「挑選」欄寫「建議」，你可以改掉、刪掉，或自己在別列寫「要」。
    """
    per_broker = per_broker or settings.SEARCH_PER_BROKER
    data = candidates.copy()
    data["挑選"] = ""
    pool = data[data["看起來相關"].astype(bool) & (data["這份報告第幾則"].astype(int) == 1) & ~data["已經收過"].astype(bool)]
    for broker, rows in pool.groupby("券商"):
        rows = rows.sort_values("新聞日期")
        hard = rows[rows["難題"].fillna("") != ""]
        hard = hard.loc[hard.index[np.unique(np.linspace(0, len(hard) - 1, min(hard_per_broker, len(hard))).round().astype(int))]] if len(hard) else hard
        rest = rows.drop(hard.index)
        need = max(per_broker - len(hard), 0)
        years = {year: group for year, group in rest.groupby(rest["新聞日期"].str[:4])}
        quota = {year: 0 for year in years}
        while sum(quota.values()) < need and any(quota[y] < len(years[y]) for y in years):
            for year in sorted(years):                       # 每一年輪流加一則
                if quota[year] < len(years[year]) and sum(quota.values()) < need:
                    quota[year] += 1
        chosen = list(hard.index)
        for year, group in years.items():
            if quota[year]:
                positions = np.unique(np.linspace(0, len(group) - 1, quota[year]).round().astype(int))
                chosen += list(group.index[positions])
        data.loc[chosen, "挑選"] = "建議"
    return data


# ---------------------------------------------------------------
# 5. 產生填寫用的檔案、填完後合併
# ---------------------------------------------------------------
PICK_WORDS = {"建議", "要", "v", "V", "y", "Y", "1", "是"}
GOLD_COLUMNS = ["news_date", "broker", "ticker", "rating", "target_price", "previous_target", "headline", "url", "note",
                "answer_source"]

# 答案來源：考卷（人自己盲填，用來評 AI）和資料（AI 先填、人核對，拿去算新聞後來怎麼了）
BLIND = "人工盲填"
AI_FILLED = "AI 預填"
NOT_CHECKED = "待核對"


def choose_blind(chosen, per_broker=None):
    """每家券商挑幾則當考卷（平均分散在日期上），其餘當資料。回傳每一列的答案來源。"""
    per_broker = settings.BLIND_PER_BROKER if per_broker is None else per_broker
    source = pd.Series(AI_FILLED, index=chosen.index)
    for _, rows in chosen.groupby("券商"):
        rows = rows.sort_values("新聞日期")
        count = min(per_broker, len(rows))
        if count:
            positions = np.unique(np.linspace(0, len(rows) - 1, count).round().astype(int))
            source.loc[rows.index[positions]] = BLIND
    return source


def picked(candidates):
    marks = candidates["挑選"].fillna("").astype(str).str.strip()
    return candidates[marks.isin(PICK_WORDS)].sort_values(["新聞日期", "券商"]).reset_index(drop=True)


def make_fill_files(candidates, start_number, raw_path=None, csv_path=None, blind_per_broker=None):
    """把挑好的幾則做成兩個空白檔：

    - news_raw_batch.md：每則一個「## 編號」，日期和網址先填好，你把有目標價的兩三句貼在註解下面
    - target_price_news_batch.csv：同樣的順序，只先填日期和網址，答案欄位空白
      answer_source 欄：「人工盲填」是考卷，你自己填；「AI 預填」是資料，貼完原文後讓 AI 先填（prefill），你再核對

    日期是 Google 新聞的發布時間，請對照原文改成新聞上的日期。
    """
    raw_path = raw_path or settings.RAW_NEWS_BATCH_FILE
    csv_path = csv_path or settings.NEWS_BATCH_FILE
    chosen = picked(candidates)
    source = choose_blind(chosen, blind_per_broker)
    lines = []
    for offset, row in chosen.iterrows():
        number = start_number + offset
        role = "考卷：答案你自己填" if source[offset] == BLIND else "資料：AI 會先填答案"
        lines += [f"## {number}", f"日期：{row['新聞日期']}", f"網址：{row['網址']}",
                  f"<!-- {role}。標題：{row['標題']}（{row['媒體']}）。把有目標價的兩三句原文貼在這一行下面 -->", ""]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text("\n".join(lines), encoding="utf-8")
    gold = pd.DataFrame({column: "" for column in GOLD_COLUMNS}, index=range(len(chosen)))
    gold["news_date"] = chosen["新聞日期"].values
    gold["url"] = chosen["網址"].values
    gold["headline"] = chosen["標題"].values      # AI 預填時用標題決定一則有好幾家券商時選哪家
    gold["answer_source"] = source.values
    gold.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return chosen, raw_path, csv_path


def order_problems(items, gold):
    """md 和 csv 是一則對一列、照順序配對的。則數不同或網址對不上，答案就會錯位到別則新聞。"""
    problems = []
    if len(items) != len(gold):
        problems.append(f"news_raw_batch.md 有 {len(items)} 則，csv 有 {len(gold)} 列，要一樣多"
                        "（刪掉某一則時，md 和 csv 兩邊都要刪）")
    for position, item in enumerate(items[: len(gold)]):
        csv_url = str(gold.iloc[position].get("url", "")).strip().rstrip("…").rstrip(".")
        md_url = item["url"].strip().rstrip("…").rstrip(".")
        # 很長的網址在 Excel 或文件裡常被截斷成「…」結尾，所以一邊是另一邊的開頭就算一樣
        if csv_url and md_url and not (csv_url.startswith(md_url) or md_url.startswith(csv_url)):
            problems.append(f"md 的 ## {item['number']} 和 csv 第 {position + 1} 列網址不一樣，從這裡開始錯位了")
            break
    return problems


# 美股 ADR 代號對回台股代號
ADR_CODES = {"TSM": "2330", "UMC": "2303", "ASX": "3711"}


def _title_of(row, item):
    """這則的標題：先看 csv 的 headline 欄；沒有的話，原文第一行夠短、後面還有內文，就當標題。"""
    headline = str(row.get("headline", "") or "").strip()
    if headline:
        return headline
    lines = [line.strip() for line in item["text"].strip().splitlines() if line.strip()]
    if len(lines) >= 2 and len(lines[0]) <= 60:
        return lines[0]
    return ""


def first_broker_in_title(title):
    """標題裡最先出現的那家券商（統一名稱）；沒有就回傳空字串。"""
    text = str(title).lower()
    best = None
    for broker, aliases in BROKER_ALIASES.items():
        for alias in aliases:
            if len(alias) < 2 or (alias.isascii() and len(alias) < 4):   # 「ms」這種太短，容易誤判
                continue
            place = text.find(alias.lower())
            if place >= 0 and (best is None or place < best[0]):
                best = (place, broker)
    return best[1] if best else ""


def _ticker_code(value, text):
    """股票代號整理成台股四位數代號。AI 給「TSM」或沒給時，從原文的股票名稱對回代號；
    原文也找不到，就用這次搜尋的股票（settings.SEARCH_STOCK）。"""
    value = str(value or "").strip().upper().replace(".TW", "").replace(".US", "")
    if value in STOCK_NAMES:
        return value
    if value in ADR_CODES:
        return ADR_CODES[value]
    for code, names in STOCK_NAMES.items():
        if code in text or any(name in text for name in names):
            return code
    for code, names in STOCK_NAMES.items():
        if settings.SEARCH_STOCK in names:
            return code
    return value


def _claim_text(claim):
    price = claim.get("target_price")
    price = f"{price:g}" if isinstance(price, (int, float)) and not pd.isna(price) else (price or "沒寫數字")
    previous = claim.get("previous_target")
    previous = f"（原 {previous:g}）" if isinstance(previous, (int, float)) and not pd.isna(previous) else ""
    return f"{claim.get('broker')} {price}{previous}"


def _pick_claim(claims, issues, title, title_broker):
    """一則有好幾家券商時，選哪一筆放進這一列（和人工填答的規則一樣：標題最先提到的那家）。

    - 標題有提到券商、原文也有它的目標價：選它
    - 標題有提到券商、原文卻沒有它的目標價：券商填它、目標價空白，其他家寫在備註
    - 沒有標題或標題沒提到券商：先放 AI 的第一筆，備註提醒你決定
    回傳 (選中的那筆, 它的核對問題, 其他筆)。
    """
    pairs = list(zip(claims, issues))
    if title_broker:
        same = [pair for pair in pairs if normalize_broker(pair[0].get("broker")) == title_broker]
        if same:
            chosen = same[0]
        else:
            chosen = ({"broker": title_broker}, [f"標題的{title_broker}在原文沒有目標價，目標價先空白"])
    else:
        reason = "沒有標題" if not title else "標題沒有提到券商"
        chosen = (pairs[0][0], list(pairs[0][1]) + ([f"{reason}，先放 AI 的第一筆，選哪家請你決定"] if len(pairs) > 1 else []))
    others = [claim for claim, _ in pairs if claim is not chosen[0]]
    return chosen[0], chosen[1], others


def prefill(raw_path=None, csv_path=None, ask=None, pause=None):
    """AI 預填：只填答案來源是「AI 預填」、而且還空白的那幾列；考卷（人工盲填）完全不碰。

    每一列的 note 會寫「待核對」和程式核對發現的問題。你看過、改好之後，把「待核對」刪掉，
    合併前的檢查才會放行。回傳一張表：每則填了什麼、核對結果。
    """
    import time
    from . import extraction
    raw_path = raw_path or settings.RAW_NEWS_BATCH_FILE
    csv_path = csv_path or settings.NEWS_BATCH_FILE
    pause = 2 if pause is None else pause
    items = parse_raw_markdown(raw_path.read_text(encoding="utf-8-sig"))
    gold = read_csv_any(csv_path, dtype=str).fillna("")
    for column in GOLD_COLUMNS:
        if column not in gold:
            gold[column] = ""
    problems = order_problems(items, gold)
    if problems:
        raise ValueError("md 和 csv 對不齊，先改好再跑（不然 AI 的答案會填到別則新聞）：\n" + "\n".join(problems))
    report = []
    for position, item in enumerate(items[: len(gold)]):
        row = gold.iloc[position]
        # 已經填過（券商、目標價或備註有東西）就不重填，所以重跑不會蓋掉你核對過的答案
        if row["answer_source"] != AI_FILLED or row["broker"] or row["target_price"] or row["note"]:
            continue
        if not item["text"].strip():
            report.append({"編號": item["number"], "結果": "還沒貼原文，跳過"})
            continue
        try:
            result = extraction.extract(item["text"], ask=ask)
        except Exception as error:
            # 一則出錯（回覆格式怪、暫時連不上）不要讓整批停掉：記下來，這一則你自己填
            message = str(error).splitlines()[0][:80] if str(error) else type(error).__name__
            gold.at[position, "note"] = f"{NOT_CHECKED}；AI 這則出錯（{message}），請自己填"
            report.append({"編號": item["number"], "結果": f"出錯：{message}"})
            print(f"## {item['number']} 出錯：{message}")
            continue
        claims, issues = result["claims"], result["issues"]
        title = _title_of(row, item)
        title_broker = first_broker_in_title(title)
        if title and not row["headline"]:
            gold.at[position, "headline"] = title
        if not claims:
            gold.at[position, "broker"] = title_broker
            gold.at[position, "ticker"] = _ticker_code(None, item["text"])
            gold.at[position, "note"] = f"{NOT_CHECKED}；AI 沒抽到目標價"
            report.append({"編號": item["number"], "結果": "沒抽到"})
            continue
        claim, problems, others = _pick_claim(claims, issues, title, title_broker)
        gold.at[position, "broker"] = claim.get("broker") or ""
        gold.at[position, "ticker"] = _ticker_code(claim.get("ticker"), item["text"])
        gold.at[position, "rating"] = claim.get("rating_text") or ""
        for field in ["target_price", "previous_target"]:
            value = claim.get(field)
            gold.at[position, field] = "" if value is None or pd.isna(value) else f"{value:g}"
        notes = [NOT_CHECKED] + list(problems)
        if claim.get("target_currency") and str(claim.get("target_currency")).upper() not in ("TWD", "台幣", "新台幣"):
            notes.append(f"幣別 {claim.get('target_currency')}")
        if others:
            notes.append("同一則還有：" + "、".join(_claim_text(c) for c in others))
        gold.at[position, "note"] = "；".join(notes)
        report.append({"編號": item["number"], "券商": gold.at[position, "broker"], "目標價": gold.at[position, "target_price"],
                       "結果": "通過核對" if not problems else "；".join(problems), "重抽次數": max(result["attempts"] - 1, 0)})
        if pause and settings.MODEL != "offline":
            time.sleep(pause)
    gold[GOLD_COLUMNS].to_csv(csv_path, index=False, encoding="utf-8-sig")
    return pd.DataFrame(report)


def check_batch(raw_path=None, csv_path=None):
    """填完後檢查：md 和 csv 的則數一樣、每則都有貼原文、每列都有填目標價或備註。回傳問題清單。"""
    raw_path = raw_path or settings.RAW_NEWS_BATCH_FILE
    csv_path = csv_path or settings.NEWS_BATCH_FILE
    items = parse_raw_markdown(raw_path.read_text(encoding="utf-8"))
    gold = read_csv_any(csv_path, dtype=str).fillna("")
    problems = order_problems(items, gold)
    for position, item in enumerate(items):
        if not item["text"].strip():
            problems.append(f"## {item['number']} 還沒貼原文")
        if position < len(gold):
            row = gold.iloc[position]
            if not row.get("target_price", "") and not row.get("note", ""):
                problems.append(f"csv 第 {position + 1} 列（## {item['number']}）沒有目標價也沒有備註")
            if not row.get("broker", "") or not row.get("ticker", ""):
                problems.append(f"csv 第 {position + 1} 列（## {item['number']}）缺券商或股票代號")
            if NOT_CHECKED in row.get("note", ""):
                problems.append(f"csv 第 {position + 1} 列（## {item['number']}）是 AI 預填，還沒核對（核對完把 note 的「{NOT_CHECKED}」刪掉）")
    return problems


def merge_batch(raw_path=None, csv_path=None, main_raw=None, main_csv=None):
    """檢查沒問題後，把這一批接到 news_raw.md 和 target_price_news.csv 後面（編號接續）。"""
    raw_path = raw_path or settings.RAW_NEWS_BATCH_FILE
    csv_path = csv_path or settings.NEWS_BATCH_FILE
    main_raw = main_raw or settings.RAW_NEWS_FILE
    main_csv = main_csv or settings.NEWS_FILE
    problems = check_batch(raw_path, csv_path)
    if problems:
        raise ValueError("還不能合併：\n" + "\n".join(problems))
    old_text = main_raw.read_text(encoding="utf-8") if main_raw.exists() else ""
    old_count = len(parse_raw_markdown(old_text))
    old_gold = read_csv_any(main_csv, dtype=str) if main_csv.exists() else pd.DataFrame(columns=GOLD_COLUMNS)
    if old_count != len(old_gold):
        raise ValueError(f"原本的 news_raw.md 有 {old_count} 則、csv 有 {len(old_gold)} 列，先對齊再合併")
    new_gold = read_csv_any(csv_path, dtype=str)
    batch_text = raw_path.read_text(encoding="utf-8").strip()
    main_raw.write_text(old_text.rstrip() + "\n\n" + batch_text + "\n", encoding="utf-8")
    merged = pd.concat([old_gold, new_gold], ignore_index=True)
    for column in GOLD_COLUMNS:
        if column not in merged.columns:
            merged[column] = ""
    merged[GOLD_COLUMNS].to_csv(main_csv, index=False, encoding="utf-8-sig")
    # 合併完把這一批移走，下次執行就知道「沒有正在填的這一批」，會重新搜尋
    archive = main_raw.parent / "merged_batches"
    archive.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M")
    for path in [raw_path, csv_path]:
        path.rename(archive / f"{path.stem}_{stamp}{path.suffix}")
    return old_count, len(merged)
