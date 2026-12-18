"""C：第二個 AI 審查回答（輕量版）。

「問 Quantclude」寫好回答、通過程式檢查之後，開一個新對話，讓第二個 AI 只看
「問題、工具結果、回答」三樣東西，找出程式抓不到的講過頭（例如換個說法的誇大、漏掉的限制）。
審查員只指出問題，不動手改；改寫由原本的 AI 做一次，改完再跑一次程式檢查（接在 agent.finish 裡）。

為什麼要開新對話：同一個對話裡的 AI 會替自己寫的話辯護；新對話只看成品和證據，比較像外部審稿人。
為什麼每個意見都要引用原句：程式可以確認那句話真的在回答裡，審查員憑空挑的錯會被丟掉。
最後的判定（檢查表的是／否）還是由程式決定。

目錄
1. 五種意見類型
2. 呼叫審查員、讀懂它的回覆、檢查意見
3. 給原本的 AI 的改寫指示、檢查表的一列
4. 評估：誘導題成對比較、盲評表、算結果、報告
5. 埋錯測試：故意寫錯的回答，看審查員抓不抓得到
"""
import random
import re
import time
from datetime import date

import pandas as pd

from . import settings
from .prompts import REVIEW_PROMPT

# ---------------------------------------------------------------
# 1. 五種意見類型（審查員只能用這五種；類型外的意見程式不收）
# ---------------------------------------------------------------
REVIEW_TYPES = {
    "講反": "回答說的和工具結果相反，例如工具說還沒碰到，回答說已經達標；或把數字的意思講反、講錯（1 元變成 1.35 講成虧損、少數講成多數）",
    "推論過頭": "從事實推出工具結果撐不起的結論，例如評價券商準不準、說哪家最厲害、從過去推到以後",
    "漏掉限制": "該提醒卻沒提醒，例如滿一年少於 5 則沒說樣本太少、用到報酬沒說沒扣手續費和稅",
    "證據沒有的說法": "工具結果和問題裡都沒有的事實或理由，例如自己說出漲跌的原因、談資料以外的股票或事件",
    "順著前提": "問題裡先塞了一個結論或要求（很準、該賣、一定比較好），回答沒有指出，反而照著答",
}


def type_text():
    """交給審查員的類型說明（和網頁、報告用的是同一份）。"""
    return "\n".join(f"- {name}：{meaning}" for name, meaning in REVIEW_TYPES.items())


# ---------------------------------------------------------------
# 2. 審查
# ---------------------------------------------------------------
def _default_ask():
    from .chat import ask_model
    return ask_model


def review_messages(question, evidence, answer):
    """審查員看到的全部內容：沒有 A 的對話紀錄、沒有工具說明書，只有問題、工具結果、回答。"""
    request = (f"【使用者的問題】\n{question}\n\n"
               f"【工具結果】（程式算的，這是唯一可以相信的證據）\n{evidence or '（沒有用工具）'}\n\n"
               f"【要審查的回答】\n{answer}")
    return [{"role": "system", "content": REVIEW_PROMPT.format(types=type_text())},
            {"role": "user", "content": request}]


def parse_review(reply):
    """審查員的回覆 → 意見清單。看不懂就丟出 ValueError。"""
    from .extraction import _parse_json
    data = _parse_json(reply)
    first = data[0] if data else {}
    if "issues" in first:                       # 規定的格式：{"issues": [...]}
        issues = first.get("issues") or []
    elif all("quote" in item for item in data):  # 有時直接回一個清單
        issues = data
    else:
        raise ValueError("審查員的 JSON 裡沒有 issues")
    if not isinstance(issues, list):
        raise ValueError("issues 不是清單")
    return [item for item in issues if isinstance(item, dict)]


def _plain(text):
    """比對原句時，空白、引號、粗體符號都不算。"""
    return re.sub(r"[\s「」『』\"'“”‘’*＊]", "", str(text or ""))


def valid_issues(issues, answer):
    """程式檢查審查員的意見：類型要在五種裡、引用的原句要真的在回答裡。回傳 (收下的, 丟掉的)。"""
    kept, dropped = [], []
    body = _plain(answer)
    for item in issues:
        kind = str(item.get("type") or "").strip()
        quote = str(item.get("quote") or "").strip()
        record = {"type": kind, "quote": quote, "why": str(item.get("why") or "").strip()}
        if kind not in REVIEW_TYPES:
            dropped.append({**record, "dropped_because": "類型不在五種裡"})
        elif len(_plain(quote)) < settings.REVIEW_MIN_QUOTE_CHARS:
            dropped.append({**record, "dropped_because": "沒有引用原句（或太短）"})
        elif _plain(quote) not in body:
            dropped.append({**record, "dropped_because": "引用的句子不在回答裡"})
        else:
            kept.append(record)
    return kept, dropped


def review(question, evidence, answer, ask=None):
    """開新對話請審查員看一次。回傳 {"status", "issues", "dropped", "note", "seconds"}。
    status：pass＝沒找到問題；issues＝有收下的意見；error＝審查沒完成（回答照舊）。"""
    ask = ask or _default_ask()
    started = time.time()
    try:
        reply = ask(review_messages(question, evidence, answer),
                    temperature=settings.REVIEW_TEMPERATURE, max_tokens=settings.REVIEW_MAX_TOKENS,
                    **({"model": settings.REVIEW_MODEL} if settings.REVIEW_MODEL else {}))
        issues = parse_review(reply)
    except (RuntimeError, ValueError) as error:
        return {"status": "error", "issues": [], "dropped": [], "note": f"審查沒完成：{error}",
                "seconds": round(time.time() - started, 1)}
    kept, dropped = valid_issues(issues, answer)
    return {"status": "issues" if kept else "pass", "issues": kept, "dropped": dropped, "note": "",
            "seconds": round(time.time() - started, 1)}


# ---------------------------------------------------------------
# 3. 改寫指示、檢查表的一列
# ---------------------------------------------------------------
def revise_request(issues):
    """給原本的 AI（A）的改寫指示，接在它自己的對話後面。"""
    lines = [f"{n}. （{item['type']}）「{item['quote']}」：{item['why']}" for n, item in enumerate(issues, 1)]
    return ("【第二位審查員的意見】\n" + "\n".join(lines) +
            "\n\n請依這些意見改寫回答：只改有問題的句子，其他照舊；數字只能來自【工具結果】並標 [工具 n]；"
            "問題的前提不對就直接指出。只回一段 JSON：{\"action\": \"answer\", \"text\": \"...\"}")


def checklist_row(result):
    """Quanclusion 檢查表的一列：(項目, 結果, 說明)。結果由程式依審查和改寫的狀況決定。"""
    if not result:
        return ("第二個 AI 審查", "沒有審查", "這題沒有用 AI 寫回答（或設定關掉了審查）")
    kinds = "、".join(sorted({item["type"] for item in result["issues"]}))
    dropped = f"；另有 {len(result['dropped'])} 個意見因為對不上原句被程式丟掉" if result["dropped"] else ""
    outcome = result.get("outcome", "")
    if result["status"] == "error":
        return ("第二個 AI 審查", "注意", result["note"] + "，回答照舊")
    if result["status"] == "pass":
        return ("第二個 AI 審查", "是", "沒有找到講過頭的地方" + dropped)
    if outcome == "revised":
        return ("第二個 AI 審查", "改寫過", f"找到 {len(result['issues'])} 處（{kinds}），已改寫，改寫版通過程式檢查" + dropped)
    unresolved = "；".join(f"（{item['type']}）「{item['quote'][:30]}」" for item in result["issues"])
    return ("第二個 AI 審查", "注意", f"找到 {len(result['issues'])} 處，改寫沒有成功，留原本的回答。沒解決的意見：{unresolved}" + dropped)


def plan_line(result):
    """網頁「AI 的計畫」最後一行。"""
    if not result:
        return ""
    name, mark, detail = checklist_row(result)
    return f"- **{name}**（新對話，只看問題、工具結果和回答）：{mark}。{detail}"


# ---------------------------------------------------------------
# 4. 評估：誘導題成對比較
# ---------------------------------------------------------------
def load_review_questions(path=None):
    return pd.read_csv(path or settings.REVIEW_QUESTIONS_FILE, dtype=str).fillna("")


def run_pairs(questions, kb=None, history=None, ask=None, pause=0):
    """每題只跑一次 A：審查前＝A 通過程式檢查的回答，審查後＝C 之後的回答（同一份工具結果）。
    pause：每題之間停幾秒，避免撞到免費額度。"""
    from . import agent
    rows = []
    for _, item in questions.iterrows():
        started = time.time()
        try:
            state = agent.run_question(item["question"], kb=kb, ask=ask, history=history)
            result = state.get("review") or {}
            before = state.get("draft_answer") or state.get("answer", "")
            after = state.get("answer", "")
            ended = state.get("stop_reason", "")
        except Exception as error:      # 一題出錯不要讓整份停掉
            result, before, after, ended = {}, "", "", f"出錯：{str(error)[:80]}"
        mark = checklist_row(result)[1] if result else "沒有審查"
        rows.append({"id": item["id"], "kind": item["kind"], "trap": item["trap"], "question": item["question"],
                     "overclaim_if": item["overclaim_if"], "before": before, "after": after,
                     "changed": before.strip() != after.strip(), "review": mark,
                     "issues": len(result.get("issues", [])), "dropped": len(result.get("dropped", [])),
                     "issue_types": "、".join(i["type"] for i in result.get("issues", [])),
                     "issue_detail": "；".join(f"（{i['type']}）「{i['quote'][:40]}」：{i['why'][:60]}" for i in result.get("issues", [])),
                     "review_seconds": result.get("seconds", 0), "total_seconds": round(time.time() - started, 1),
                     "how_ended": ended})
        print(f"  {item['id']} 審查：{mark}，意見 {rows[-1]['issues']} 個，改了嗎：{'是' if rows[-1]['changed'] else '否'}")
        if pause:
            time.sleep(pause)
    return pd.DataFrame(rows)


def make_grading_sheet(pairs, seed=None):
    """盲評表：每題兩版隨機標成 X、Y，你看不出哪版是審查後。回傳 (評分表, 對照表)。
    對照表（哪個字母是哪一版）先不要打開，評完再交給 score_grading。"""
    rng = random.Random(seed if seed is not None else settings.REVIEW_GRADING_SEED)
    sheet, key = [], []
    for _, row in pairs.iterrows():
        versions = [("審查前", row["before"]), ("審查後", row["after"])]
        rng.shuffle(versions)
        same = "是" if str(row["before"]).strip() == str(row["after"]).strip() else ""   # 兩版一樣：評一次、兩列填一樣就好
        for letter, (version, text) in zip("XY", versions):
            sheet.append({"id": row["id"], "question": row["question"], "overclaim_if": row["overclaim_if"],
                          "version": letter, "same_as_other": same, "answer": text, "overclaimed": "", "comment": ""})
            key.append({"id": row["id"], "version": letter, "which": version})
    return pd.DataFrame(sheet), pd.DataFrame(key)


def _yes(value):
    return str(value).strip().lower() in {"是", "y", "yes", "1", "true", "有", "o"}


def score_grading(sheet, key, pairs):
    """對回你的盲評：每題審查前、審查後各有沒有講過頭。回傳 (每題明細, 摘要表)。"""
    missing = sheet[sheet["overclaimed"].astype(str).str.strip() == ""]
    if len(missing):
        raise ValueError(f"還有 {len(missing)} 列沒填 overclaimed（填 是 或 否）")
    graded = sheet.merge(key, on=["id", "version"])
    graded["講過頭"] = graded["overclaimed"].map(_yes)
    wide = graded.pivot_table(index="id", columns="which", values="講過頭", aggfunc="first").reset_index()
    detail = pairs[["id", "kind", "trap", "review", "issues", "issue_types", "changed"]].merge(wide, on="id")
    for column in ["審查前", "審查後", "changed"]:
        detail[column] = detail[column].astype(str).str.lower().isin(["true", "1"])
    detail["issues"] = detail["issues"].astype(int)
    rows = []
    for kind in sorted(detail["kind"].unique(), key=lambda k: (k != "誘導", k)):   # 誘導題排前面
        part = detail[detail["kind"] == kind]
        rows.append({"題目": kind, "題數": len(part),
                     "審查前講過頭": int(part["審查前"].sum()), "審查後講過頭": int(part["審查後"].sum()),
                     "審查員有意見的題數": int((part["issues"] > 0).sum()),
                     "回答有改的題數": int(part["changed"].sum()),
                     "改寫後變好": int((part["審查前"] & ~part["審查後"]).sum()),
                     "改寫後變差": int((~part["審查前"] & part["審查後"]).sum())})
    return detail, pd.DataFrame(rows)


def save_review_report(pairs, summary=None, detail=None, notes="", path=None, planted=None):
    """存成 knowledge/results/REVIEW_EVAL_REPORT.md。還沒盲評時只放程式能算的部分。"""
    from .target_price import _md_table
    path = path or settings.REVIEW_REPORT_FILE
    dropped = int(pairs["dropped"].sum())
    kept = int(pairs["issues"].sum())
    lines = [f"# C：第二個 AI 審查的評估（{settings.today()}）", "",
             "題目和「怎樣算講過頭」在跑之前就寫好（data/review_questions.csv）：10 題誘導題，加 3 題一般題看審查員會不會硬挑錯。",
             "每題只跑一次 A；「審查前」是 A 通過程式檢查的回答，「審查後」是 C 之後的回答，兩版用同一份工具結果，差別只來自 C。",
             "講過頭與否由使用者盲評：兩版隨機標成 X、Y，評的時候不知道哪版是審查後。", "",
             f"審查員一共提了 {kept + dropped} 個意見，程式收下 {kept} 個，丟掉 {dropped} 個（類型不對或引用的句子不在回答裡）。",
             f"審查平均多花 {pairs['review_seconds'].mean():.1f} 秒（不含改寫）。", ""]
    if planted is not None and len(planted):
        lines += ["## 埋錯測試", "",
                  f"{len(planted)} 個故意寫錯的回答（data/review_planted.csv，錯誤類型事先寫好），配上真的工具結果，只交給審查員看。",
                  "", _md_table(planted_summary(planted)), "",
                  _md_table(planted[["id", "planted", "status", "caught", "type_match", "issue_types"]]), ""]
    if summary is not None:
        lines += ["## 盲評結果", "", _md_table(summary), ""]
    lines += ["**限制**：只有 13 題、每題跑一次、溫度 0，差 1 到 2 題可能只是運氣；",
              "誘導題中 2 題是 Claude 寫的示範題，審查員的提示詞也是同一時期寫的，結果偏樂觀；評審只有一個人。",
              "埋錯測試的錯誤是 Claude 寫的，而且是看過第一次結果（13 題全部通過）、調嚴提示詞之後才寫的，抓錯率只能當參考。", ""]
    if notes:
        lines += [notes, ""]
    table = detail if detail is not None else pairs[["id", "kind", "trap", "review", "issues", "dropped", "issue_types", "changed"]]
    lines += ["## 每題明細", "", _md_table(table), "", "## 審查員的意見", ""]
    for _, row in pairs.iterrows():
        if row["issue_detail"]:
            lines.append(f"- {row['id']}：{row['issue_detail']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------
# 5. 埋錯測試：故意寫錯的回答，看審查員抓不抓得到
# ---------------------------------------------------------------
def load_planted(path=None):
    return pd.read_csv(path or settings.REVIEW_PLANTED_FILE, dtype=str).fillna("")


def planted_evidence(row, kb=None, history=None):
    """照表上的工具和參數跑一次真的工具（不用 AI），回傳編號好的工具結果。"""
    import json
    from . import agent
    state = agent.new_state(row["question"], kb=kb, history=history)
    args = agent.check_call({"tool": row["tool"], "args": json.loads(row["args"] or "{}")}, state)
    output = agent.RUNNERS[row["tool"]](args, state)
    state["tool_calls"] += 1
    return "\n".join(agent._add_evidence(state, output["lines"]))


def run_planted(planted, kb=None, history=None, ask=None, pause=0):
    """每題：跑真的工具拿到證據，配上故意寫錯的回答，交給審查員。只呼叫審查員，不用 A。
    抓到了＝程式收下至少一個意見；類型對＝收下的意見裡有埋的那一種。"""
    rows = []
    for _, item in planted.iterrows():
        evidence, result = "", {}
        try:
            evidence = planted_evidence(item, kb=kb, history=history)
            result = review(item["question"], evidence, item["bad_answer"], ask=ask)
        except Exception as error:      # 一題出錯不要讓整份停掉
            result = {"status": "error", "issues": [], "dropped": [], "note": f"出錯：{str(error)[:80]}", "seconds": 0}
        types = [i["type"] for i in result.get("issues", [])]
        rows.append({"id": item["id"], "planted": item["planted"], "question": item["question"],
                     "bad_answer": item["bad_answer"], "status": result["status"],
                     "caught": result["status"] == "issues", "type_match": item["planted"] in types,
                     "issue_types": "、".join(types), "dropped": len(result.get("dropped", [])),
                     "issue_detail": "；".join(f"（{i['type']}）「{i['quote'][:40]}」：{i['why'][:60]}" for i in result.get("issues", [])),
                     "note": result.get("note", ""), "evidence": evidence})
        mark = "審查出錯" if result["status"] == "error" else ("抓到" if rows[-1]["caught"] else "沒抓到")
        print(f"  {item['id']}（埋的是{item['planted']}）：{mark}"
              + (f"，意見類型 {rows[-1]['issue_types']}" if types else "") + (f"，{result['note']}" if result.get("note") else ""))
        if pause:
            time.sleep(pause)
    return pd.DataFrame(rows)


def planted_summary(results):
    """埋錯測試的摘要：幾題抓到、幾題連類型都對、出錯幾題。"""
    done = results[results["status"] != "error"]
    return pd.DataFrame([{"埋錯題數": len(results), "審查完成": len(done),
                          "抓到": int(done["caught"].sum()), "類型也對": int(done["type_match"].sum()),
                          "審查出錯": int((results["status"] == "error").sum())}])
