"""檢查搜尋有沒有找到對的段落（階段一的驗收）。

每一題寫好「應該出現的檔案」，看前 TOP_K 個搜尋結果裡有沒有。
改了切段方式、搜尋方法或知識庫內容之後，重跑這個檢查，就知道有沒有變好或變差。
"""
import pandas as pd

from . import settings

# （問題, 應該找到的檔案（任一個就算對）, 那段的標題應該包含的字（空字串＝不檢查））
RETRIEVAL_CHECKS = [
    # 名詞解釋
    ("什麼是標題拼接？", ["01_glossary.md", "07_news_reading_rules.md"], "標題拼接"),
    ("為什麼進場價用隔天開盤？", ["01_glossary.md", "06_method.md"], "隔天開盤"),
    ("看跌的目標價怎樣才算碰到？", ["01_glossary.md", "06_method.md"], "看跌"),
    ("練習卷和盲測考卷有什麼不同？", ["01_glossary.md", "03_research_findings.md"], "盲測"),
    ("覆蓋率是什麼意思？", ["01_glossary.md", "03_research_findings.md"], "覆蓋率"),
    # 研究發現
    ("AI 在盲測考卷考幾分？", ["03_research_findings.md"], "15"),
    ("滿一年的新聞有幾則碰到目標價？", ["03_research_findings.md", "results/TARGET_PRICE_REPORT.md"], "12"),
    ("新聞比 Bloomberg 的紀錄晚幾天？", ["03_research_findings.md", "01_glossary.md"], "晚 1 天"),
    ("換模型或拿掉範例，分數有差嗎？", ["03_research_findings.md"], "範例"),
    ("為什麼 Bloomberg 配不到高盛和美銀？", ["03_research_findings.md"], "高盛"),
    # 方法說明
    ("程式怎麼核對 AI 抽出來的答案？", ["06_method.md"], "原文"),
    ("Quanclusion 檢查表檢查哪些項目？", ["06_method.md", "04_about_quantclude.md"], "Quanclusion"),
    ("為什麼工具拿掉了跟著新聞買的策略？", ["06_method.md"], "策略"),
    # 讀新聞的規則
    ("新聞只寫美系外資，券商要怎麼填？", ["07_news_reading_rules.md", "01_glossary.md"], "美系外資"),
    ("目標價只有美元要怎麼處理？", ["07_news_reading_rules.md"], "美元"),
    # 資料授權
    ("為什麼讀網頁不抓 Yahoo 的新聞？", ["08_data_access.md", "03_research_findings.md"], "Yahoo"),
    ("Bloomberg 的資料可以帶走嗎？", ["08_data_access.md"], "終端機"),
    ("robots.txt 和使用條款有什麼不同？", ["08_data_access.md", "01_glossary.md"], "robots"),
    # 關於 Quantclude、R 報告
    ("Quantclude 不做什麼？", ["04_about_quantclude.md"], "不"),
    ("NS-GMVP 的夏普指標是多少？", ["05_r_report.md"], "1.249"),
]


def run_checks(kb, checks=None, top_k=None):
    """回傳一張表：每題第一名找到什麼、有沒有找對。"""
    top_k = top_k or settings.TOP_K
    rows = []
    for question, sources, heading_word in checks or RETRIEVAL_CHECKS:
        results = kb.search(question, top_k=top_k)
        found = [chunk for chunk, _ in results]
        ok = any(c.source in sources and heading_word in f"{c.heading} {c.text}" for c in found)
        first = results[0] if results else None
        rows.append({
            "問題": question,
            "第一名": first[0].label() if first else "（沒有結果）",
            "相似度": round(first[1], 3) if first else 0.0,
            f"前 {top_k} 名有找對": "是" if ok else "否",
        })
    return pd.DataFrame(rows)
