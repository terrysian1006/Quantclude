"""Quantclude 的設定：想調整的數字都在這裡，其他檔案不用動。

改完這個檔案之後，筆記本要從頭重跑（或重新啟動核心），新的設定才會生效。
"""
from pathlib import Path

# 「今天」用台灣的日期。Colab 的主機用 UTC，台灣凌晨 0 點到 8 點時，主機的日期還是前一天
TIMEZONE = "Asia/Taipei"


def today():
    """台灣的今天（datetime.date）。"""
    import pandas as pd
    return pd.Timestamp.now(tz=TIMEZONE).date()

# ---------------------------------------------------------------
# 1. 資料夾位置
# ---------------------------------------------------------------
# 專案資料夾：這個檔案往上一層
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 知識庫：這個資料夾裡所有的 .md 檔都會被切成小段，讓 AI 搜尋
KNOWLEDGE_DIR = PROJECT_DIR / "knowledge"

# 工具產生的報告（md 檔）放這裡，知識庫會一起讀
RESULTS_DIR = KNOWLEDGE_DIR / "results"

# 一定要有的報告（找不到會提醒）。2026-12-05 起知識庫只放目標價研究的內容，所以目前沒有
RESULTS_FILES = []

# 有就讀、沒有也不提醒的報告（要先跑過對應的筆記本才會產生）
OPTIONAL_RESULTS_FILES = [
    "TARGET_PRICE_REPORT.md",  # target_price.ipynb 目標價驗證
    "EXTRACTION_REPORT.md",    # extraction_eval.ipynb AI 抽取正確率
    "AGENT_EVAL_REPORT.md",    # agent_eval.ipynb AI 自己選工具的評估
    "REVIEW_EVAL_REPORT.md",   # review_eval.ipynb 第二個 AI 審查的評估
]

# 存檔的知識庫（類似上課作業的 vector_embedding.zip）
INDEX_FILE = PROJECT_DIR / "knowledge_index.zip"

# ---------------------------------------------------------------
# 2. 模型
# ---------------------------------------------------------------
# aisuite 的寫法是「供應商:模型名稱」。換別家只要改這一行，並設定那一家的金鑰。
#   Groq（上課用的，免費）："groq:openai/gpt-oss-120b"
#   Gemini（AI Studio 免費金鑰）："gemini:gemini-2.5-flash"，金鑰名稱 GEMINI_API_KEY，要另外裝 aisuite[gemini]
#   Anthropic Claude："anthropic:claude-sonnet-5-5"，金鑰名稱 ANTHROPIC_API_KEY，要另外裝 aisuite[anthropic]
#   不呼叫 AI、只看搜尋結果（沒有金鑰或額度用完時用）："offline"
MODEL = "groq:openai/gpt-oss-120b"

# 溫度：越低回答越穩定。這是解釋研究結果的助理，不需要創意，所以設低
TEMPERATURE = 0.2

# 每次回答最多寫多少 token（大約 1 個中文字 1～2 個 token）
MAX_TOKENS = 1500

# ---------------------------------------------------------------
# 3. 搜尋（RAG）
# ---------------------------------------------------------------
# 搜尋方法：
#   "tfidf"：把每段文字變成「字的組合出現頻率」向量，不用下載模型，馬上能用（預設）
#   "embedding"：用 embedding 模型把文字變成語意向量，第一次要下載模型（約 470 MB）
SEARCH_METHOD = "tfidf"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# 每次找幾段資料給 AI 看
TOP_K = 4

# 相似度低於這個分數的段落不給 AI 看（0 到 1，越高越嚴格）
MIN_SCORE = 0.05

# 每段最多幾個字。太長的段落會在空行或表格列之間切開
CHUNK_MAX_CHARS = 900

# 對話時帶入最近幾輪的歷史（一問一答算一輪）
HISTORY_TURNS = 4

# ---------------------------------------------------------------
# 4. 目標價驗證（target_price.py 用）
# ---------------------------------------------------------------
# 第 2 版只呈現事實：所有新聞用同一種算法（隔天開盤進場、還原價、沒扣成本），沒有策略和檢定。

# 新聞表：Google 試算表下載成 csv 放這裡；也可以填 Google 試算表「發布到網路」的 csv 網址
NEWS_FILE = PROJECT_DIR / "data" / "target_price_news.csv"

# 從哪一天開始算（使用者 11/24 決定：2020 年以後）
TARGET_START = "2020-01-01"

# 「一年內碰到」：新聞日之後幾天內，收盤價（沒有還原除權息）碰到目標價
# （另外也會列出「到今天為止」有沒有碰到、哪一天碰到）
HIT_WINDOW_DAYS = 365

# 同一家券商、同一檔、同樣目標價和評等，幾天內重複出現只算最早那一則
DEDUP_DAYS = 7

# 比較對象。黃金、白銀、原油是美元報價，會用匯率換成台幣，和台股站在同一個起跑點
BENCHMARK = "0050"
COMPARE_ASSETS = {
    "黃金": "GC=F",
    "白銀": "SI=F",
    "原油": "CL=F",
}
USD_TWD = "TWD=X"

# 圖和篩選表用的新聞表（確認過的抽取結果）。和上面 NEWS_FILE 分開：NEWS_FILE 是 AI 評測的答案卷
NEWS_TABLE_FILE = PROJECT_DIR / "data" / "news_table.csv"

# 比較圖可以選的對象（0050 加上 COMPARE_ASSETS）；也可以自己輸入股票代號，例如 2317
COMPARE_CHOICES = [BENCHMARK] + list(COMPARE_ASSETS)

# 樣本少於這個數字，AI 的解釋要寫「樣本太少，只能當參考」
MIN_SAMPLE = 5

# 下載的股價存成 csv 放這裡（Yahoo 的公開報價；不上傳 GitHub）
PRICE_FOLDER = PROJECT_DIR / "data" / "prices"

# 圖的底色："dark"（黑底，跟網頁一樣）或 "light"（白底，放進書面報告比較好印）
CHART_STYLE = "dark"

# 報告（只有事實，沒有檢定）
TARGET_REPORT_FILE = RESULTS_DIR / "TARGET_PRICE_REPORT.md"

# ---------------------------------------------------------------
# 5. AI 讀新聞（extraction.py 用）
# ---------------------------------------------------------------
# 抽取時溫度設 0：同一則新聞每次抽出來都一樣，才能重現、才能評測
EXTRACTION_TEMPERATURE = 0.0
# 推理型模型（例如 gpt-oss）會先想再答，想的部分也算 token，所以給多一點
EXTRACTION_MAX_TOKENS = 3000
# 程式核對沒過時，請 AI 重抽幾次（Reflection）
EXTRACTION_RETRIES = 1
# 抽取指示用哪一版（extraction.py 第 1 節）：v1＝第一、二次評測；v2＝11/26 加了選擇規則和兩則自編範例；
# v2_rules＝v2 拿掉範例（對照實驗用）；v3＝11/27 只有規則＋「原文沒寫股票就不要猜，推測寫在 uncertain」，新考卷用這一版
PROMPT_VERSION = "v3"
# 評測時 AI 跑幾次（2 次以上才能做分流：幾次答案不一樣的要人看）
EXTRACTION_RUNS = 2
# 遇到 429（免費額度每分鐘次數用完）時，依序等幾秒再試；等完還不行才算失敗
RATE_LIMIT_WAITS = [15, 30, 60]
# 目標價和當時股價的比例超出這個範圍，就提醒「可能是美元（ADR）或抽錯」
TARGET_RATIO_RANGE = (0.5, 2.5)

# 還沒到期的說法登記在這裡，到期再檢驗
PENDING_CLAIMS_FILE = PROJECT_DIR / "data" / "pending_claims.csv"
# 新聞原文（給 AI 讀的輸入）；放私人資料夾，不上傳 GitHub
RAW_NEWS_FILE = PROJECT_DIR / "data" / "news_raw.md"
EXTRACTION_REPORT_FILE = RESULTS_DIR / "EXTRACTION_REPORT.md"
# 對照實驗（extraction_experiments.ipynb）的報告
EXPERIMENT_REPORT_FILE = RESULTS_DIR / "EXTRACTION_EXPERIMENTS.md"

# 自動抓新聞原文（fetch_article.py 用）
# 抓到的全文只放自己電腦或 Colab，不上傳 GitHub（著作權）
FETCHED_NEWS_FILE = PROJECT_DIR / "data" / "news_fetched.md"
# 程式讀網頁時的自我介紹（User-Agent）。照實說是研究用的小程式，不假裝成一般瀏覽器；
# 網站不想被讀可以直接擋。少數網站可能因此拒絕，這時改用人工貼原文。
USER_AGENT = "Quantclude research tool (academic, non-commercial)"

# 不自動抓的網站：網站規定不允許，碰到就請使用者手動貼原文（2026-12-03 查過條款）
#   yahoo.com：服務條款禁止未經書面同意，以任何自動化方式存取或收集資料
#   udn.com（聯合新聞網、經濟日報）：著作權聲明禁止用其內容開發軟體或程式，包括訓練大型語言模型
NO_AUTO_FETCH_SITES = {"yahoo.com": "Yahoo 的服務條款禁止用程式自動存取",
                       "udn.com": "聯合報系禁止用其內容開發程式"}
FETCH_TIMEOUT = 15        # 每個網頁最多等幾秒
FETCH_PAUSE = 2           # 每則之間停幾秒，不要讓網站覺得被攻擊
FETCH_MIN_CHARS = 200     # 正文少於這麼多字，當作沒抓到（多半是付費牆或要登入）
FETCH_MAX_CHARS = 6000    # 存檔時每則最多留幾個字（太長的 AI 讀起來也貴）

# ---------------------------------------------------------------
# 6. 收集新聞候選清單（news_search.py、collect_news.ipynb 用）
# ---------------------------------------------------------------
# 每家券商用哪幾個叫法搜尋（新聞常用簡稱，所以兩種都搜）
SEARCH_BROKERS = {
    "摩根士丹利": ["大摩", "摩根士丹利"],
    "摩根大通": ["小摩", "摩根大通"],
    "高盛": ["高盛"],
    "美銀": ["美銀", "美林"],
    "花旗": ["花旗"],
}
SEARCH_STOCK = "台積電"
SEARCH_START_YEAR = 2020
# 幾個月切一段搜尋。Google 新聞一次最多回傳約 100 則，被截斷就改小
SEARCH_MONTHS = 6
# 每次搜尋之間停幾秒，太快可能被 Google 暫時擋下
SEARCH_PAUSE_SECONDS = 1.5
# 每家券商建議挑幾份報告（5 家 × 10 份 ≈ 50 則）
SEARCH_PER_BROKER = 10
# 每家券商有幾則當「考卷」：你自己盲填答案，只用這幾則評 AI 的正確率；其餘讓 AI 預填、你核對
BLIND_PER_BROKER = 3

# 候選清單（只有標題和網址）和這一批要填的檔案；都不上傳 GitHub
CANDIDATES_FILE = PROJECT_DIR / "data" / "news_candidates.csv"
RAW_NEWS_BATCH_FILE = PROJECT_DIR / "data" / "news_raw_batch.md"
NEWS_BATCH_FILE = PROJECT_DIR / "data" / "target_price_news_batch.csv"

# ---------------------------------------------------------------
# 7. AI 自己選工具（agent.py、agent_eval.ipynb 用）
# ---------------------------------------------------------------
AGENT_MAX_STEPS = 4        # 一次提問最多用幾個工具（貼網址：抓原文、讀新聞、驗證 = 3 步，留 1 步給 AI 補查）
AGENT_RETRIES = 1          # 檢查沒過時，讓 AI 重選或重寫幾次
AGENT_TEMPERATURE = 0.0    # 選工具要可以重現，溫度設 0
CONCLUSION_MAX_TOKENS = 3000   # 「驗證一則新聞」的結論；1500 時曾經寫到一半就被切掉（想的字數也算在上限裡）
AGENT_MAX_TOKENS = 3000    # gpt-oss 會先「想」再回答，想的字數也算在上限裡；1500 有時會想完就用光，回覆變成空白
AGENT_BLANK_RETRIES = 2    # AI 回空白時自動再問幾次（不算犯錯）：空白是沒把答案放進回覆，不是選錯工具
AGENT_DIRECT_GROQ = True   # 選工具時直接呼叫 Groq（不經過 aisuite），才看得到「結束原因」和 AI 內部想了多少；失敗會自動改回 aisuite
AGENT_QUESTIONS_FILE = PROJECT_DIR / "data" / "agent_questions.csv"   # 考題和預先寫好的答案
AGENT_REPORT_FILE = RESULTS_DIR / "AGENT_EVAL_REPORT.md"
AGENT_EVAL_NEWS_DATE = "2025-06-10"   # 考題裡的新聞看不出日期時，評估用這一天當作使用者確認的日期


# ---------------------------------------------------------------
# 8. C：第二個 AI 審查回答（reviewer.py、review_eval.ipynb 用）
# ---------------------------------------------------------------
REVIEW_ON = True            # 「問 Quantclude」的回答通過程式檢查後，要不要請第二個 AI 審查
REVIEW_MODEL = None         # 審查員用的模型；None＝和 MODEL 一樣（開新對話）。想讓盲點不重疊可以換別的模型
REVIEW_TEMPERATURE = 0.0    # 審查要可以重現，溫度設 0
REVIEW_MAX_TOKENS = 3000    # 和 AGENT_MAX_TOKENS 一樣：gpt-oss 想的字數也算在上限裡
REVIEW_MIN_QUOTE_CHARS = 6  # 審查員引用的原句至少幾個字（太短的引用對不出是哪一句）
REVIEW_QUESTIONS_FILE = PROJECT_DIR / "data" / "review_questions.csv"   # 誘導題和「怎樣算講過頭」，跑之前寫好
REVIEW_PAIRS_FILE = PROJECT_DIR / "data" / "review_pairs.csv"           # 每題審查前、審查後的回答
REVIEW_GRADING_FILE = PROJECT_DIR / "data" / "review_grading.csv"       # 盲評表（你填 overclaimed）
REVIEW_KEY_FILE = PROJECT_DIR / "data" / "review_key.csv"               # 哪個字母是哪一版；評完才打開
REVIEW_PLANTED_FILE = PROJECT_DIR / "data" / "review_planted.csv"       # 埋錯測試：故意寫錯的回答和埋的錯誤類型
REVIEW_PLANTED_RESULT_FILE = PROJECT_DIR / "data" / "review_planted_result.csv"
REVIEW_GRADING_SEED = 1217  # 盲評表打亂順序用的種子（固定，才能重現）
REVIEW_REPORT_FILE = RESULTS_DIR / "REVIEW_EVAL_REPORT.md"
