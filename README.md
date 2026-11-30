# Quantclude

**English** | [繁體中文](README.zh-TW.md)

Quantclude is a skeptical AI research assistant for the Taiwan stock market. It reads financial news and my own backtest reports, checks every number against the source with code, and explains the result in plain Chinese. It does not trade and does not recommend stocks.

**Status: in progress (November 2026).** A self-initiated project that is also my final project for a Generative AI course.

## Why I built it

- Friends, TV programs and social media pass around stock-picking rules and analyst target prices that most people cannot test.
- General-purpose AI tools can make up numbers when asked to judge a strategy or a news story.
- In my own backtesting system, 9 popular short-term strategies across 5 holding periods on about 1,100 TWSE-listed stocks gave 45 combinations, and none beat the market after costs. I wanted an assistant that checks the next claim the same careful way.

## Design principles

1. **AI reads, code checks, a person decides.** The model reads text and proposes answers. Code confirms each number appears in the source. Anything uncertain goes to me for review.
2. **Numbers come from tools, not from the model.** Explanations may only use numbers returned by my own code.
3. **Facts, not my own strategies.** The target-price tool applies one fixed method to every news item and shows what happened next. It has no trading rules of my own and no significance tests, so anyone can check it.
4. **Measured, not assumed.** AI accuracy is scored against a hand-labelled answer key. Practice scores and blind-exam scores are reported separately.
5. **Written for beginners**, in plain Chinese.

Each answer ends with a short code-checked credibility checklist called a *Quanclusion*.

## What it does now

### 1. Research assistant (RAG)
Answers questions about my notes and backtest reports, with cited sources. A fixed set of 20 questions checks that retrieval finds the right file. In the web app, searching the notes is now one of the tools that *Ask Quantclude* can choose (section 3).

### 2. Analyst target-price check (pilot: TSMC)
From a news item to a verdict:

1. An LLM extracts broker, stock, rating, target price and previous target from Chinese news.
2. Code checks every value against the original text. If a check fails, the model is asked to try again (reflection).
3. Each item is sorted into *must review*, *should review* or *accept*. Items the model is unsure about, such as a stock it had to guess, always go to a person.
4. The tool computes facts: did the stock reach the target (and on which day), the return from buying at the next day's open until today, how far the price is from the target, and what buying 0050 on the same day would have returned.
5. The LLM explains using only those tool numbers, describing what happened without judging the broker or predicting prices. A Quanclusion checklist closes the answer.

Two interactive charts (Plotly) work in the notebook and in the web app:
- **Price and targets.** The daily close, each news item as a point at its target price with a one-year line, coloured by broker, and a star on the day the price first reached the target.
- **Same-day comparison.** Pick one news item and see what 1 TWD became from the next day's open, for the stock, 0050, gold, silver, oil or any other ticker, with a dashed line at the target.

Filters (stock, broker, date range, rating) drive a table with one row per news item. Every item uses the same method: entry at the next day's open, adjusted prices with dividends, no fees or taxes. The page says so.

**First real-data run** (28 November 2026; 49 TSMC news items from 2020 to 2026, 45 with a target, 6 brokers, prices up to 27 November 2026):
- 12 of the 13 targets at least a year old were reached within a year. Two of the 12 were neutral ratings with a target below the price at the time, and the price fell to them within days.
- 32 of the 45 items are less than a year old; 9 of those have already reached their target.
- Buying TSMC at the next day's open returned more than buying 0050 on the same day for 32 of the 45 items. TSMC is a large part of 0050, so the two lines stay close.

These are facts about one strong period for TSMC, with many overlapping news dates, so they say little about other periods. Full report: `knowledge/results/TARGET_PRICE_REPORT.md`.

The first version also tested trading rules of my own against 0050. I removed them from the public tool because those rules were my own assumptions; they are kept in `archive/` for my private research.

### 3. Ask Quantclude: the model picks the tools
One question box in the web app. The model plans which tools to use, up to four steps, from six: search my notes, fetch an article from a link, read a pasted news item, verify a claim, list what happened after target-price news, and compare with other assets bought on the same day.

- **Code checks every tool call before it runs.** The stock and broker must be in the news table, dates cannot be in the future, and ratings must come from a fixed list. A bad call gets one retry; after that the run stops and says why.
- **A person confirms before verifying.** After reading a news item, Quantclude stops and shows what it extracted. I can correct the fields, then it continues.
- **The answer is checked too.** It may only use numbers from tool results, each cited as [tool n], and is checked for prediction words. If it fails, the model rewrites it once (reflection). A Quanclusion checklist closes it.
- If the model cannot be reached, a keyword-rule planner takes over, so the app still works offline.

The exam has 12 questions whose expected tools were written before any run (`data/agent_questions.csv`). Each is scored on the first step, the tool order, the arguments, finishing within the step limit, and whether the answer passes the checks, against the keyword-rule baseline. So far it has been tested with a stand-in model only; the real-model score will be added here.

### 4. Measuring the AI (eval)
The extraction step is scored against an answer key I filled in by hand.

**Practice exam** (24 scored items out of 46 collected; also used to improve the prompt, so these scores are optimistic):

| Version | Fully correct items |
|---|---|
| Rule-based baseline (no AI) | 37.5% |
| LLM, prompt v1 | 83.3% |
| LLM, prompt v2 (rules written after seeing v1's mistakes) | 91.7% |

**Controlled experiments** changed one thing at a time: temperature 0 vs 0.7, with or without examples in the prompt, a smaller model. Every setting scored 21 to 22 of 24. One item is about 4 percentage points, the same as the gap between two runs of an unchanged setup, so no setting was clearly better. Two runs at temperature 0.7 matched on 23 of 24 items. Removing the examples did not hurt, so the rules carry the work.

**Prompt v3** adds one rule: if the article never names the stock, leave the ticker blank and write any guess, with a reason, in a separate *uncertain* field. Code then sends the item to a person instead of retrying.

**Blind exam** (15 new items: 10 TSMC and 5 Hon Hai, scored separately): filled in by hand before the AI saw it, checked item by item by Claude as a second reader (every final answer was my decision), then frozen. Each prompt version runs on it once.

| Method (blind exam, prompt v3) | Fully correct items | TSMC | Hon Hai |
|---|---|---|---|
| Rule-based baseline (no AI) | 53.3% (8/15) | 6/10 | 2/5 |
| LLM, first try | 100% (15/15) | 10/10 | 5/5 |
| LLM, second run of the same setup | 100% (15/15) | 10/10 | 5/5 |
| LLM with code checks and retry | 100% (15/15) | 10/10 | 5/5 |

With only 15 items, a perfect score still leaves room for error: the 95% confidence interval for the true accuracy starts at about 78%. Review sorting sent 4 of the 15 items to a person (1 must review, 3 should review). The 11 items accepted automatically had no errors. The score did not drop on news the prompt had never seen, so the rules written on the practice exam carried over.

## A finding: spliced headlines

While filling in the answer key by hand, I noticed that some target-price headlines join two separate facts. The first half names one broker and the second half gives a target price that broker never gave. A reader who stops at the headline credits the price to the wrong broker. I call this a **spliced headline** (標題拼接). At least 3 of the 46 practice items and 2 of the 15 blind-exam items look like this.

Example (headline only):
> 「大摩預言台積法說三套劇本，6 外資同步抬價，目標價喊上 2,700 元」
> ("Morgan Stanley lays out three scenarios for TSMC's earnings call; six foreign brokers raise targets, up to NT$2,700")

In the article, NT$2,700 is the consensus of several foreign brokers. Morgan Stanley gave no target price.

This is a kind of *incongruent headline*, a headline that does not match its article (Chesney et al., 2017). I have not found research on this exact pattern in financial news. A model that reads only the headline makes the same mistake, so Quantclude reads the article body, finds the broker named in the headline, and has code confirm that this broker really gave a target in the text. If it did not, the field stays blank and goes to a person. On the blind exam, the rule-based baseline fell for a spliced headline and took the headline's NT$400 as Morgan Stanley's target. The LLM read the article and found Morgan Stanley's real target, NT$317.

## Progress

- [x] Data pipeline and SQLite database: 10 years (2016–2026) of daily prices, institutional flows and margin data (kept locally, not in this repository)
- [x] Backtesting engine: next-day entry, costs, in-sample and out-of-sample split, Newey-West t-tests, random-pick comparison, Bonferroni correction (private repository)
- [x] Project proposal and concept diagram
- [x] Stage 1: chat interface, knowledge base (RAG) with sources, 20-question retrieval check
- [ ] Stage 2: tools that read results
  - [x] Target-price tool (TSMC pilot)
  - [x] LLM news extraction with code checks, retry and human review
  - [x] Extraction eval on the practice exam, plus controlled experiments
  - [x] Prompt v3 and a frozen 15-item blind exam
  - [x] Blind-exam score for prompt v3: 15 of 15
  - [x] Real-data run of the target-price tool (49 TSMC news items)
  - [x] Target-price tool v2: facts only, interactive charts and filters (first real-data run on 28 November)
  - [x] Tool planning: the model picks one of six tools and code checks every call, with a 12-question exam against a keyword baseline (built on 28 November, tested with a stand-in model; real run pending)
- [ ] Stage 3: self-audit step and a fixed set of test questions
- [ ] Stage 4: project website and demo video

## Run it

1. Install: `pip install -r requirements.txt`
2. API key. On a Mac, copy `secret_keys_example.py` to `secret_keys.py` and paste a free [Groq](https://console.groq.com/keys) key. In Colab, add a secret named `GROQ_API_KEY` (or `Groq`) and turn on notebook access.
3. Open a notebook and run the cells in order:
   - `quantclude.ipynb`: the research assistant. Without a key, set `settings.MODEL = "offline"` to see retrieval only.
   - `extraction_eval.ipynb`: scores the AI against your own answer key.
   - `target_price.ipynb`: charts, filters and the same-day comparison for target-price news.
   - `agent_eval.ipynb`: the 12-question exam for tool planning, AI versus the keyword-rule baseline.
4. Web app: step 8 of `quantclude.ipynb` opens it in Colab, or run `python app.py` on your own computer. It uses a dark theme.

## Files

| Path | What it is |
|---|---|
| `quantclude.ipynb` | Build the knowledge base, check retrieval, open the chat |
| `app.py` | Web app (also for Hugging Face Spaces). Tabs: check a news item, target-price news overview, ask Quantclude (the model picks the tools), how it works |
| `assistant/settings.py` | All settings: model, prompt version, folders, rules |
| `assistant/knowledge.py` | Retrieval: load notes, split by heading, TF-IDF or embeddings |
| `assistant/prompts.py`, `chat.py`, `interface.py` | Persona, prompt building, model call, Gradio interface |
| `assistant/checks.py` | The 20 retrieval questions |
| `assistant/extraction.py` | LLM extraction, code checks, retry, review sorting, rule-based baseline, scoring. Prompt versions v1, v2, v2_rules, v3 |
| `assistant/verify.py` | From a confirmed claim to tool results, plain-language conclusion and Quanclusion |
| `extraction_eval.ipynb` | Accuracy: rules vs LLM first try vs LLM with checks; runs twice and sorts items for review |
| `extraction_experiments.ipynb` | One-change-at-a-time experiments, counting items fixed or broken versus the baseline |
| `fetch_articles.ipynb`, `assistant/fetch_article.py` | Fetch article text from links (code fetches, the LLM only reads). Fetched text stays private |
| `collect_news.ipynb`, `assistant/news_search.py` | Build a candidate list from Google News (titles and links only) and blank answer files |
| `target_price.ipynb`, `assistant/target_price.py` | What happened after each news item: entry price, return to date, target reached or not, filters, same-day comparison |
| `assistant/charts.py` | The two interactive Plotly charts |
| `assistant/agent.py` | Tool planning: tool list, argument checks, the step loop with stop conditions, keyword baseline, evaluation |
| `agent_eval.ipynb`, `data/agent_questions.csv` | 12-question exam for tool planning, with the expected tools written before the run |
| `data/target_price_news.csv` | Hand-labelled answer key for the extraction eval: date, broker, ticker, rating, target, previous target, URL |
| `data/news_table.csv` | Confirmed news table used by the charts and filters (headlines and links only) |
| `archive/` | Version 1 of the target-price tool (my own trading rules and t-tests), kept for private research |
| `knowledge/` | My notes: glossary, method, findings, R course report |
| `knowledge/results/` | Reports generated by my backtesting system (my own statistics) |

## Related work

Tools such as [Vibe-Trading](https://github.com/HKUDS/Vibe-Trading), FinRobot and NL2Quant help users find and backtest strategies, mainly for US and Chinese markets. Some of them also tie answers to tool output, which is a similar approach to mine. Quantclude has a different goal: checking whether a claim holds up. It focuses on Taiwan data, counts every test, scores its own AI against a blind exam and explains results for beginners. No code from these projects is used here.

## Data, privacy and copyright

- This repository contains code, my own computed statistics and a small demo sample only.
- The database, raw third-party data and API keys are not included. Raw market data is never sent to an AI API; only statistics I computed are sent.
- News articles are copyrighted. Full article text is kept private and excluded by `.gitignore`. Only headlines, links and short excerpts appear here.

## AI use

Most code was written together with Claude under my direction. I chose the research questions and requirements, filled in every answer key by hand, ran everything myself, traced data errors and checked the results. The spliced-headline finding came from my own hand labelling.

## References

- Chesney, S., Liakata, M., Poesio, M., & Purver, M. (2017). Incongruent headlines: Yet another way to mislead your readers. *Proceedings of the 2017 EMNLP Workshop: Natural Language Processing meets Journalism*, 56–61. https://aclanthology.org/W17-4210/
- Bradshaw, M. T., Brown, L. D., & Huang, K. (2013). Do sell-side analysts exhibit differential target price forecasting ability? *Review of Accounting Studies*, 18(4), 930–955. A US study in which 64% of 12-month targets were reached at some point within the year. My tool counts a target as reached the same way.

## Disclaimer

For research and learning only. Not investment advice.
