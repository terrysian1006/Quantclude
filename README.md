# Quantclude

**English** | [繁體中文](README.zh-TW.md)

*Let the data conclude.*

Quantclude is a skeptical AI research assistant for the Taiwan stock market. It reads financial news and my own backtest reports, checks every number against the source with code, and explains the result in plain Chinese. It does not trade and does not recommend stocks.

**Status: in progress (November 2026).** A self-initiated project that is also my final project for a Generative AI course.

## Why I built it

- Friends, TV programs and social media pass around stock-picking rules and analyst target prices that most people cannot test.
- General-purpose AI tools can make up numbers when asked to judge a strategy or a news story.
- In my own backtesting system, 9 popular short-term strategies across 5 holding periods on about 1,100 TWSE-listed stocks gave 45 combinations, and none beat the market after costs. I wanted an assistant that checks the next claim the same careful way.

## Design principles

1. **AI reads, code checks, a person decides.** The model reads text and proposes answers. Code confirms each number appears in the source. Anything uncertain goes to me for review.
2. **Numbers come from tools, not from the model.** Explanations may only use numbers returned by my own code.
3. **Every test is counted.** A test registry records how many versions and combinations were tried, so the significance threshold rises with them.
4. **Measured, not assumed.** AI accuracy is scored against a hand-labelled answer key. Practice scores and blind-exam scores are reported separately.
5. **Written for beginners**, in plain Chinese.

Each answer ends with a short code-checked credibility checklist called a *Quanclusion*.

## What it does now

### 1. Research assistant (RAG)
A Gradio chat that answers questions about my notes and backtest reports, with cited sources. A fixed set of 20 questions checks that retrieval finds the right file.

### 2. Analyst target-price check (pilot: TSMC)
From a news item to a verdict:

1. An LLM extracts broker, stock, rating, target price and previous target from Chinese news.
2. Code checks every value against the original text. If a check fails, the model is asked to try again (reflection).
3. Each item is sorted into *must review*, *should review* or *accept*. Items the model is unsure about, such as a stock it had to guess, always go to a person.
4. The tool computes: did the stock reach the target within 365 days, how did it do against 0050 after the news, and what if you had traded on the news.
5. The LLM explains using only those tool numbers. A Quanclusion checklist closes the answer.

### 3. Measuring the AI (eval)
The extraction step is scored against an answer key I filled in by hand.

**Practice exam** (24 scored items out of 46 collected; also used to improve the prompt, so these scores are optimistic):

| Version | Fully correct items |
|---|---|
| Rule-based baseline (no AI) | 37.5% |
| LLM, prompt v1 | 83.3% |
| LLM, prompt v2 (rules written after seeing v1's mistakes) | 91.7% |

**Controlled experiments** changed one thing at a time: temperature 0 vs 0.7, with or without examples in the prompt, a smaller model. Every setting scored 21 to 22 of 24. One item is about 4 percentage points, the same as the gap between two runs of an unchanged setup, so no setting was clearly better. Two runs at temperature 0.7 matched on 23 of 24 items. Removing the examples did not hurt, so the rules carry the work.

**Prompt v3** adds one rule: if the article never names the stock, leave the ticker blank and write any guess, with a reason, in a separate *uncertain* field. Code then sends the item to a person instead of retrying.

**Blind exam** (15 new items: 10 TSMC and 5 Hon Hai, scored separately): filled in by hand before the AI saw it, checked item by item by Claude as a second reader (every final answer was my decision), then frozen. Each prompt version runs on it once. *Score pending.*

## A finding: spliced headlines

While filling in the answer key by hand, I noticed that some target-price headlines join two separate facts. The first half names one broker and the second half gives a target price that broker never gave. A reader who stops at the headline credits the price to the wrong broker. I call this a **spliced headline** (標題拼接). At least 3 of the 46 practice items look like this.

Example (headline only):
> 「大摩預言台積法說三套劇本，6 外資同步抬價，目標價喊上 2,700 元」
> ("Morgan Stanley lays out three scenarios for TSMC's earnings call; six foreign brokers raise targets, up to NT$2,700")

In the article, NT$2,700 is the consensus of several foreign brokers. Morgan Stanley gave no target price.

This is a kind of *incongruent headline*, a headline that does not match its article (Chesney et al., 2017). I have not found research on this exact pattern in financial news. A model that reads only the headline makes the same mistake, so Quantclude reads the article body, finds the broker named in the headline, and has code confirm that this broker really gave a target in the text. If it did not, the field stays blank and goes to a person. The blind exam tags these items so their share can be counted.

## Progress

- [x] Data pipeline and SQLite database: 10 years (2016–2026) of daily prices, institutional flows and margin data (kept locally, not in this repository)
- [x] Backtesting engine: next-day entry, costs, in-sample and out-of-sample split, Newey-West t-tests, random-pick comparison, Bonferroni correction (private repository)
- [x] Project proposal and concept diagram
- [x] Stage 1: chat interface, knowledge base (RAG) with sources, 20-question retrieval check
- [ ] Stage 2: tools that read results
  - [x] Target-price tool (TSMC pilot), tested on synthetic data so far
  - [x] LLM news extraction with code checks, retry and human review
  - [x] Extraction eval on the practice exam, plus controlled experiments
  - [x] Prompt v3 and a frozen 15-item blind exam
  - [ ] Blind-exam score for prompt v3
  - [ ] Real-data run of the target-price tool
- [ ] Stage 3: self-audit step and a fixed set of test questions
- [ ] Stage 4: project website and demo video

## Run it

1. Install: `pip install -r requirements.txt`
2. API key. On a Mac, copy `secret_keys_example.py` to `secret_keys.py` and paste a free [Groq](https://console.groq.com/keys) key. In Colab, add a secret named `GROQ_API_KEY` (or `Groq`) and turn on notebook access.
3. Open a notebook and run the cells in order:
   - `quantclude.ipynb`: the research assistant. Without a key, set `settings.MODEL = "offline"` to see retrieval only.
   - `extraction_eval.ipynb`: scores the AI against your own answer key.
   - `target_price.ipynb`: the target-price check.

## Files

| Path | What it is |
|---|---|
| `quantclude.ipynb` | Build the knowledge base, check retrieval, open the chat |
| `app.py` | Web app (also for Hugging Face Spaces). Tabs: check a news item, ask the assistant, how it works |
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
| `target_price.ipynb`, `assistant/target_price.py` | Target-price calculations and the test registry |
| `data/target_price_news.csv` | Small hand-labelled sample: date, broker, ticker, rating, target, previous target, URL |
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
