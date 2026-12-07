# Quantclude

**English** | [繁體中文](README.zh-TW.md)

Quantclude is an AI research assistant that checks analyst target-price news on Taiwan stocks. It reads financial news and my research notes, checks with code that every number really appears in the source, and explains the results in plain language. It does not trade and does not recommend stocks.

**Status: in progress (December 2026).** A self-initiated project that is also my final project for a Generative AI course.

> For academic research and learning only. Not investment advice. See the [legal notice](#legal-notice) at the end.

## Contents

- [Why I built it](#why-i-built-it)
- [Design principles](#design-principles)
- [What it does now](#what-it-does-now)
  - [1. Research assistant (RAG)](#1-research-assistant-rag)
  - [2. Analyst target-price check (pilot: TSMC)](#2-analyst-target-price-check-pilot-tsmc)
  - [3. Ask Quantclude: the model picks the tools](#3-ask-quantclude-the-model-picks-the-tools)
  - [4. Measuring the AI (eval)](#4-measuring-the-ai-eval)
- [A finding: spliced headlines](#a-finding-spliced-headlines)
- [Progress](#progress)
- [Run it](#run-it)
- [Files](#files)
- [Related work](#related-work)
- [Data, privacy and copyright](#data-privacy-and-copyright)
- [Legal issues for tools like this](#legal-issues-for-tools-like-this)
- [AI use](#ai-use)
- [References](#references)
- [Legal notice](#legal-notice)

## Why I built it

- Friends, TV programs and social media pass around stock target prices that most people cannot check for themselves.
- General-purpose AI tools can make up numbers when asked whether a news story was right.
- I wanted to know what actually happened after target-price news came out: did the stock reach the target, and how did buying after the news compare with buying 0050 on the same day?

So I built an assistant that checks every news item with the same method and explains the results in plain language.

## Design principles

1. **AI reads, code checks, a person decides.** The model reads text and proposes answers. Code confirms each number appears in the source. Anything uncertain goes to me for review.
2. **Numbers come from tools, not from the model.** Explanations may only use numbers returned by my own code.
3. **Facts, not my own strategies.** The target-price tool applies one fixed method to every news item and shows what happened next. It has no trading rules of my own and no significance tests, so anyone can check it.
4. **Measured, not assumed.** AI accuracy is scored against a hand-labelled answer key. Practice scores and blind-exam scores are reported separately.
5. **Written for beginners**, in plain Chinese.

Each answer ends with a short code-checked credibility checklist called a *Quanclusion*.

## What it does now

### 1. Research assistant (RAG)
Answers questions about my research notes, with cited sources. A fixed set of 20 questions checks that retrieval finds the right file. In the web app, searching the notes is now one of the tools that *Ask Quantclude* can choose (section 3).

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

These are only facts about a period when TSMC rose sharply. Most of the news is from 2026, and many items are less than a year old. Several brokers often change their targets after the same earnings call, so the dates cluster and overlap. The results therefore do not represent other periods and cannot show which broker is more accurate. Full report: `knowledge/results/TARGET_PRICE_REPORT.md`.

The first version also tested trading rules of my own against 0050. I removed them from the public tool because those rules were my own assumptions.

### 3. Ask Quantclude: the model picks the tools
One question box in the web app. The model plans which tools to use, up to four steps, from six: search my notes, fetch an article from a link, read a pasted news item, verify a claim, list what happened after target-price news, and compare with other assets bought on the same day.

- **Code checks every tool call before it runs.** The stock and broker must be in the news table, dates cannot be in the future, and ratings must come from a fixed list. A bad call gets one retry; after that the run stops and says why.
- **A person confirms before verifying.** After reading a news item, Quantclude stops and shows what it extracted. I can correct the fields, then it continues.
- **The answer is checked too.** It may only use numbers from tool results, each cited as [tool n], and is checked for prediction words. If it fails, the model rewrites it once (reflection). A Quanclusion checklist closes it.
- If the model cannot be reached, a keyword-rule planner takes over, so the app still works offline.

The exam has 12 questions whose expected tools were written before any run (`data/agent_questions.csv`). Each is scored on the first step, the tool order, the arguments, finishing within the step limit, and whether the answer passes the checks, against the keyword-rule baseline. From 30 November to 2 December I ran it 5 times with a real model (Groq gpt-oss-120b), two runs per version; the table lists the 4 runs after the first fixes. The keyword rules were written on these same 12 questions, so their score is optimistic:

| Version | First step right | Answer passed the checks | Same tools in both runs |
|---|---|---|---|
| 1 Dec morning, after the first round of fixes | 11 and 12 of 12 | 10 and 12 of 12 | 9 of 12 |
| 1 Dec evening, date handling fixed and format logging added | 10 and 10 of 12 | 11 and 11 of 12 | 10 of 12 |
| 2 Dec early morning, plain text accepted as the answer, direct Groq call, "method questions check the notes first" | 11 and 11 of 12 | 10 and 11 of 12 | 10 of 12 |
| 2 Dec noon, empty replies re-asked, date check fixed | 11 and 12 of 12 | 12 and 11 of 12 | 11 of 12 |
| Keyword rules | 12 of 12 | 12 of 12 | n/a |

- With only 12 questions, one question is about 8 percentage points, so the differences between versions are within run-to-run noise.
- The answer check works: it blocked figures the model computed or made up (33%, 1045, 2280), and share prices the model wrote from memory (1045, 1065, 2300). The tools never returned any of these numbers.
- The most common problem was format. After a tool result, the model often answered in plain text instead of the required JSON, so plain text after a tool call is now taken as the answer and still checked. The other problem was empty replies: the model stopped normally, well under its token limit, but put no answer in the reply, so empty replies are now re-asked. Format problems fell from 15 to 3, and the latest run had one empty reply, recovered on the second ask.
- The check itself can be wrong: two answers wrote dates with a non-breaking hyphen, which my check did not recognise, so correct answers were blocked. This is fixed.
- These 12 questions have been used for 5 rounds of prompt tuning, so they are now a practice exam and will not be used for tuning again. A fair score needs a new blind exam written before the next run.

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

- [x] Project proposal and concept diagram
- [x] Stage 1: chat interface, knowledge base (RAG) with sources, 20-question retrieval check
- [x] Stage 2: tools that read results
  - [x] Target-price tool (TSMC pilot)
  - [x] LLM news extraction with code checks, retry and human review
  - [x] Extraction eval on the practice exam, plus controlled experiments
  - [x] Prompt v3 and a frozen 15-item blind exam
  - [x] Blind-exam score for prompt v3: 15 of 15
  - [x] Real-data run of the target-price tool (49 TSMC news items)
  - [x] Target-price tool v2: facts only, interactive charts and filters (first real-data run on 28 November)
  - [x] Tool planning: the model picks from six tools and code checks every call, with a 12-question exam against a keyword baseline (built on 28 November; 5 real-model runs from 30 November to 2 December, scores in section 3)
- [ ] Stage 3: self-review and new exams
  - [ ] A new blind exam for tool planning (questions and expected tools written and frozen first; each version runs once)
  - [ ] A second AI as reviewer, looking for unsupported claims in the answer; about 10 deliberately leading questions to count errors before and after adding it
  - [ ] Checking news against Bloomberg's broker target-price records: how many days the news lags the broker record, and how many target changes the news never reported (not run yet; only statistics I compute will be published)
- [ ] Stage 4: project website and demo video; once the repository is public, Colab will download the project straight from GitHub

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
| `AGENTS.md` (and `CLAUDE.md`, a pointer to it) | Rules for AI coding assistants working on this project: what not to touch, how AI and code split the work, how to add tools and run evals |
| `quantclude.ipynb` | Build the knowledge base, check retrieval, open the chat |
| `app.py` | Web app (also for Hugging Face Spaces). Tabs: check a news item, target-price news overview, ask Quantclude (the model picks the tools), how it works |
| `assistant/settings.py` | All settings: model, prompt version, folders, rules |
| `assistant/knowledge.py` | Retrieval: load notes, split by heading, TF-IDF or embeddings |
| `assistant/prompts.py`, `chat.py`, `interface.py` | Persona, prompt building, model call (tool planning calls Groq directly and records the finish reason and token use), Gradio interface |
| `assistant/checks.py` | The 20 retrieval questions |
| `assistant/extraction.py` | LLM extraction, code checks, retry, review sorting, rule-based baseline, scoring. Prompt versions v1, v2, v2_rules, v3 |
| `assistant/verify.py` | From a confirmed claim to tool results, plain-language conclusion and Quanclusion |
| `extraction_eval.ipynb` | Accuracy: rules vs LLM first try vs LLM with checks; runs twice and sorts items for review |
| `extraction_experiments.ipynb` | One-change-at-a-time experiments, counting items fixed or broken versus the baseline |
| `fetch_articles.ipynb`, `assistant/fetch_article.py` | Fetch article text from links (code fetches, the LLM only reads). Fetched text stays private. Yahoo and the United Daily News group do not allow this, so the code skips them and asks you to paste the text |
| `collect_news.ipynb`, `assistant/news_search.py` | Build a candidate list from Google News (titles and links only) and blank answer files |
| `target_price.ipynb`, `assistant/target_price.py` | What happened after each news item: entry price, return to date, target reached or not, filters, same-day comparison |
| `assistant/charts.py` | The two interactive Plotly charts |
| `assistant/agent.py` | Tool planning: tool list, argument checks, the step loop with stop conditions, keyword baseline, evaluation |
| `agent_eval.ipynb`, `data/agent_questions.csv` | 12-question exam for tool planning, with the expected tools written before the run |
| `data/target_price_news.csv` | Hand-labelled answer key for the extraction eval: date, broker, ticker, rating, target, previous target, URL |
| `data/news_table.csv` | Confirmed news table used by the charts and filters (headlines and links only) |
| `knowledge/` | Knowledge base (8 files): glossary, findings, about Quantclude, R course report, method, news-reading rules, data access and licensing |
| `knowledge/results/` | Reports generated by the tools: the target-price report (my own statistics) |

## Related work

Tools such as [Vibe-Trading](https://github.com/HKUDS/Vibe-Trading), FinRobot and NL2Quant help users find and backtest strategies, mainly for US and Chinese markets. Some of them also tie answers to tool output, which is a similar approach to mine. Quantclude has a different goal: checking whether a claim holds up. It focuses on Taiwan data, counts every test, scores its own AI against a blind exam and explains results for beginners. No code from these projects is used here.

## Data, privacy and copyright

- This repository contains code, my own computed statistics and a small demo sample only.
- The database, raw third-party data and API keys are not included. Raw market data is never sent to an AI API; only statistics I computed are sent.
- News articles are copyrighted. Full article text is kept private and excluded by `.gitignore`. Only headlines, links and short excerpts appear here.

## Legal issues for tools like this

> Work in progress; I will keep refining this section.

More and more tools use AI to read news, look up prices and answer investment questions. Below are legal issues such tools commonly run into, not only Quantclude. This is my own summary under Taiwan law, not legal advice; rules differ by country and may change.

| Issue | When it comes up | Possibly relevant rules (Taiwan) | What Quantclude does |
|---|---|---|---|
| Investment advice | The tool tells users which stock to buy or whether a target price is reasonable, especially when it charges fees or earns ad revenue | Securities Investment Trust and Consulting Act: giving paid analysis or recommendations on securities requires a licence | Shows only what happened, gives no buy or sell advice; the checklist blocks words such as "certainly" or "guaranteed" |
| False information | The AI invents a target price or misstates news about a company, and it is published | Securities and Exchange Act: spreading rumours or false information to affect prices is prohibited; Criminal Code offences against reputation and credit | Numbers come only from tools; code checks the AI's quotes against the source; a person confirms the extraction before anything is computed |
| Automated web access | A program downloads news or database content in bulk | Website terms of use (contract); Criminal Code offences on computer misuse; Fair Trade Act (free-riding on others' efforts). robots.txt is not law, but it shows what a site wants | Skips sites whose terms ban automated access; identifies itself honestly; reads one URL at a time; never bypasses paywalls or logins |
| News copyright | Storing, publishing or sending full news articles to an AI | Copyright Act: copying and making available need permission, and fair use is case by case; news reports that convey only facts are not protected, but most articles have creative expression | Publishes only headlines, links and two or three sentence excerpts; full text stays on my own computer |
| Database licences | Exporting school or paid database data, publishing it, or giving it to an AI | Licence contracts, often stricter than copyright law; the selection and arrangement of data may be a protected compilation | Raw data stays in the licensed environment; only my own statistics leave, with the source cited |
| Personal data | Text or screenshots pasted by users contain personal data and go to an AI service abroad | Personal Data Protection Act: collection, processing, use and cross-border transfer | No accounts and no personal data collected; users are reminded not to enter personal or licence-restricted data |
| AI provider terms | Model providers restrict some uses or keep user inputs | Each API's terms of service and usage policies | Positioned as a research and teaching tool, with conclusions left to people; licence-restricted data is never sent to an AI |
| Trademarks and names | The interface or reports use broker or data vendor names or logos in a way that suggests a partnership | Trademark Act; Fair Trade Act | Uses names only to describe news content and cite sources, uses no logos, and states there is no affiliation |

One thing I learned: many questions are not "can this be built?" but "do the rules allow this use?" Automatically feeding full news articles to an AI is technically easy, yet the two sites with the most news both restrict it. So tools like this should treat data licensing as a design constraint from the start, not as a disclaimer added at the end.

## AI use

Most code was written together with Claude under my direction. I chose the research questions and requirements, filled in every answer key by hand, ran everything myself, traced data errors and checked the results. The spliced-headline finding came from my own hand labelling.

## References

- Chesney, S., Liakata, M., Poesio, M., & Purver, M. (2017). Incongruent headlines: Yet another way to mislead your readers. *Proceedings of the 2017 EMNLP Workshop: Natural Language Processing meets Journalism*, 56–61. https://aclanthology.org/W17-4210/
- Bradshaw, M. T., Brown, L. D., & Huang, K. (2013). Do sell-side analysts exhibit differential target price forecasting ability? *Review of Accounting Studies*, 18(4), 930–955. A US study in which 64% of 12-month targets were reached at some point within the year. My tool counts a target as reached the same way.

## Legal notice

This project is for academic research and learning only. Nothing in it, including explanations written by the AI, is investment advice. The full legal notice (not investment advice, the nature of AI output, data sources and licences, how data is collected, copyright and trademarks, privacy, limitation of liability) is in [LEGAL.md](LEGAL.md) ([繁體中文](LEGAL.zh-TW.md)), and can also be opened at the bottom of the web app.
