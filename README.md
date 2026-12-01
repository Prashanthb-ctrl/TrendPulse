# ⚡ TrendPulse AI: Intelligent Trending Topics Chatbot

TrendPulse AI discovers trending topics from live news feeds, scores them, analyses sentiment, and summarises
articles. Its AI chatbot can answer general questions and use loaded news articles as optional context for
TrendPulse questions; it does not browse the web or fabricate article sources.

## Features
- **Live trending dashboard**: topics, categories, trend score, growth, headlines, sources and dates
- **AI chatbot**: general-purpose answers, recent chat history, and optional context from relevant news articles
- **AI explainer**: Beginner, 5 key points, Pros & cons, Future possibilities, Quiz me
- **Trend explorer**: search, category and date filters, source filters, topic comparison, recommendations
- **Sentiment and analytics**: positive/neutral/negative distribution, per-article sentiment, Plotly charts, similar-article detection
- **Daily digest**: top topics, headlines, AI/tech developments, emerging topics
- **Bookmarks**: save topics and articles to SQLite, view and remove them
- **Demo mode**: runs fully offline with clearly labelled sample data

## Architecture
```
app.py                  Streamlit UI (pages, charts, chat)
modules/news_fetcher.py RSS + NewsAPI fetching, demo fallback, error handling
modules/nlp.py          Preprocessing, categories, keywords, sentiment, summaries, trend scoring
modules/chatbot.py      General AI answers, article retrieval/context, explainer modes
database/db_manager.py  SQLite bookmarks (parameterised queries)
data/demo_news.json     Sample articles for demo mode
assets/style.css        Light indigo-and-sage theme
.streamlit/config.toml  Static asset serving for the installable web app
static/                 PWA manifest and app icons
```

## Technologies
Python 3.11+, Streamlit, Plotly, pandas, NumPy, scikit-learn (TF-IDF, cosine similarity), Requests, SQLite, python-dotenv.

## Deploy and install the web app
Deploy the `main` branch on Render using the included `render.yaml` Blueprint. After deployment, open the Render URL in Chrome or Edge and use the browser menu to install TrendPulse. On iPhone or iPad, open it in Safari, tap **Share**, then **Add to Home Screen**. An internet connection is required; the app does not cache news for offline use.

The free Render service may sleep when idle and take a little time to wake. Its temporary SQLite database can reset when the service restarts.

## Setup on Windows (VS Code)
Open the project folder in VS Code, then open a terminal (Ctrl + `) and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Then select the interpreter: Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`.
The app opens at http://localhost:8501.

## Configuration
Edit `.env` (never commit it):

| Variable | Purpose |
|---|---|
| `DATA_MODE` | `auto` (live, fall back to demo), `live`, or `demo` |
| `NEWS_API_KEY` | Optional NewsAPI key, adds more sources |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | OpenAI-compatible LLM for general answers; article-based fallback without a key |
| `TRENDPULSE_DB` | Optional SQLite file path |

RSS feeds need no key. Without an LLM key, the dashboard and article-based chatbot still work, but general AI
answers are unavailable. For Render, add `LLM_API_KEY` under the service's private environment variables;
never commit the key to the repository.

## Screenshots
dashboards | ai chatbots | trending in AI |

## Troubleshooting
- **PowerShell blocks activation**: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
- **"No articles available"**: check your connection, or set `DATA_MODE=demo`.
- **Some feeds show warnings**: a single feed being down is handled; the rest still load.
- **Plotly or sklearn import errors**: re-run `pip install -r requirements.txt` inside the activated `.venv`.
- **Old data after changing code**: click "Refresh news" in the sidebar.

## Future enhancements
- Swap `sentiment()` for a Hugging Face transformer (the function boundary is already in place)
- Sentence-embedding retrieval in place of TF-IDF
- Scheduled background refresh and a persistent article store
- Authentication and per-user bookmarks

## Security notes
API keys live only in `.env`, which is git-ignored. All SQL uses parameter binding. Dynamic text is HTML-escaped
before rendering, and only http(s) links are rendered as clickable.
