# ⚡ TrendPulse AI: Intelligent Trending Topics Chatbot

TrendPulse AI discovers trending topics from live news feeds, scores them, analyses sentiment, summarises
articles, and lets you ask a grounded chatbot questions about what is happening. It never invents news:
every answer is built from the articles it loaded and links to their sources.

## Features
- **Live trending dashboard**: topics, categories, trend score, growth, headlines, sources and dates
- **Grounded AI chatbot**: TF-IDF retrieval, chat history, context-aware follow-ups, honest "not found" replies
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
modules/chatbot.py      Retrieval, grounded answers, explainer modes, optional LLM
database/db_manager.py  SQLite bookmarks (parameterised queries)
data/demo_news.json     Sample articles for demo mode
assets/style.css        Dark glassmorphism theme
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
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | Optional OpenAI-compatible LLM for phrasing answers |
| `TRENDPULSE_DB` | Optional SQLite file path |

RSS feeds need no key. Without any keys, the app still works, using RSS or demo data.

## Screenshots
"C:\Users\Vishnu\Pictures\Screenshots\Screenshot 2026-11-30 222903.png"
"C:\Users\Vishnu\Pictures\Screenshots\tr.png"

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
