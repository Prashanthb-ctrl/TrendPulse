"""TrendPulse AI - Streamlit entry point.   Run with:  streamlit run app.py"""
import html
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # must run before modules read environment variables

from database.db_manager import add_bookmark, init_db, list_bookmarks, remove_bookmark  # noqa: E402
from modules.chatbot import MODES, answer, explain  # noqa: E402
from modules.news_fetcher import get_articles  # noqa: E402
from modules.nlp import CATEGORIES, compute_trends, enrich, similar_pairs, summarize, topic_articles  # noqa: E402

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="TrendPulse AI", page_icon="⚡", layout="wide")
st.html(
    """
    <script>
    (() => {
      const appBase = new URL(".", location.href).pathname;
      const documents = [document];
      if (window.top !== window) documents.push(window.top.document);

      for (const appDocument of documents) {
        let manifest = appDocument.querySelector('link[rel="manifest"]');
        if (!manifest) {
          manifest = appDocument.createElement("link");
          manifest.rel = "manifest";
          appDocument.head.appendChild(manifest);
        }
        manifest.href = `${appBase}app/static/manifest.webmanifest`;

        if (!appDocument.querySelector('link[rel="apple-touch-icon"]')) {
          const icon = appDocument.createElement("link");
          icon.rel = "apple-touch-icon";
          icon.href = `${appBase}app/static/icon-192.png`;
          appDocument.head.appendChild(icon);
        }

        if (!appDocument.querySelector('meta[name="apple-mobile-web-app-capable"]')) {
          const capable = appDocument.createElement("meta");
          capable.name = "apple-mobile-web-app-capable";
          capable.content = "yes";
          appDocument.head.appendChild(capable);
        }
      }
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
init_db()

DATA_MODE = os.getenv("DATA_MODE", "auto").lower()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
LLM_ON = bool(os.getenv("LLM_API_KEY", "").strip())
PALETTE = {"Positive": "#39836c", "Neutral": "#748198", "Negative": "#c45d68"}
PAGES = ["Dashboard", "AI Chat", "Trend Explorer", "Sentiment & Analytics",
         "Daily Digest", "Bookmarks", "About the Score"]


def esc(text):
    return html.escape(str(text or ""))


def safe_url(url):
    return url if str(url).startswith(("http://", "https://")) else "#"


def style_fig(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#526078",
                      colorway=["#6377c2", "#5a9a8d", "#c89d58", "#8b7bc0", "#ce7d88", "#5a97a8"],
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


@st.cache_data(ttl=900, show_spinner=False)
def load_articles(mode, api_key):
    articles, data_mode, errors = get_articles(mode, api_key)
    return enrich(articles), data_mode, errors


def headline(a, key):
    c1, c2 = st.columns([12, 1])
    c1.markdown(
        f"<div class='glass'><a href='{esc(safe_url(a['url']))}' target='_blank'><b>{esc(a['title'])}</b></a><br>"
        f"<span class='muted'>{esc(a['source'])} · {a['published']:%d %b %Y %H:%M} UTC · "
        f"{esc(a['category'])} · sentiment {esc(a['sentiment'])}</span></div>",
        unsafe_allow_html=True)
    if c2.button("🔖", key=key, help="Bookmark this article"):
        add_bookmark("article", a["url"] or a["title"], a["title"], a["url"])
        st.toast("Article bookmarked")


def trend_card(r, key):
    c1, c2 = st.columns([12, 1])
    g = int(r.growth)
    arrow, tone = ("▲", "up") if g > 0 else ("▼", "down") if g < 0 else ("▬", "flat")
    c1.markdown(
        f"<div class='glass trend'><div><span class='pill'>{esc(r.category)}</span>"
        f"<h4>{esc(r.topic.title())}</h4>"
        f"<span class='muted'>{int(r.mentions)} articles · {int(r.sources)} sources · "
        f"sentiment {r.sentiment:+.2f}</span></div>"
        f"<div class='right'><div class='score'>{r.score:.0f}<small>/100</small></div>"
        f"<div class='growth {tone}'>{arrow} {g:+d}%</div></div></div>",
        unsafe_allow_html=True)
    if c2.button("🔖", key=key, help="Bookmark this topic"):
        add_bookmark("topic", r.topic, r.topic.title())
        st.toast("Topic bookmarked")


def page_dashboard(articles, trends):
    st.title("Live Trending Dashboard")
    st.caption("Trend scores are application-defined, not official popularity metrics.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trending topics", len(trends))
    c2.metric("Articles analysed", len(articles))
    c3.metric("Top trend", trends["topic"].iloc[0].title() if not trends.empty else "—")
    c4.metric("Sources", len({a["source"] for a in articles}))

    category = st.selectbox("Category", ["All"] + CATEGORIES)
    view = trends if category == "All" else trends[trends["category"] == category]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Trending topics")
        if view.empty:
            st.info("No trending topics in this category yet.")
        for i, r in enumerate(view.head(6).itertuples()):
            trend_card(r, key=f"tc_{i}")
    with right:
        st.subheader("Trend score ranking")
        if not view.empty:
            chart = view.head(8).sort_values("score").assign(Topic=lambda d: d["topic"].str.title())
            fig = px.bar(chart, x="score", y="Topic", orientation="h", color="category")
            st.plotly_chart(style_fig(fig), use_container_width=True)

    st.subheader("Latest headlines")
    shown = articles if category == "All" else [a for a in articles if a["category"] == category]
    for i, a in enumerate(sorted(shown, key=lambda x: x["published"], reverse=True)[:10]):
        headline(a, key=f"hl_{i}")


def page_chat(articles, trends):
    st.title("AI Chatbot")
    st.caption("Ask general questions or ask about trends. News answers use loaded articles; the chatbot does not browse the web.")
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("last_topic", None)
    top = trends["topic"].tolist()[:2] if not trends.empty else []
    prompts = [
        "What is trending today?",
        "Summarize the latest news",
        f"What are the risks and benefits of {top[0]}?" if top else "What are the risks and benefits?",
        f"Compare {top[0]} and {top[1]}" if len(top) == 2 else "Compare two topics",
    ]
    picked = None
    for i, (col, label) in enumerate(zip(st.columns(len(prompts)), prompts)):
        if col.button(label, key=f"qp_{i}", use_container_width=True):
            picked = label

    with st.expander("🧠 AI Explainer"):
        if trends.empty:
            st.info("Need more articles before topics can be explained.")
        else:
            c1, c2, c3 = st.columns([2, 2, 1])
            topic = c1.selectbox("Topic", trends["topic"].tolist(), format_func=str.title)
            mode = c2.selectbox("Mode", MODES)
            if c3.button("Explain", use_container_width=True):
                res = explain(mode, topic, articles)
                ss.messages.append({"role": "user", "content": f"Explain **{topic.title()}** ({mode})"})
                ss.messages.append({"role": "assistant", "content": res["text"], "sources": res["sources"]})
                ss.last_topic = topic

    prompt = picked or st.chat_input("Ask anything, or ask about current trends", max_chars=MAX_CHARS)
    if prompt:
        history = list(ss.messages)
        ss.messages.append({"role": "user", "content": prompt})
        res = answer(prompt, articles, trends, ss.last_topic, history)
        ss.last_topic = res["topic"] or ss.last_topic
        ss.messages.append({"role": "assistant", "content": res["text"], "sources": res["sources"]})
    ss.messages = ss.messages[-40:]

    if st.button("Clear chat"):
        ss.messages, ss.last_topic = [], None
        st.rerun()
    st.caption(f"Answer engine: {'general AI with article context' if LLM_ON else 'article-based answers; configure LLM_API_KEY for general AI'}")
    for m in ss.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "⚡"):
            st.markdown(m["content"])
            if m.get("sources"):
                links = " · ".join(f"[{s['source']}]({safe_url(s['url'])})" for s in m["sources"][:4])
                st.caption(f"Sources: {links}")


def page_explorer(articles, trends):
    st.title("Trend Explorer")
    c1, c2, c3 = st.columns([3, 2, 2])
    query = c1.text_input("Search", placeholder="e.g. chip, ransomware", max_chars=80).strip().lower()
    cats = c2.multiselect("Categories", CATEGORIES)
    window = c3.selectbox("Date range", ["Last 24 hours", "Last 3 days", "Last 7 days", "All loaded"])
    hours = {"Last 24 hours": 24, "Last 3 days": 72, "Last 7 days": 168, "All loaded": None}[window]
    now = datetime.now(timezone.utc)
    filtered = [a for a in articles
                if (not cats or a["category"] in cats)
                and (hours is None or (now - a["published"]).total_seconds() <= hours * 3600)
                and (not query or query in a["text"].lower())]
    chosen = st.multiselect("Explore sources", sorted({a["source"] for a in filtered}))
    if chosen:
        filtered = [a for a in filtered if a["source"] in chosen]

    st.subheader(f"{len(filtered)} matching article(s)")
    ft = compute_trends(filtered) if len(filtered) >= 2 else pd.DataFrame()
    if ft.empty:
        st.info("Not enough matching articles to rank topics. Widen the filters.")
    else:
        st.dataframe(
            ft[["topic", "category", "score", "mentions", "sources", "growth", "sentiment"]]
            .assign(topic=lambda d: d["topic"].str.title()),
            use_container_width=True, hide_index=True)
        st.subheader("Topic details & comparison")
        names = ft["topic"].tolist()
        d1, d2 = st.columns(2)
        ta = d1.selectbox("Topic A", names, key="topic_a")
        tb = d2.selectbox("Topic B", names, index=min(1, len(names) - 1), key="topic_b")
        for col, t in ((d1, ta), (d2, tb)):
            with col:
                row = ft[ft["topic"] == t].iloc[0]
                st.metric(t.title(), f"{row['score']:.1f} / 100", f"{int(row['growth']):+d}% mention change")
                for art in sorted(topic_articles(t, filtered), key=lambda x: x["published"], reverse=True)[:4]:
                    st.markdown(f"- [{art['title']}]({safe_url(art['url'])}) · {art['source']}")

    st.subheader("Personalised recommendations")
    interests = st.multiselect("Your interests", CATEGORIES, key="interests")
    extra = st.text_input("Extra keywords (comma separated)", max_chars=120, key="extra")
    words = [w.strip().lower()[:40] for w in extra.split(",") if w.strip()][:10]
    if not interests and not words:
        st.caption("Pick categories or keywords to see recommendations.")
    elif trends.empty:
        st.info("Not enough articles to recommend topics yet.")
    else:
        mask = trends.apply(lambda r: r["category"] in interests or any(w in r["topic"] for w in words), axis=1)
        picks = trends[mask].head(5)
        if picks.empty:
            st.info("No current trends match those interests. Try broader keywords.")
        for _, r in picks.iterrows():
            why = r["category"] if r["category"] in interests else "keyword match"
            st.markdown(f"- **{r['topic'].title()}** · score {r['score']} · {why}")


def page_analytics(articles, trends):
    st.title("Sentiment & Analytics")
    df = pd.DataFrame([{k: a[k] for k in ("title", "source", "category", "published", "sentiment", "sentiment_score")}
                       for a in articles])
    counts = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    pct = (counts / counts.sum() * 100).round(1)
    for col, label in zip(st.columns(3), ["Positive", "Neutral", "Negative"]):
        col.metric(label, f"{pct[label]}%", f"{counts[label]} article(s)")

    a, b = st.columns(2)
    a.plotly_chart(style_fig(px.pie(names=counts.index, values=counts.values, hole=0.55,
                                    title="Sentiment distribution", color=counts.index,
                                    color_discrete_map=PALETTE)), use_container_width=True)
    cat = df["category"].value_counts().reset_index()
    cat.columns = ["category", "articles"]
    b.plotly_chart(style_fig(px.bar(cat, x="category", y="articles", color="category",
                                    title="Category distribution")), use_container_width=True)

    c, d = st.columns(2)
    activity = df.assign(bucket=df["published"].dt.floor("6h")).groupby("bucket").size().reset_index(name="articles")
    c.plotly_chart(style_fig(px.line(activity, x="bucket", y="articles", markers=True,
                                     title="News activity (6-hour buckets)")), use_container_width=True)
    if not trends.empty:
        chart = trends.head(10).assign(topic=lambda x: x["topic"].str.title())
        d.plotly_chart(style_fig(px.bar(chart, x="topic", y="score", color="sentiment",
                                        title="Trend score comparison (colour = avg sentiment)")),
                       use_container_width=True)

    st.subheader("Sentiment per article")
    st.dataframe(df[["title", "source", "sentiment", "sentiment_score"]].sort_values("sentiment_score"),
                 use_container_width=True, hide_index=True)
    st.subheader("Similar article detection")
    pairs = similar_pairs(articles)
    if not pairs:
        st.caption("No near-duplicate coverage found at the current similarity threshold.")
    for i, j, s in pairs[:5]:
        st.markdown(f"- {articles[i]['title']} ↔ {articles[j]['title']} (similarity {s})")


def digest_item(a):
    st.markdown(f"**[{a['title']}]({safe_url(a['url'])})** · {a['source']} · {a['published']:%d %b %H:%M} UTC")
    st.caption(summarize(a, 1)[0])


def page_digest(articles, trends):
    st.title("Daily Trend Digest")
    st.caption(f"Built from {len(articles)} loaded article(s). Summaries are extracted from article descriptions, not generated.")
    ss = st.session_state
    if st.button("Generate today's digest", type="primary"):
        ss.digest = True
    if not ss.get("digest"):
        st.info("Click the button to build the digest.")
        return
    st.subheader("🔥 Top trending topics")
    if trends.empty:
        st.info("Not enough articles to rank topics.")
    for _, r in trends.head(5).iterrows():
        st.markdown(f"- **{r['topic'].title()}** · score {r['score']} · {int(r['mentions'])} article(s) · {r['category']}")
    recent = sorted(articles, key=lambda a: a["published"], reverse=True)
    st.subheader("📰 Major headlines")
    for a in recent[:5]:
        digest_item(a)
    st.subheader("🤖 AI & technology developments")
    tech = [a for a in recent if a["category"] in ("Artificial Intelligence", "Technology")][:4]
    if not tech:
        st.caption("No AI or technology articles were loaded.")
    for a in tech:
        digest_item(a)
    st.subheader("🌱 Emerging topics")
    rising = trends[trends["growth"] > 0].head(3) if not trends.empty else trends
    if rising.empty:
        st.caption("No topics show rising mentions in this batch.")
    for _, r in rising.iterrows():
        st.markdown(f"- **{r['topic'].title()}** · {int(r['growth']):+d}% mention change")


def page_bookmarks():
    st.title("Bookmarks")
    items = list_bookmarks()
    if not items:
        st.info("No bookmarks yet. Use the 🔖 buttons on the Dashboard, Explorer or Digest.")
        return
    st.caption(f"{len(items)} saved item(s), stored in SQLite.")
    for b in items:
        c1, c2 = st.columns([10, 1])
        link = f" · [Open source]({safe_url(b['url'])})" if b["url"] else ""
        c1.markdown(f"**{b['title']}** · _{b['kind']}_ · saved {b['created_at']}{link}")
        if c2.button("✖", key=f"rm_{b['id']}", help="Remove bookmark"):
            remove_bookmark(b["id"])
            st.rerun()


def page_about():
    st.title("About the Score")
    st.markdown("""
**Trend score (0–100)** is an application-defined ranking. It is **not** an official popularity metric.
It combines four signals:
- **Mention share (40%)**: how many loaded articles mention the topic, relative to the most-mentioned topic.
- **Recency (25%)**: newer articles count more; the weight decays exponentially over about two days.
- **Source diversity (20%)**: how many different outlets cover the topic.
- **Relevance (15%)**: the average TF-IDF weight of the term, i.e. how distinctive it is in the articles.

**Growth** compares mentions in the newer half of the loaded articles with the older half.

**Sentiment** uses a transparent lexicon method (counting positive and negative words). It is a deliberate baseline;
`sentiment()` in `modules/nlp.py` is the place to plug in a transformer model later.

**Chatbot** answers general questions when an OpenAI-compatible LLM is configured. For current-events and
TrendPulse questions, it supplies relevant loaded articles as context and links citations; it does not browse
the web. Without `LLM_API_KEY`, answers fall back to the loaded articles.
""")


MAX_CHARS = 500

with st.sidebar:
    st.markdown("## ⚡ TrendPulse AI")
    st.caption("Intelligent trending-topics chatbot")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    if st.button("🔄 Refresh news", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.spinner("Loading articles..."):
    articles, data_mode, errors = load_articles(DATA_MODE, NEWS_API_KEY)
trends = compute_trends(articles)

with st.sidebar:
    badge = {"LIVE": "🟢 LIVE NEWS", "DEMO": "🟠 DEMO MODE"}.get(data_mode, "🔴 NO DATA")
    st.markdown(f"**Data source:** {badge}")
    st.caption(f"{len(articles)} articles loaded · LLM {'on' if LLM_ON else 'off'}")
    if errors:
        with st.expander("Source warnings"):
            for e in errors:
                st.write(f"• {esc(e)}")

if data_mode == "DEMO":
    st.warning("DEMO MODE: the articles shown are clearly labelled SAMPLE data from data/demo_news.json, not live news.")
if not articles and page != "AI Chat":
    st.error("No articles available. Check your internet connection, or set DATA_MODE=demo in your .env file.")
    st.stop()
if not articles:
    st.warning("No news articles are loaded. General AI chat still works when LLM_API_KEY is configured.")

if page == "Dashboard":
    page_dashboard(articles, trends)
elif page == "AI Chat":
    page_chat(articles, trends)
elif page == "Trend Explorer":
    page_explorer(articles, trends)
elif page == "Sentiment & Analytics":
    page_analytics(articles, trends)
elif page == "Daily Digest":
    page_digest(articles, trends)
elif page == "Bookmarks":
    page_bookmarks()
else:
    page_about()
