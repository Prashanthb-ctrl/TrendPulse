"""NLP and analytics: preprocessing, categories, keywords, sentiment, summaries, trend scoring."""
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CATEGORY_KEYWORDS = {
    "Artificial Intelligence": ["ai", "artificial intelligence", "llm", "chatbot", "machine learning", "neural", "openai", "generative", "agent"],
    "Technology": ["tech", "chip", "smartphone", "software", "startup", "cloud", "device", "apple", "google", "microsoft"],
    "Cybersecurity": ["hack", "breach", "malware", "ransomware", "cyber", "security", "vulnerability", "phishing", "exploit"],
    "Science": ["science", "research", "study", "space", "climate", "physics", "biology", "nasa", "scientists", "quantum"],
    "Business": ["market", "stock", "revenue", "economy", "company", "merger", "funding", "profit", "inflation", "bank"],
    "Gaming": ["game", "gaming", "console", "playstation", "xbox", "nintendo", "esports", "studio"],
    "Entertainment": ["movie", "film", "music", "celebrity", "series", "album", "streaming", "awards"],
    "World News": ["election", "government", "war", "president", "minister", "summit", "sanctions", "protest", "country"],
}
CATEGORIES = list(CATEGORY_KEYWORDS)
POSITIVE = {"good", "great", "strong", "growth", "win", "wins", "record", "boost", "boosts", "breakthrough",
            "improve", "improves", "improved", "success", "successful", "gain", "gains", "rise", "rises",
            "benefit", "benefits", "safe", "secure", "innovative", "launch", "promising", "progress", "best",
            "leading", "faster", "advance", "advances", "excellent", "hopeful", "expand", "recovery", "climb",
            "climbs", "save", "saves"}
NEGATIVE = {"breach", "breaches", "attack", "attacks", "hack", "hacked", "crash", "crashes", "decline", "declines",
            "fall", "falls", "loss", "losses", "risk", "risks", "threat", "threats", "warn", "warns", "warning",
            "concern", "concerns", "fear", "fears", "lawsuit", "scam", "fraud", "outage", "shortage", "war",
            "crisis", "ban", "fails", "failure", "dangerous", "leak", "ransomware", "malware", "damage", "layoffs",
            "slump", "sanctions", "victims", "killed", "collapse", "delays", "delayed", "frustration", "phishing"}
NEWS_STOP = {"said", "says", "say", "new", "also", "one", "two", "year", "years", "would", "could", "may", "just",
             "like", "make", "made", "get", "take", "first", "last", "week", "today", "news", "report", "reports",
             "according", "including", "people", "sample", "source", "warn", "warns", "warning", "researchers",
             "critics", "supporters", "analysts", "officials"}
STOP = set(ENGLISH_STOP_WORDS) | NEWS_STOP
TOKEN_PATTERN = r"(?u)\b[a-z][a-z0-9\-]{2,}\b"
TREND_COLUMNS = ["topic", "mentions", "sources", "recency", "diversity", "relevance",
                 "growth", "category", "sentiment", "score"]


def preprocess(text):
    """Lowercase, strip HTML and URLs, remove punctuation, normalise whitespace."""
    text = re.sub(r"<[^>]+>|https?://\S+", " ", str(text).lower())
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text):
    return [w for w in preprocess(text).split() if len(w) > 2 and w not in STOP]


def classify(text, fallback):
    """Keyword-based category. Falls back to the feed's category when no keywords match."""
    padded = f" {preprocess(text)} "
    best, best_hits = fallback, 0
    for category, words in CATEGORY_KEYWORDS.items():
        hits = sum(f" {w} " in padded for w in words)
        if hits > best_hits:
            best, best_hits = category, hits
    return best


def sentiment(text):
    """Transparent lexicon method: (positive - negative) / (positive + negative), in [-1, 1]."""
    words = preprocess(text).split()
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    label = "Positive" if score > 0.2 else "Negative" if score < -0.2 else "Neutral"
    return label, round(score, 2)


def enrich(articles):
    """Add category and sentiment to every article (in place)."""
    for a in articles:
        a["category"] = classify(a["text"], a.get("category", "World News"))
        a["sentiment"], a["sentiment_score"] = sentiment(f"{a['title']}. {a['description']}")
    return articles


def keywords(text, n=6):
    return [w for w, _ in Counter(_tokens(text)).most_common(n)]


def summarize(article, n=2):
    """Extractive summary: the n description sentences that share the most keywords with the description."""
    desc = article.get("description") or ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", desc) if len(s.strip()) > 20]
    if len(sents) <= n:
        return sents or [article["title"]]
    terms = set(keywords(desc, 10))
    ranked = sorted(range(len(sents)), key=lambda i: len(terms & set(_tokens(sents[i]))), reverse=True)[:n]
    return [sents[i] for i in sorted(ranked)]


def topic_articles(topic, articles):
    pattern = rf"\b{re.escape(topic)}\b"
    return [a for a in articles if re.search(pattern, preprocess(a["text"]))]


def compute_trends(articles, top_n=12):
    """Rank topics with an application-defined 0-100 trend score (not an official popularity metric)."""
    empty = pd.DataFrame(columns=TREND_COLUMNS)
    if len(articles) < 2:
        return empty
    try:
        vec = TfidfVectorizer(preprocessor=preprocess, stop_words=list(STOP), ngram_range=(1, 2),
                              token_pattern=TOKEN_PATTERN, sublinear_tf=True)
        X = vec.fit_transform([a["text"] for a in articles]).tocsc()
    except ValueError:  # empty vocabulary
        return empty
    terms = vec.get_feature_names_out()
    now = datetime.now(timezone.utc)
    ages = np.array([max((now - a["published"]).total_seconds() / 3600, 0.0) for a in articles])
    stamps = np.array([a["published"].timestamp() for a in articles])
    newer = stamps >= np.median(stamps)
    total_sources = len({a["source"] for a in articles})
    doc_freq = np.asarray((X > 0).sum(axis=0)).ravel()  # how many articles mention each term
    importance = np.asarray(X.sum(axis=0)).ravel()
    min_mentions = 2 if len(articles) >= 6 else 1  # one-off words are not trends
    candidates = np.lexsort((-importance, -doc_freq))[:400]  # most-mentioned first, then TF-IDF weight

    rows, used = [], []
    for j in candidates:
        term = terms[j]
        if any(set(term.split()) & set(u.split()) for u in used):
            continue  # merge overlapping phrases such as "chip" and "chip shortage"
        col = X[:, j].toarray().ravel()
        idx = np.flatnonzero(col > 0)
        if idx.size < min_mentions:
            continue
        used.append(term)
        sub = [articles[i] for i in idx]
        n_new = int(newer[idx].sum())
        n_old = int(idx.size) - n_new
        rows.append({
            "topic": term,
            "mentions": int(idx.size),
            "sources": len({a["source"] for a in sub}),
            "recency": float(np.exp(-ages[idx] / 48).mean()),  # decays over roughly two days
            "diversity": len({a["source"] for a in sub}) / total_sources,
            "relevance": float(col[idx].mean()),
            "growth": int(round((n_new - n_old) / max(n_old, 1) * 100)),
            "category": Counter(a["category"] for a in sub).most_common(1)[0][0],
            "sentiment": round(float(np.mean([a["sentiment_score"] for a in sub])), 2),
        })
        if len(rows) == top_n:
            break
    if not rows:
        return empty
    df = pd.DataFrame(rows)
    mention_share = df["mentions"] / df["mentions"].max()
    relevance_norm = df["relevance"] / (df["relevance"].max() or 1)
    df["score"] = (100 * (0.40 * mention_share + 0.25 * df["recency"]
                          + 0.20 * df["diversity"] + 0.15 * relevance_norm)).round(1)
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def similar_pairs(articles, threshold=0.55):
    """Index pairs of articles covering nearly the same story (TF-IDF cosine similarity)."""
    if len(articles) < 2:
        return []
    try:
        X = TfidfVectorizer(preprocessor=preprocess, stop_words=list(STOP),
                            token_pattern=TOKEN_PATTERN).fit_transform([a["text"] for a in articles])
    except ValueError:
        return []
    sim = cosine_similarity(X)
    n = len(articles)
    return [(i, j, round(float(sim[i, j]), 2)) for i in range(n) for j in range(i + 1, n)
            if sim[i, j] >= threshold]
