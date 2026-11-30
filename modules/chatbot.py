"""Grounded chatbot: answers come only from loaded articles, with source links.
An optional OpenAI-compatible LLM may phrase answers, but only from the same retrieved articles."""
import os
import re

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.nlp import STOP, keywords, preprocess, summarize, topic_articles

MAX_QUESTION_CHARS = 500
MODES = ["Beginner", "5 key points", "Pros & cons", "Future possibilities", "Quiz me"]
RISK_WORDS = ("risk", "concern", "threat", "danger", "harm", "criticism", "warn", "challenge", "problem", "breach", "fear")
BENEFIT_WORDS = ("benefit", "improve", "gain", "advantage", "boost", "opportunit", "breakthrough", "save", "growth", "faster", "progress")
FUTURE_WORDS = ("will ", "expect", "plans to", "future", "could", "aims to", "by 20")
NOT_FOUND = ("I couldn't find anything about that in the currently loaded articles, so I won't guess. "
             "Try a topic from the Trend Explorer, or refresh the news.")
LLM_SYSTEM = ("You are TrendPulse AI. Answer ONLY using the numbered news articles provided. If they do not "
              "contain the answer, say you don't have that information. Never invent facts, numbers, dates or "
              "sources. Cite article numbers such as [1].")


def _reply(text, sources, topic):
    return {"text": text, "sources": sources, "topic": topic}


def _link(a):
    return f"[{a['title']}]({a['url']})" if str(a["url"]).startswith("http") else a["title"]


def _unique(articles):
    seen, out = set(), []
    for a in articles:
        key = a["url"] or a["title"]
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def retrieve(query, articles, k=3):
    """TF-IDF retrieval of the articles most similar to the question."""
    if not articles:
        return []
    texts = [a["text"] for a in articles] + [query]
    try:
        X = TfidfVectorizer(preprocessor=preprocess, stop_words=list(STOP), ngram_range=(1, 2)).fit_transform(texts)
    except ValueError:
        return []
    sims = cosine_similarity(X[-1], X[:-1]).ravel()
    order = np.argsort(-sims)
    return [articles[i] for i in order[:k] if sims[i] > 0.05]


def mentioned_topics(question, trends):
    if trends is None or trends.empty:
        return []
    q = preprocess(question)
    hits = [t for t in trends["topic"] if re.search(rf"\b{re.escape(t)}\b", q)]
    return sorted(hits, key=len, reverse=True)  # longest match first


def _signal(arts, words):
    """Sentences from article descriptions containing any of the given signal words."""
    found = []
    for a in arts:
        for s in re.split(r"(?<=[.!?])\s+", a["description"] or ""):
            low = s.lower()
            if len(s) > 25 and any(re.search(rf"\b{re.escape(w)}", low) for w in words):
                found.append((s.strip(), a))
    return found[:3]


def _pros_cons(arts):
    risks, benefits = _signal(arts, RISK_WORDS), _signal(arts, BENEFIT_WORDS)
    lines = ["**Risks mentioned in the articles:**"]
    lines += [f"- {s} _({a['source']})_" for s, a in risks] or ["- The loaded articles don't explicitly describe risks."]
    lines += ["", "**Benefits mentioned in the articles:**"]
    lines += [f"- {s} _({a['source']})_" for s, a in benefits] or ["- The loaded articles don't explicitly describe benefits."]
    return "\n".join(lines), [a for _, a in risks + benefits]


def _row(topic, trends):
    if trends is None or trends.empty:
        return None
    rows = trends[trends["topic"] == topic]
    return None if rows.empty else rows.iloc[0]


def _top_trends(trends, last_topic):
    if trends is None or trends.empty:
        return _reply("There are not enough articles to rank trends yet.", [], last_topic)
    top = trends.head(5)
    lines = [f"{i}. **{r.topic.title()}** · score {r.score} · {r.mentions} article(s) · {r.category}"
             for i, r in enumerate(top.itertuples(), 1)]
    text = ("Here are the top trends in the loaded articles right now:\n\n" + "\n".join(lines)
            + "\n\n_Scores are application-defined (see About the Score)._")
    return _reply(text, [], top["topic"].iloc[0])


def _compare(a, b, articles, trends):
    parts = []
    for t in (a, b):
        arts = topic_articles(t, articles)
        row = _row(t, trends)
        newest = max(arts, key=lambda x: x["published"])
        avg = sum(x["sentiment_score"] for x in arts) / len(arts)
        score = f"score {row['score']}, " if row is not None else ""
        parts.append(f"**{t.title()}**: {score}{len(arts)} article(s) from "
                     f"{len({x['source'] for x in arts})} source(s), average sentiment {avg:+.2f}.\n"
                     f"Latest: {_link(newest)}")
    return ("\n\n".join(parts)
            + "\n\n_Comparison uses only the loaded articles. Sentiment runs from -1 (negative) to +1 (positive)._")


def _llm(question, arts):
    """Optional LLM phrasing over retrieved articles. Returns None if unset or unreachable."""
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key:
        return None
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    context = "\n\n".join(f"[{i}] {a['title']} ({a['source']}, {a['published']:%Y-%m-%d}): {a['description']}"
                          for i, a in enumerate(arts, 1))
    try:
        resp = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "temperature": 0.2,
                  "messages": [{"role": "system", "content": LLM_SYSTEM},
                               {"role": "user", "content": f"Articles:\n{context}\n\nQuestion: {question}"}]},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def answer(question, articles, trends, last_topic=None):
    """Return {'text', 'sources', 'topic'}. Every claim comes from the supplied articles."""
    q = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not q:
        return _reply("Ask me something about current trends, such as 'What is trending today?'", [], last_topic)
    if not articles:
        return _reply("No articles are loaded right now, so I have nothing to answer from.", [], last_topic)
    ql = q.lower()
    topics = mentioned_topics(q, trends)
    if not topics and last_topic and re.search(r"\b(this|that|it|its|they|them)\b", ql):
        topics = [last_topic]  # context-aware follow-up

    if re.search(r"\b(compare|versus|vs)\b", ql):
        if len(topics) < 2:
            return _reply("Name two trending topics to compare, for example 'Compare X and Y'. "
                          "Topic names are listed in the Trend Explorer.", [], last_topic)
        return _reply(_compare(topics[0], topics[1], articles, trends), [], topics[0])

    if not topics and re.search(r"\b(trend\w*|top|popular|today|happening)\b", ql):
        return _top_trends(trends, last_topic)

    if re.search(r"\b(risks?|benefits?|pros|cons|danger\w*|advantages?|downsides?)\b", ql):
        arts = topic_articles(topics[0], articles) if topics else retrieve(q, articles)
        if not arts:
            return _reply(NOT_FOUND, [], last_topic)
        text, cited = _pros_cons(arts)
        return _reply(text, _unique(cited), topics[0] if topics else last_topic)

    arts = topic_articles(topics[0], articles) if topics else retrieve(q, articles)
    arts = sorted(arts, key=lambda a: a["published"], reverse=True)[:4]
    if not arts:
        return _reply(NOT_FOUND, [], last_topic)
    topic = topics[0] if topics else last_topic

    prefix = ""
    row = _row(topics[0], trends) if topics else None
    if row is not None and re.search(r"\bwhy\b", ql):
        prefix = (f"**{topics[0].title()}** ranks {row['score']:.1f}/100 because it appears in "
                  f"{int(row['mentions'])} loaded article(s) from {int(row['sources'])} source(s), with "
                  f"{int(row['growth']):+d}% change in mentions between the older and newer halves.\n\n")

    llm_text = _llm(q, arts)
    if llm_text:
        return _reply(prefix + llm_text, _unique(arts), topic)

    lines = [f"- **{a['title']}** ({a['source']}, {a['published']:%d %b}): {summarize(a, 1)[0]}" for a in arts]
    simple = re.search(r"simple|beginner|explain|what is|eli5", ql)
    intro = ("Here's the plain-language version the articles support:" if simple
             else "Here is what the loaded articles say:")
    text = (prefix + intro + "\n\n" + "\n".join(lines)
            + "\n\n_Built only from loaded articles; no outside information added._")
    return _reply(text, _unique(arts), topic)


def explain(mode, topic, articles):
    """Explainer modes. Built only from articles that mention the topic."""
    arts = sorted(topic_articles(topic, articles), key=lambda a: a["published"], reverse=True)
    if not arts:
        return _reply("No loaded articles mention this topic.", [], topic)
    srcs = arts[:4]
    if mode == "Beginner":
        lines = [f"- {summarize(a, 1)[0]} _({a['source']})_" for a in arts[:3]]
        terms = ", ".join(keywords(" ".join(a["text"] for a in arts), 5))
        text = "**In plain words:**\n" + "\n".join(lines) + f"\n\n**Words to know:** {terms}"
        srcs = arts[:3]
    elif mode == "5 key points":
        points = [s for a in arts for s in summarize(a, 2)][:5]
        text = "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))
    elif mode == "Pros & cons":
        text, srcs = _pros_cons(arts)
    elif mode == "Future possibilities":
        found = _signal(arts, FUTURE_WORDS)
        body = "\n".join(f"- {s} _({a['source']})_" for s, a in found) or \
            "- The loaded articles don't include forward-looking statements about this topic."
        text = "**Forward-looking statements in the articles:**\n" + body
        srcs = [a for _, a in found]
    elif mode == "Quiz me":
        questions, answers = [], []
        for a in arts[:4]:
            sentence = summarize(a, 1)[0]
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", sentence) if w.lower() not in STOP]
            if not words:
                continue
            target = max(words, key=len)
            blanked = re.sub(rf"\b{re.escape(target)}\b", "▁▁▁▁▁", sentence, count=1)
            questions.append(f"{len(questions) + 1}. {blanked}")
            answers.append(target)
        if not questions:
            text = "There is not enough sentence content to build a quiz for this topic."
        else:
            text = ("**Fill in the blank:**\n" + "\n".join(questions)
                    + "\n\n**Answers:** " + " · ".join(f"{i}. {w}" for i, w in enumerate(answers, 1)))
    else:
        text = f"Unknown mode: {mode}"
    return _reply(text, _unique(srcs), topic)
