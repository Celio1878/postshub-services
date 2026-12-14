"""Zero-dependency Local RAG: BM25 + 3-gram Hybrid Deduplication & Creator Voice Memory."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-z0-9\u00C0-\u024F]{2,}", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "not",
        "but",
        "you",
        "your",
        "into",
        "about",
        "que",
        "para",
        "com",
        "uma",
        "por",
        "mais",
        "como",
        "sobre",
        "dos",
        "das",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens excluding ultra-common stopwords."""
    return [tok for tok in _WORD_RE.findall((text or "").lower()) if tok not in _STOPWORDS]


def char_trigrams(text: str) -> set[str]:
    """Return normalized character 3-gram set for fuzzy lexical matching."""
    norm = re.sub(r"\s+", " ", (text or "").lower().strip())
    if len(norm) < 3:
        return {norm} if norm else set()
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def trigram_jaccard(a: str, b: str) -> float:
    """Compute character 3-gram Jaccard similarity in [0, 1]."""
    ga = char_trigrams(a)
    gb = char_trigrams(b)
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    union = len(ga | gb)
    return inter / union if union else 0.0


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(x * y for x, y in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def url_fingerprint(url: str) -> str:
    """Deterministic SHA-256 fingerprint for normalized article URLs."""
    clean = (url or "").strip().lower().rstrip("/")
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:32]


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    if not documents:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return [0.0 for _ in documents]

    doc_tokens = [tokenize(d) for d in documents]
    n_docs = len(doc_tokens)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        for tok in set(tokens):
            df[tok] += 1

    scores: list[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for q in q_tokens:
            freq = tf.get(q, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(score)
    return scores


@dataclass(slots=True)
class RankedArticle:
    """Ingested source article with RAG deduplication and relevance score."""

    title: str
    link: str
    summary: str
    source: str
    relevance_score: float


@dataclass(slots=True)
class VoiceMemoryCandidate:
    """Past post record considered for Creator Voice Memory retrieval."""

    post_id: str
    topic_label: str
    content: str
    editorial_score: int


def dedupe_and_rank_articles(
    articles: list[dict[str, str]],
    *,
    topic_query: str,
    seen_url_hashes: set[str] | None = None,
    seen_titles: list[str] | None = None,
    duplicate_threshold: float = 0.52,
    limit: int = 6,
) -> tuple[list[RankedArticle], int]:
    """Deduplicate articles against history and within-batch, then rank by hybrid BM25 + 3-gram relevance."""
    seen_urls = set(seen_url_hashes or set())
    known_titles = list(seen_titles or [])
    unique: list[dict[str, str]] = []
    deduped_count = 0

    for art in articles:
        title = (art.get("title") or "").strip()
        link = (art.get("link") or "").strip()
        summary = (art.get("summary") or "").strip()
        if not title:
            continue
        if link:
            fp = url_fingerprint(link)
            if fp in seen_urls:
                deduped_count += 1
                continue
        if any(trigram_jaccard(title, prev) >= duplicate_threshold for prev in known_titles):
            deduped_count += 1
            continue
        if link:
            seen_urls.add(url_fingerprint(link))
        known_titles.append(title)
        unique.append({"title": title, "link": link, "summary": summary, "source": art.get("source", "")})

    if not unique:
        return [], deduped_count

    docs = [f"{a['title']} {a['summary'][:600]}" for a in unique]
    bm25 = _bm25_scores(topic_query, docs)
    max_bm25 = max(bm25) if bm25 else 1.0
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    ranked: list[RankedArticle] = []
    for art, raw_bm25 in zip(unique, bm25, strict=False):
        norm_bm25 = raw_bm25 / max_bm25
        tri = trigram_jaccard(topic_query, f"{art['title']} {art['summary'][:300]}")
        richness_bonus = 0.15 if len(art["summary"]) >= 120 else 0.0
        final_score = round(0.60 * norm_bm25 + 0.25 * tri + richness_bonus, 4)
        ranked.append(
            RankedArticle(
                title=art["title"],
                link=art["link"],
                summary=art["summary"][:1200],
                source=art["source"],
                relevance_score=final_score,
            )
        )

    ranked.sort(key=lambda item: item.relevance_score, reverse=True)
    return ranked[:limit], deduped_count


def retrieve_voice_examples(
    query: str,
    candidates: list[VoiceMemoryCandidate],
    *,
    top_k: int = 3,
    query_embedding: list[float] | None = None,
    candidate_embeddings: list[list[float]] | None = None,
) -> list[VoiceMemoryCandidate]:
    """Retrieve the top-k highest-signal past creator posts matching the topic/prompt."""
    if not candidates:
        return []

    docs = [f"{c.topic_label} {c.content[:800]}" for c in candidates]
    bm25 = _bm25_scores(query, docs)
    max_bm25 = max(bm25) if bm25 else 1.0
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    scored: list[tuple[float, VoiceMemoryCandidate]] = []
    for idx, cand in enumerate(candidates):
        lex_score = 0.65 * (bm25[idx] / max_bm25) + 0.35 * trigram_jaccard(query, docs[idx])
        quality_boost = (max(0, min(100, cand.editorial_score)) / 100.0) * 0.20
        embed_bonus = 0.0
        if query_embedding and candidate_embeddings and idx < len(candidate_embeddings):
            embed_bonus = max(0.0, cosine_similarity(query_embedding, candidate_embeddings[idx])) * 0.35
        scored.append((lex_score + quality_boost + embed_bonus, cand))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [cand for _, cand in scored[:top_k]]
