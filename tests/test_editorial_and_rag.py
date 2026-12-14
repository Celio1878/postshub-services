"""Unit tests for Editorial Critic Rules Matrix and Local BM25 + 3-gram RAG."""

from __future__ import annotations

from app.ai.editorial_critic import evaluate_platform_copy, evaluate_scorecard, sanitize_substack_html
from app.ai.rag import VoiceMemoryCandidate, dedupe_and_rank_articles, retrieve_voice_examples, url_fingerprint


def test_editorial_critic_flags_cliches_and_missing_cta() -> None:
    bad = "I am thrilled to share a deep dive on local AI in today's fast-paced digital landscape."
    score = evaluate_platform_copy("linkedin", bad)
    rules = {v.rule for v in score.violations}
    assert "banned_cliche" in rules
    assert "engagement_question" in rules
    assert not score.passed
    assert score.score < 70


def test_editorial_critic_rewards_clean_scannable_linkedin() -> None:
    good = (
        "Running 9B models locally on an 8 GB GPU beats cloud latency when structured schemas stay tight.\n\n"
        "🔹 Evict Ollama before diffusion with keep_alive: 0.\n"
        "🔹 Run per-platform JSON-Schema passes so Substack never starves X.\n\n"
        "Which local quantization trade-off broke first in your production workloads?\n\n"
        "#LocalAI #AIEngineering #Ollama #SoftwareArchitecture"
    )
    score = evaluate_platform_copy("linkedin", good)
    assert score.passed
    assert score.score >= 90


def test_substack_html_sanitization_strips_xss() -> None:
    dirty = '<h2 onclick="alert(1)">Title</h2><script>evil()</script><p><a href="javascript:alert(1)">bad</a> <a href="https://aldeon.app">ok</a></p>'
    clean = sanitize_substack_html(dirty)
    assert "<script" not in clean.lower()
    assert "onclick" not in clean.lower()
    assert "javascript:" not in clean.lower()
    assert 'href="https://aldeon.app"' in clean
    assert "<h2>Title</h2>" in clean


def test_scorecard_flags_twitter_overflow() -> None:
    sc = evaluate_scorecard({"twitter": "x" * 295})
    assert not sc.passed
    assert any(v.rule == "char_limit" for v in sc.violations)


def test_rag_deduplicates_history_and_ranks_by_relevance() -> None:
    articles = [
        {
            "title": "Deploying Quantized Qwen3.5 Models on 8GB GPUs with Ollama",
            "link": "https://example.com/a1",
            "summary": "Practical guide to VRAM budgets, KV cache quantization, and structured JSON output.",
            "source": "rss",
        },
        {
            "title": "Deploying Quantized Qwen3.5 Models on 8GB GPUs via Ollama",
            "link": "https://example.com/a2",
            "summary": "Near-duplicate headline that should be filtered by 3-gram Jaccard.",
            "source": "rss",
        },
        {
            "title": "Already Covered Article",
            "link": "https://example.com/old",
            "summary": "Previously posted link.",
            "source": "rss",
        },
        {
            "title": "Unrelated Gardening Almanac",
            "link": "https://example.com/garden",
            "summary": "Tomatoes and soil tips.",
            "source": "rss",
        },
    ]
    ranked, deduped = dedupe_and_rank_articles(
        articles,
        topic_query="AI Engineering LLMOps quantized models Ollama GPU",
        seen_url_hashes={url_fingerprint("https://example.com/old")},
        seen_titles=[],
    )
    assert deduped == 2
    assert len(ranked) == 2
    assert "Qwen3.5" in ranked[0].title


def test_rag_retrieves_matching_creator_voice_examples() -> None:
    candidates = [
        VoiceMemoryCandidate("p1", "Cooking", "How to bake sourdough bread with wild yeast.", 90),
        VoiceMemoryCandidate("p2", "AI Engineering", "SQLite WAL + Ollama trust_env=False eliminated 95% of proxy bugs in local inference.", 95),
        VoiceMemoryCandidate("p3", "AI Engineering", "Structured JSON schemas prevent silent template fallbacks on 9B local models.", 88),
    ]
    top = retrieve_voice_examples("Local Ollama structured JSON schemas and SQLite", candidates, top_k=2)
    assert len(top) == 2
    assert {c.post_id for c in top} == {"p2", "p3"}
