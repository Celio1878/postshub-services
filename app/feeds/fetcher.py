"""10-topic RSS/arXiv/GitHub/HTML pipeline + SSRF-guarded custom HTTPS feeds."""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Literal

import feedparser
import httpx

from app.core.ssrf import is_safe_public_https_url

_HEADERS = {"User-Agent": "PostHubLocal/1.0 (+https://aldeon.app/postshub; Apache-2.0)"}


@dataclass(frozen=True, slots=True)
class TopicSource:
    """Single upstream feed source."""

    type: Literal["rss", "arxiv", "github_trending", "html"]
    url: str


@dataclass(frozen=True, slots=True)
class TopicDefinition:
    """Built-in content curation topic."""

    key: str
    label: str
    angle: str
    sources: tuple[TopicSource, ...]


BUILTIN_TOPICS: tuple[TopicDefinition, ...] = (
    TopicDefinition(
        key="ai",
        label="Artificial Intelligence",
        angle="breakthroughs, model releases and applied AI use cases",
        sources=(
            TopicSource("rss", "https://towardsdatascience.com/feed"),
            TopicSource("rss", "https://openai.com/blog/rss.xml"),
            TopicSource(
                "arxiv",
                "https://export.arxiv.org/api/query?search_query=cat:cs.AI&sortBy=submittedDate&sortOrder=descending&max_results=4",
            ),
        ),
    ),
    TopicDefinition(
        key="ai_engineering",
        label="AI Engineering",
        angle="LLMOps, RAG architecture, agent orchestration, model optimization, and production pipelines",
        sources=(
            TopicSource("rss", "https://towardsdatascience.com/feed"),
            TopicSource("rss", "https://huggingface.co/blog/feed.xml"),
            TopicSource("rss", "https://www.anyscale.com/blog/rss.xml"),
            TopicSource(
                "arxiv",
                "https://export.arxiv.org/api/query?search_query=(cat:cs.SE+OR+cat:cs.DC)+AND+ti:(LLM+OR+agent+OR+pipeline)&sortBy=submittedDate&sortOrder=descending&max_results=5",
            ),
        ),
    ),
    TopicDefinition(
        key="data_engineering",
        label="Data Engineering",
        angle="pipelines, lakehouses, streaming, dbt, Spark and modern data stack",
        sources=(
            TopicSource("rss", "https://www.databricks.com/blog/feed"),
            TopicSource("rss", "https://airbyte.com/blog/rss.xml"),
        ),
    ),
    TopicDefinition(
        key="prompt_engineering",
        label="Prompt Engineering",
        angle="prompting techniques, evals, RAG and agent design",
        sources=(
            TopicSource("rss", "https://www.promptingguide.ai/rss.xml"),
            TopicSource(
                "arxiv",
                "https://export.arxiv.org/api/query?search_query=all:%22prompt+engineering%22&sortBy=submittedDate&sortOrder=descending&max_results=3",
            ),
        ),
    ),
    TopicDefinition(
        key="data_structures",
        label="Data Structures & Algorithms",
        angle="elegant data structures, complexity analysis and algorithmic insights",
        sources=(
            TopicSource(
                "arxiv",
                "https://export.arxiv.org/api/query?search_query=cat:cs.DS&sortBy=submittedDate&sortOrder=descending&max_results=4",
            ),
        ),
    ),
    TopicDefinition(
        key="quantum_computing",
        label="Quantum Computing",
        angle="qubits, error correction, hardware milestones and quantum algorithms",
        sources=(
            TopicSource(
                "arxiv",
                "https://export.arxiv.org/api/query?search_query=cat:quant-ph&sortBy=submittedDate&sortOrder=descending&max_results=3",
            ),
            TopicSource("rss", "https://quantumzeitgeist.com/feed/"),
        ),
    ),
    TopicDefinition(
        key="be_your_stories",
        label="Be Your Stories",
        angle="serialized storytelling craft, audience building for indie writers, creator economy insights, and digital publishing",
        sources=(
            TopicSource("html", "https://beyourstories.com"),
            TopicSource("rss", "https://www.janefriedman.com/blog/feed/"),
            TopicSource("rss", "https://thecreativeindependent.com/feed/"),
            TopicSource("rss", "https://selfpublishingadvice.org/feed/"),
        ),
    ),
    TopicDefinition(
        key="career_growth",
        label="Career Growth",
        angle="engineering leadership, scaling technical hard skills, architectural influence, and high-impact soft skills",
        sources=(
            TopicSource("rss", "https://newsletter.pragmaticengineer.com/feed"),
            TopicSource("rss", "https://charity.wtf/feed/"),
            TopicSource("rss", "https://www.leaddev.com/rss.xml"),
            TopicSource("rss", "https://www.swyx.io/rss.xml"),
        ),
    ),
    TopicDefinition(
        key="github",
        label="GitHub & Open Source",
        angle="trending repos, OSS releases and developer workflow tips",
        sources=(
            TopicSource(
                "github_trending",
                "https://api.github.com/search/repositories?q=created:>{since}&sort=stars&order=desc",
            ),
        ),
    ),
    TopicDefinition(
        key="cloud_computing",
        label="Cloud Computing",
        angle="AWS, GCP, Azure news, serverless patterns and FinOps",
        sources=(
            TopicSource("rss", "https://aws.amazon.com/blogs/aws/feed/"),
            TopicSource("rss", "https://cloud.google.com/blog/rss"),
        ),
    ),
)

TOPICS_BY_KEY: dict[str, TopicDefinition] = {t.key: t for t in BUILTIN_TOPICS}


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            cleaned = data.strip()
            if cleaned:
                self.chunks.append(cleaned)


def _strip_tags(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", text).strip()


async def _fetch_single_source(client: httpx.AsyncClient, src: TopicSource) -> list[dict[str, str]]:
    url = src.url
    if src.type == "github_trending":
        since = (dt.date.today() - dt.timedelta(days=7)).isoformat()
        url = url.format(since=since)

    if not is_safe_public_https_url(url):
        return []

    try:
        resp = await client.get(url, headers=_HEADERS, follow_redirects=True, timeout=15.0)
        if not resp.is_success:
            return []
        body = resp.content
    except Exception:  # noqa: BLE001
        return []

    if src.type == "rss":
        parsed = feedparser.parse(body)
        items: list[dict[str, str]] = []
        for entry in (getattr(parsed, "entries", None) or [])[:5]:
            summary_raw = str(entry.get("summary") or entry.get("description") or "")
            items.append(
                {
                    "title": str(entry.get("title") or "").strip(),
                    "link": str(entry.get("link") or "").strip(),
                    "summary": _strip_tags(summary_raw)[:1000],
                    "source": url,
                }
            )
        return items

    if src.type == "arxiv":
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return []
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        out: list[dict[str, str]] = []
        for entry in root.findall("atom:entry", ns)[:5]:
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            link_el = entry.find("atom:id", ns)
            out.append(
                {
                    "title": re.sub(r"\s+", " ", (title_el.text or "").strip()) if title_el is not None else "",
                    "link": (link_el.text or "").strip() if link_el is not None else "",
                    "summary": re.sub(r"\s+", " ", (summary_el.text or "").strip())[:1000] if summary_el is not None else "",
                    "source": "arxiv",
                }
            )
        return out

    if src.type == "github_trending":
        try:
            data = resp.json()
        except Exception:  # noqa: BLE001
            return []
        out = []
        for repo in (data.get("items") or [])[:5]:
            if not isinstance(repo, dict):
                continue
            desc = str(repo.get("description") or "").strip()
            lang = str(repo.get("language") or "OSS").strip()
            out.append(
                {
                    "title": f"{repo.get('full_name', '')} ({repo.get('stargazers_count', 0)} stars · {lang})",
                    "link": str(repo.get("html_url") or ""),
                    "summary": desc[:800],
                    "source": "github",
                }
            )
        return out

    # html
    html_text = body.decode("utf-8", errors="replace")
    title_m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
    title = _strip_tags(title_m.group(1))[:200] if title_m else url
    parser = _HtmlTextExtractor()
    try:
        parser.feed(html_text)
    except Exception:  # noqa: BLE001
        pass
    summary = re.sub(r"\s+", " ", " ".join(parser.chunks)).strip()[:1200]
    return [{"title": title, "link": url, "summary": summary, "source": url}]


async def fetch_topic_feeds(
    topic_key: str,
    *,
    custom_urls: list[tuple[str, str]] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, object]:
    """Fetch built-in sources for `topic_key` merged with SSRF-guarded custom HTTPS feeds."""
    topic = TOPICS_BY_KEY.get(topic_key) or TOPICS_BY_KEY["ai_engineering"]
    sources: list[TopicSource] = list(topic.sources)
    for feed_type, raw_url in custom_urls or []:
        if is_safe_public_https_url(raw_url):
            ft: Literal["rss", "arxiv", "github_trending", "html"] = "html" if feed_type == "html" else "rss"
            sources.append(TopicSource(ft, raw_url.strip()))

    owns = client is None
    active_client = client or httpx.AsyncClient(timeout=15.0)
    try:
        results = await asyncio.gather(*(_fetch_single_source(active_client, s) for s in sources))
    finally:
        if owns:
            await active_client.aclose()

    articles: list[dict[str, str]] = []
    for batch in results:
        articles.extend(batch)

    return {
        "topicKey": topic.key,
        "topicLabel": topic.label,
        "angle": topic.angle,
        "articles": articles,
    }
