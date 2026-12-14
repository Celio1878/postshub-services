"""Deterministic Editorial Rules Matrix & 0-100 Scorecard for PostHub."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

BANNED_CLICHES: tuple[str, ...] = (
    "thrilled to share",
    "in today's fast-paced digital landscape",
    "revolutionizing",
    "deep dive",
    "delighted to announce",
    "game-changer",
    "game changer",
    "excited to announce",
    "synergy",
    "leverage cutting-edge",
    "unlock the power of",
    "empolgado em compartilhar",
    "no cenário digital acelerado de hoje",
    "divisor de águas",
    "revolucionando",
)

GENERIC_CTAS: tuple[str, ...] = (
    "what do you think?",
    "what are your thoughts?",
    "thoughts?",
    "let me know in the comments.",
    "o que você acha?",
    "o que vocês acham?",
)

PLATFORM_CHAR_LIMITS: dict[str, int] = {
    "linkedin": 3000,
    "twitter": 280,
    "facebook": 5000,
    "instagram": 2200,
    "substack": 50000,
}

_ALLOWED_SUBSTACK_TAGS = {"h2", "h3", "p", "ul", "ol", "li", "strong", "em", "code", "pre", "blockquote", "a", "br"}


class CriticViolation(BaseModel):
    """Single rule violation detected by the Editorial Critic."""

    platform: str
    rule: str
    severity: Literal["error", "warning"]
    message: str


class PlatformScore(BaseModel):
    """Per-platform editorial scorecard metrics."""

    platform: str
    score: int = Field(ge=0, le=100)
    char_count: int
    char_limit: int
    hashtag_count: int
    passed: bool
    violations: list[CriticViolation] = Field(default_factory=list)


class EditorialScorecard(BaseModel):
    """Aggregate 0-100 editorial scorecard across all generated platforms."""

    overall_score: int = Field(ge=0, le=100)
    passed: bool
    platform_scores: dict[str, PlatformScore] = Field(default_factory=dict)
    violations: list[CriticViolation] = Field(default_factory=list)


def sanitize_substack_html(raw_html: str) -> str:
    """Strip unsafe scripts/styles/iframes/handlers and javascript: links from Substack HTML."""
    cleaned = re.sub(r"<(script|style|iframe|object|embed)[^>]*>[\s\S]*?</\1>", "", raw_html, flags=re.IGNORECASE)
    cleaned = re.sub(r"\son[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"javascript\s*:", "", cleaned, flags=re.IGNORECASE)

    def _filter_tag(match: re.Match[str]) -> str:
        slash = match.group(1) or ""
        tag = match.group(2).lower()
        attrs = match.group(3) or ""
        if tag not in _ALLOWED_SUBSTACK_TAGS:
            return ""
        if tag == "a" and not slash:
            href_match = re.search(r'href\s*=\s*["\'](https?://[^"\']+)["\']', attrs, flags=re.IGNORECASE)
            if href_match:
                return f'<a href="{href_match.group(1)}">'
            return "<a>"
        return f"<{slash}{tag}>"

    cleaned = re.sub(r"<(/?)([a-zA-Z0-9]+)([^>]*)>", _filter_tag, cleaned)
    return cleaned.strip()


def strip_html_text(raw_html: str) -> str:
    """Return plain text from sanitized HTML for character and cliché checks."""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    return re.sub(r"\s+", " ", text).strip()


def evaluate_platform_copy(platform: str, content: str) -> PlatformScore:
    """Run deterministic Editorial Rules Matrix checks on a single channel draft."""
    norm = "twitter" if platform.lower() == "x" else platform.lower()
    raw = (content or "").strip()
    plain = strip_html_text(raw) if norm == "substack" else raw
    lower = plain.lower()
    limit = PLATFORM_CHAR_LIMITS.get(norm, 3000)
    char_count = len(plain) if norm == "substack" else len(raw)
    hashtags = re.findall(r"(?<!\w)#[A-Za-z0-9_\u00C0-\u024F]+", plain)

    violations: list[CriticViolation] = []
    score = 100

    if not plain:
        violations.append(
            CriticViolation(platform=norm, rule="non_empty", severity="error", message="Draft content is empty.")
        )
        return PlatformScore(
            platform=norm,
            score=0,
            char_count=0,
            char_limit=limit,
            hashtag_count=0,
            passed=False,
            violations=violations,
        )

    # 1. Corporate cliché ban list
    for phrase in BANNED_CLICHES:
        if phrase in lower:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="banned_cliche",
                    severity="error",
                    message=f'Contains banned corporate cliché: "{phrase}". Rewrite factually.',
                )
            )
            score -= 18

    # 2. Hard character budget
    if char_count > limit:
        violations.append(
            CriticViolation(
                platform=norm,
                rule="char_limit",
                severity="error",
                message=f"Exceeds {norm} limit ({char_count}/{limit} chars).",
            )
        )
        score -= 25
    elif norm == "twitter" and char_count > 240:
        violations.append(
            CriticViolation(
                platform=norm,
                rule="twitter_punchiness",
                severity="warning",
                message=f"X draft is {char_count} chars; target <= 240 chars for clean repost headroom.",
            )
        )
        score -= 5

    # 3. LinkedIn readability & specific engagement CTA
    if norm == "linkedin":
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if len(paragraphs) < 2 and char_count > 180:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="readability_breaks",
                    severity="error",
                    message="LinkedIn post lacks double line breaks (\\n\\n) for scannability.",
                )
            )
            score -= 15
        long_blocks = [p for p in paragraphs if len(p) > 280 and not p.startswith(("-", "•", "🔹", "🚀", "💡", "📊"))]
        if long_blocks:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="paragraph_length",
                    severity="warning",
                    message="A LinkedIn paragraph exceeds 2 lines (~280 chars). Split for mobile readability.",
                )
            )
            score -= 8
        if "?" not in plain:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="engagement_question",
                    severity="error",
                    message="LinkedIn post must end with a specific, open-ended question.",
                )
            )
            score -= 12
        else:
            for generic in GENERIC_CTAS:
                if generic in lower:
                    violations.append(
                        CriticViolation(
                            platform=norm,
                            rule="generic_cta",
                            severity="warning",
                            message=f'Replace generic CTA ("{generic}") with a topic-specific technical question.',
                        )
                    )
                    score -= 8
                    break
        if not (2 <= len(hashtags) <= 6):
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="hashtag_count",
                    severity="warning",
                    message=f"LinkedIn targets 3-6 specific hashtags (found {len(hashtags)}).",
                )
            )
            score -= 6

    # 4. Twitter/X hashtag & conciseness check
    if norm == "twitter" and len(hashtags) > 3:
        violations.append(
            CriticViolation(
                platform=norm,
                rule="hashtag_count",
                severity="warning",
                message=f"X targets 1-2 focused hashtags (found {len(hashtags)}).",
            )
        )
        score -= 6

    # 5. Instagram hook & hashtags
    if norm == "instagram":
        first_line = raw.splitlines()[0].strip() if raw.splitlines() else ""
        if len(first_line) > 150:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="instagram_hook",
                    severity="warning",
                    message="Instagram line 1 hook should stay under 150 chars before fold.",
                )
            )
            score -= 6
        if len(hashtags) < 5:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="hashtag_count",
                    severity="warning",
                    message=f"Instagram targets 8-15 relevant hashtags (found {len(hashtags)}).",
                )
            )
            score -= 6

    # 6. Substack structural depth & safe HTML
    if norm == "substack":
        if "<script" in raw.lower() or "javascript:" in raw.lower():
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="unsafe_html",
                    severity="error",
                    message="Substack HTML contained forbidden script or javascript: payload.",
                )
            )
            score -= 30
        if "<h2" not in raw.lower() or "<p" not in raw.lower():
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="substack_structure",
                    severity="warning",
                    message="Substack article should include semantic <h2> headings and <p> paragraphs.",
                )
            )
            score -= 10
        if char_count < 350:
            violations.append(
                CriticViolation(
                    platform=norm,
                    rule="substack_depth",
                    severity="warning",
                    message=f"Substack article is short ({char_count} chars); expand with deeper analysis.",
                )
            )
            score -= 10

    clamped = max(0, min(100, score))
    has_blocking = any(v.severity == "error" for v in violations)
    return PlatformScore(
        platform=norm,
        score=clamped,
        char_count=char_count,
        char_limit=limit,
        hashtag_count=len(hashtags),
        passed=not has_blocking and clamped >= 75,
        violations=violations,
    )


def evaluate_scorecard(platforms_content: dict[str, str]) -> EditorialScorecard:
    """Compute aggregate 0-100 scorecard across all drafted channels."""
    if not platforms_content:
        return EditorialScorecard(overall_score=0, passed=False)
    scores: dict[str, PlatformScore] = {}
    all_violations: list[CriticViolation] = []
    for plat, content in platforms_content.items():
        ps = evaluate_platform_copy(plat, content)
        scores[ps.platform] = ps
        all_violations.extend(ps.violations)

    avg = round(sum(s.score for s in scores.values()) / len(scores))
    all_passed = all(s.passed for s in scores.values())
    return EditorialScorecard(
        overall_score=avg,
        passed=all_passed,
        platform_scores=scores,
        violations=all_violations,
    )
