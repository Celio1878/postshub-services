"""FastAPI REST endpoints for posts, AI copywriting, Vision-to-Post, covers, RAG feeds, schedule, and credentials."""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.ai.editorial_critic import EditorialScorecard, evaluate_scorecard
from app.ai.pipeline import SourceArticleInput, VisionPostAnalysis
from app.covers.generator import CoverAspectRatio, CoverBackendId
from app.feeds.fetcher import BUILTIN_TOPICS
from app.llm import LLMProvider, ModelInfo
from app.scheduler.worker import LocalScheduleManager
from app.services.orchestrator import PostHubService

router = APIRouter(prefix="/api", tags=["posthub"])


def get_service(request: Request) -> PostHubService:
    svc: PostHubService = request.app.state.service
    return svc


def get_llm(request: Request) -> LLMProvider:
    llm: LLMProvider = request.app.state.llm_provider
    return llm


def get_scheduler(request: Request) -> LocalScheduleManager:
    sched: LocalScheduleManager = request.app.state.scheduler
    return sched


# ------------------------------------------------------------------
# Request / Response Models
# ------------------------------------------------------------------
class ModelsOverviewResponse(BaseModel):
    models: list[ModelInfo]
    cover_backends: dict[str, Any]
    settings: dict[str, Any]


class LocalSettingsPatch(BaseModel):
    llm_fast_model: str | None = None
    llm_deep_model: str | None = None
    llm_vision_model: str | None = None
    cover_backend: CoverBackendId | None = None
    image_host_provider: str | None = None
    cloudinary_cloud_name: str | None = None
    cloudinary_upload_preset: str | None = None
    queue_alerts: bool | None = None
    publish_success_alerts: bool | None = None


class GenerateAiRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    platforms: list[str] = Field(default_factory=lambda: ["linkedin", "twitter"])
    topic: str = ""
    tone: str = ""
    articles: list[SourceArticleInput] = Field(default_factory=list)
    use_voice_memory: bool = True
    include_hooks: bool = True
    model: str | None = None


class RefineAiRequest(BaseModel):
    current_text: str = Field(min_length=1, max_length=12000)
    instruction: str = Field(min_length=1, max_length=1200)
    platform: str = "linkedin"
    tone: str = ""


class ScoreDraftRequest(BaseModel):
    platforms: dict[str, str]


class VisionAnalyzeRequest(BaseModel):
    image_base64: str = Field(min_length=16)
    hint: str = ""
    tone: str = ""


class CoverGenerateRequest(BaseModel):
    headline: str = ""
    prompt: str = ""
    badge: str = "POSTHUB"
    subtitle: str = "@postshub · Local Studio"
    theme_id: str = "midnight_cobalt"
    aspect_ratio: CoverAspectRatio = "16:9"
    backend: CoverBackendId | None = None
    overlay_text: bool = True
    auto_craft_prompt: bool = False
    post_text: str = ""
    topic_label: str = ""


class MediaUploadRequest(BaseModel):
    data_base64: str = Field(min_length=8)
    content_type: str = "image/png"


class CreatePostRequest(BaseModel):
    platforms: list[str] = Field(default_factory=lambda: ["linkedin"])
    content: str = ""
    contentByPlatform: dict[str, str] | None = None
    headline: str | None = None
    substack_article: dict[str, Any] | str | None = None
    media_id: str | None = None
    image_url: str | None = None
    image_prompt: str | None = None
    hook_variants: list[dict[str, Any]] | None = None
    editorial_scorecard: dict[str, Any] | None = None
    editorial_score: int | None = None
    publish_now: bool = False


class UpdatePostRequest(BaseModel):
    headline: str | None = None
    post_text: str | None = None
    x_post_text: str | None = None
    facebook_post: str | None = None
    instagram_caption: str | None = None
    substack_article: dict[str, Any] | str | None = None
    media_id: str | None = None
    image_url: str | None = None


class FetchFeedsRequest(BaseModel):
    topic_key: str = "ai_engineering"
    custom_urls: list[str] = Field(default_factory=list)


class AddCustomFeedRequest(BaseModel):
    label: str
    url: str
    feed_type: str = "rss"
    topic_key: str = "ai_engineering"


class TriggerPipelineRequest(BaseModel):
    topic: str = "ai_engineering"


class NotificationsReadRequest(BaseModel):
    notification_id: str | None = None


class SubstackReauthStartRequest(BaseModel):
    cookie: str | None = None
    publication_id: str | None = None


class SubstackReauthCompleteRequest(BaseModel):
    code: str = Field(min_length=4, max_length=16)
    cookie: str | None = None
    publication_id: str | None = None


class OAuthStartRequest(BaseModel):
    platform: str
    source: str = "web"
    redirect_uri: str = ""
    credentials: dict[str, Any] | None = None


class BackupExportRequest(BaseModel):
    include_credentials: bool = False
    passphrase: str = ""


class MetaSelectPageRequest(BaseModel):
    page_id: str


# ------------------------------------------------------------------
# Models & Settings
# ------------------------------------------------------------------
@router.get("/models", response_model=ModelsOverviewResponse)
async def list_models(
    llm: LLMProvider = Depends(get_llm),
    svc: PostHubService = Depends(get_service),
) -> ModelsOverviewResponse:
    models = await llm.list_models()
    return ModelsOverviewResponse(
        models=models,
        cover_backends=svc.cover_backends_info(),
        settings=svc.get_app_settings(),
    )


@router.get("/settings/local")
def get_local_settings(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    return svc.get_app_settings()


@router.put("/settings/local")
def update_local_settings(
    body: LocalSettingsPatch,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return svc.update_app_settings(body.model_dump(exclude_none=True))


# ------------------------------------------------------------------
# AI Copywriting, Critic Scorecard, Vision-to-Post
# ------------------------------------------------------------------
@router.post("/ai/generate")
async def ai_generate(
    body: GenerateAiRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    bundle = await svc.generate_content(
        prompt=body.prompt,
        platforms=body.platforms,
        topic=body.topic,
        tone=body.tone,
        articles=body.articles,
        use_voice_memory=body.use_voice_memory,
        include_hooks=body.include_hooks,
        model_override=body.model,
    )
    return bundle.model_dump()


@router.post("/ai/refine")
async def ai_refine(
    body: RefineAiRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.refine_content(
        current_text=body.current_text,
        instruction=body.instruction,
        platform=body.platform,
        tone=body.tone,
    )


@router.post("/ai/score", response_model=EditorialScorecard)
def ai_score(body: ScoreDraftRequest) -> EditorialScorecard:
    return evaluate_scorecard(body.platforms)


@router.post("/ai/vision", response_model=VisionPostAnalysis)
async def ai_vision(
    body: VisionAnalyzeRequest,
    svc: PostHubService = Depends(get_service),
) -> VisionPostAnalysis:
    return await svc.analyze_vision_post(
        image_base64=body.image_base64,
        user_hint=body.hint,
        tone=body.tone,
    )


# ------------------------------------------------------------------
# Covers & Local Media
# ------------------------------------------------------------------
@router.get("/covers/backends")
def list_cover_backends(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    return svc.cover_backends_info()


@router.post("/covers/generate")
async def generate_cover(
    body: CoverGenerateRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.generate_cover(
        headline=body.headline,
        prompt=body.prompt,
        badge=body.badge,
        subtitle=body.subtitle,
        theme_id=body.theme_id,
        aspect_ratio=body.aspect_ratio,
        backend=body.backend,
        overlay_text=body.overlay_text,
        auto_craft_prompt=body.auto_craft_prompt,
        post_text=body.post_text,
        topic_label=body.topic_label,
    )


@router.post("/media/upload")
def upload_media(
    body: MediaUploadRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    raw_b64 = body.data_base64.split(",", 1)[1] if "," in body.data_base64 else body.data_base64
    try:
        data = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
    return svc.save_media_bytes(data=data, mime_type=body.content_type, backend="upload")


@router.get("/media/{media_id}")
def get_media(media_id: str, svc: PostHubService = Depends(get_service)) -> Response:
    found = svc.read_media(media_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Media asset not found")
    data, mime = found
    return Response(content=data, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------
# Posts & Queue
# ------------------------------------------------------------------
@router.get("/posts")
def list_posts(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: str | None = None,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return svc.list_posts(limit=limit, offset=offset, status=status)


@router.get("/queue")
def get_queue(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    data = svc.list_posts(limit=100, offset=0)
    return {
        "items": [
            {**item, "target_platforms": item.get("platforms", [])}
            for item in data["items"]
        ]
    }


@router.get("/posts/{post_id}")
def get_post(post_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    post = svc.get_post(post_id)
    if post is None:
        raise HTTPException(status_code=404, detail="Post not found")
    return post


@router.post("/posts")
async def create_post(
    body: CreatePostRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    created = svc.create_post(
        {
            **body.model_dump(),
            "status": "APPROVED" if body.publish_now else "AWAITING_APPROVAL",
        }
    )
    if body.publish_now:
        created = await svc.publish_post(created["post_id"])
    return {"success": True, "postId": created["post_id"], "status": created["status"], "post": created}


@router.patch("/posts/{post_id}")
def update_post(
    post_id: str,
    body: UpdatePostRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    updated = svc.update_post(post_id, body.model_dump(exclude_none=True))
    if updated is None:
        raise HTTPException(status_code=404, detail="Post not found")
    return {"success": True, "post": updated}


@router.delete("/posts/{post_id}")
def delete_post(post_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, bool]:
    if not svc.delete_post(post_id):
        raise HTTPException(status_code=404, detail="Post not found")
    return {"success": True}


@router.post("/posts/{post_id}/approve")
async def approve_post(post_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    if svc.get_post(post_id) is None:
        raise HTTPException(status_code=404, detail="Post not found")
    svc.update_post(post_id, {"status": "APPROVED"})
    published = await svc.publish_post(post_id, only_unpublished=False)
    return {"success": published["status"] in ("PUBLISHED", "DRAFT_CREATED"), "post": published}


@router.post("/posts/{post_id}/reject")
def reject_post(post_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    updated = svc.update_post(post_id, {"status": "REJECTED"})
    if updated is None:
        raise HTTPException(status_code=404, detail="Post not found")
    return {"success": True, "post": updated}


@router.post("/posts/{post_id}/retry")
async def retry_post(post_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    if svc.get_post(post_id) is None:
        raise HTTPException(status_code=404, detail="Post not found")
    published = await svc.publish_post(post_id, only_unpublished=True)
    return {
        "success": published["status"] in ("PUBLISHED", "DRAFT_CREATED"),
        "postId": post_id,
        "retried_channels": published.get("platforms", []),
        "post": published,
    }


# ------------------------------------------------------------------
# Feeds & Pipeline & Schedule
# ------------------------------------------------------------------
@router.get("/feeds/topics")
def list_builtin_topics() -> dict[str, Any]:
    return {
        "topics": [
            {"key": t.key, "label": t.label, "angle": t.angle, "source_count": len(t.sources)}
            for t in BUILTIN_TOPICS
        ]
    }


@router.post("/feeds/fetch")
async def fetch_feeds(
    body: FetchFeedsRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.fetch_curated_feeds(body.topic_key, custom_urls=body.custom_urls)


@router.get("/feeds/custom")
def list_custom_feeds(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    return {"items": svc.list_custom_feeds()}


@router.post("/feeds/custom")
def add_custom_feed(
    body: AddCustomFeedRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return svc.add_custom_feed(
            label=body.label,
            url=body.url,
            feed_type=body.feed_type,
            topic_key=body.topic_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/feeds/custom/{feed_id}")
def delete_custom_feed(feed_id: str, svc: PostHubService = Depends(get_service)) -> dict[str, bool]:
    if not svc.delete_custom_feed(feed_id):
        raise HTTPException(status_code=404, detail="Custom feed not found")
    return {"success": True}


@router.get("/schedule")
def get_schedule(
    svc: PostHubService = Depends(get_service),
    scheduler: LocalScheduleManager = Depends(get_scheduler),
) -> dict[str, Any]:
    cfg = svc.get_schedule()
    cfg["next_runs"] = scheduler.list_next_runs()
    return cfg


@router.put("/schedule")
def update_schedule(
    body: dict[str, Any],
    svc: PostHubService = Depends(get_service),
    scheduler: LocalScheduleManager = Depends(get_scheduler),
) -> dict[str, Any]:
    saved = svc.save_schedule(body)
    next_runs = scheduler.sync_schedule(
        enabled=bool(saved["enabled"]),
        times=list(saved["times"]),
        timezone=str(saved["timezone"]),
        active_topics=list(saved["active_topics"]),
    )
    saved["next_runs"] = next_runs
    return {"success": True, "status": "saved", "schedule": saved}


@router.post("/pipeline/trigger")
async def trigger_pipeline(
    body: TriggerPipelineRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.trigger_pipeline(body.topic, from_scheduler=False)


# ------------------------------------------------------------------
# Encrypted Credentials & OAuth
# ------------------------------------------------------------------
@router.get("/credentials")
async def get_credentials(
    verify: bool = False,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.get_credentials(verify=verify)


@router.put("/credentials")
def update_credentials(
    body: dict[str, Any],
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    settings = svc.save_credentials(body)
    return {"success": True, "settings": settings}


@router.post("/credentials/discover")
async def discover_credentials(
    body: dict[str, Any],
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return await svc.discover_credentials(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/credentials/select-meta-page")
def select_meta_page(
    body: MetaSelectPageRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return svc.select_meta_page(body.page_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/credentials/oauth/start")
async def oauth_start(
    body: OAuthStartRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    return await svc.start_oauth(
        platform=body.platform,
        source=body.source,
        redirect_uri=body.redirect_uri,
        credentials=body.credentials,
    )


@router.get("/oauth/callback/{platform}", response_model=None)
async def oauth_loopback_callback(
    platform: str,
    request: Request,
    svc: PostHubService = Depends(get_service),
) -> Response:
    params = request.query_params
    err = params.get("error") or params.get("error_description")
    tab = "meta" if platform in ("facebook", "instagram", "meta") else platform
    base_web = request.app.state.settings.web_console_url

    if err:
        return RedirectResponse(url=f"{base_web}?tab={quote(tab)}&oauth_error={quote(err)}", status_code=302)

    try:
        res = await svc.exchange_pkce(
            {
                "platform": platform,
                "state": params.get("state") or "",
                "code": params.get("code") or "",
                "oauth_token": params.get("oauth_token") or "",
                "oauth_verifier": params.get("oauth_verifier") or "",
            }
        )
        if str(request.query_params.get("cli") or "") == "1":
            return HTMLResponse(
                f"<html><body style='font-family:sans-serif;background:#0b0f19;color:#f8fafc;padding:2rem'>"
                f"<h2>PostHub Connected ({platform.upper()})</h2>"
                f"<p>Tokens encrypted and stored in your local vault. You can close this window.</p>"
                f"</body></html>"
            )
        pages_flag = "&meta_pages=1" if len(res.get("pages") or []) > 1 else ""
        return RedirectResponse(url=f"{base_web}?tab={quote(tab)}&oauth_connected={quote(platform)}{pages_flag}", status_code=302)
    except ValueError as exc:
        return RedirectResponse(url=f"{base_web}?tab={quote(tab)}&oauth_error={quote(str(exc))}", status_code=302)


@router.post("/credentials/pkce-exchange")
async def pkce_exchange(
    body: dict[str, Any],
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return await svc.exchange_pkce(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/credentials/substack/reauth-start")
async def substack_reauth_start(
    body: SubstackReauthStartRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return await svc.start_substack_reauth(body.cookie, body.publication_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/credentials/substack/reauth-complete")
async def substack_reauth_complete(
    body: SubstackReauthCompleteRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return await svc.complete_substack_reauth(body.code, body.cookie, body.publication_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Analytics, Notifications, Backup & Wipe
# ------------------------------------------------------------------
@router.get("/analytics")
def get_analytics(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    return svc.get_analytics()


@router.get("/notifications")
def get_notifications(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    return {"notifications": svc.list_notifications(50)}


@router.post("/notifications/read")
def mark_notifications_read(
    body: NotificationsReadRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, bool]:
    svc.mark_notifications_read(body.notification_id)
    return {"success": True}


@router.get("/backup/export")
def export_backup_get(
    include_credentials: bool = False,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    if include_credentials:
        raise HTTPException(
            status_code=400,
            detail="Plaintext credential export over GET is disabled. Use POST /api/backup/export with a passphrase.",
        )
    return svc.export_backup(include_credentials=False)


@router.post("/backup/export")
def export_backup_post(
    body: BackupExportRequest,
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        return svc.export_backup(include_credentials=body.include_credentials, passphrase=body.passphrase)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/backup/import")
def import_backup(
    body: dict[str, Any],
    svc: PostHubService = Depends(get_service),
) -> dict[str, Any]:
    try:
        if "backup" in body and isinstance(body["backup"], dict):
            result = svc.import_backup(body["backup"], passphrase=str(body.get("passphrase") or ""))
        else:
            result = svc.import_backup(body, passphrase=str(body.get("passphrase") or ""))
        return {"success": True, **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/local-data")
def clear_local_data(svc: PostHubService = Depends(get_service)) -> dict[str, Any]:
    svc.clear_all_data()
    return {"success": True, "message": "All local PostHub desktop data cleared."}
