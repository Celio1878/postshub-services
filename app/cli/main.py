"""CLI entry point: `uv run posthub serve`, `health`, `doctor`, `connect`, and `export-openapi`."""

from __future__ import annotations

import asyncio
import json
import webbrowser
from pathlib import Path

import httpx
import typer
import uvicorn

from app.core.config import get_settings
from app.core.crypto import LocalSecretVault
from app.core.db import create_db_engine, ensure_secure_data_dir, init_db
from app.covers.generator import LocalCoverGenerator
from app.llm.ollama import OllamaLLMProvider
from app.services.orchestrator import PostHubService

cli = typer.Typer(name="posthub", help="PostHub Local-First Desktop Orchestrator CLI")


def _build_local_service() -> tuple[PostHubService, LocalSecretVault]:
    cfg = get_settings()
    ensure_secure_data_dir(cfg.data_dir)
    engine = create_db_engine(cfg)
    init_db(engine)
    vault = LocalSecretVault(cfg.data_dir, explicit_key=cfg.master_key, use_keyring=cfg.use_os_keyring)
    llm = OllamaLLMProvider(cfg)
    covers = LocalCoverGenerator(hf_home=cfg.hf_home, evict_ollama=llm.evict_models)
    return PostHubService(engine=engine, settings=cfg, vault=vault, llm=llm, cover_generator=covers), vault


@cli.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host (strictly 127.0.0.1 recommended for security)."),
    port: int = typer.Option(8010, help="Bind port (default 8010; avoids SpeakOn port 8000)."),
    reload: bool = typer.Option(False, help="Enable auto-reload for development."),
) -> None:
    """Start the local PostHub FastAPI server."""
    uvicorn.run("app.main:app", host=host, port=port, reload=reload)


@cli.command("health")
def health() -> None:
    """Check readiness of the running local PostHub server."""
    cfg = get_settings()
    url = f"http://{cfg.host}:{cfg.port}/health/ready"
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        resp = client.get(url)
        typer.echo(json.dumps(resp.json(), indent=2))
        if not resp.is_success:
            raise typer.Exit(code=1)


@cli.command("doctor")
def doctor() -> None:
    """Verify local vault backend, social channel health, and token age warnings (zero secrets printed)."""
    svc, vault = _build_local_service()
    creds_info = asyncio.run(svc.get_credentials(verify=True))
    report = {
        "vault_backend": vault.vault_backend,
        "configured_platforms": creds_info.get("configuredPlatforms", []),
        "credential_health": creds_info.get("credential_health", {}),
        "token_warnings": creds_info.get("token_warnings", []),
        "oauth_providers_available": creds_info.get("oauth_providers_available", {}),
    }
    typer.echo(json.dumps(report, indent=2))


@cli.command("connect")
def connect(
    platform: str = typer.Argument(..., help="Platform to connect: substack | linkedin | twitter | meta"),
) -> None:
    """Interactively connect a social channel and save credentials into the local encrypted vault."""
    plat = platform.lower().strip()
    svc, vault = _build_local_service()
    typer.echo(f"Using local encrypted vault backend: {vault.vault_backend}")

    if plat == "substack":
        raw_input = typer.prompt("Paste Substack `substack.sid` cookie or DevTools Copy-as-cURL", hide_input=True)
        res = asyncio.run(svc.discover_credentials({"platform": "substack", "cookie": raw_input}))
        pub = res["discovered"]["publicationId"]
        typer.echo(f"Connected Substack publication: {pub}.substack.com")
        reauth = asyncio.run(svc.start_substack_reauth(publication_id=pub))
        if reauth.get("elevated"):
            typer.echo("Silent elevation succeeded! Straight publishing is active.")
        else:
            typer.echo(reauth.get("message", "6-digit code sent."))
            code = typer.prompt("Enter 6-digit Substack verification code (or press Enter to skip)", default="")
            if code.strip():
                done = asyncio.run(svc.complete_substack_reauth(code.strip(), publication_id=pub))
                typer.echo(done.get("message", "Substack verified."))
        return

    oauth_res = asyncio.run(svc.start_oauth(platform=plat, source="cli"))
    if oauth_res.get("available") and oauth_res.get("auth_url"):
        typer.echo(f"Open this URL in your browser (make sure `posthub serve` is running):\n{oauth_res['auth_url']}")
        webbrowser.open(str(oauth_res["auth_url"]))
        return

    token = typer.prompt(f"Paste your {plat} access token", hide_input=True)
    res = asyncio.run(svc.discover_credentials({"platform": plat, "token": token}))
    typer.echo(f"Connected {plat}: {json.dumps(res.get('discovered', {}), indent=2)}")


@cli.command("export-openapi")
def export_openapi(
    output: Path = typer.Option(Path("openapi.json"), help="Output path for OpenAPI 3.1 JSON schema."),
) -> None:
    """Export FastAPI OpenAPI schema to JSON for typed web client generation."""
    from app.main import create_app

    app_instance = create_app(enable_scheduler=False)
    schema = app_instance.openapi()
    output.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Exported OpenAPI schema to {output.resolve()}")
