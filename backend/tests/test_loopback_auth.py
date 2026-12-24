from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.api import SESSION_COOKIE_NAME, SESSION_TOKEN_HEADER, _token_matches, create_app
from backend.config import AppConfig
from backend.ingest import ingest_folder


def _make_photo(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 48), color=(40, 120, 200)).save(path, format="JPEG", quality=90)


def test_loopback_auth_disabled_when_token_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LUMINA_SESSION_TOKEN", raising=False)
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=tmp_path / "catalog", config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/stats").status_code == 200
        hs = client.post("/api/auth/session")
        assert hs.status_code == 200
        assert hs.json() == {"authenticated": True}
        assert SESSION_COOKIE_NAME not in hs.cookies


def test_loopback_auth_enforces_token_and_cookie_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LUMINA_SESSION_TOKEN", raising=False)
    token = "a" * 64
    photos_dir = tmp_path / "photos"
    data_dir = tmp_path / "catalog"
    _make_photo(photos_dir / "sample.jpg")

    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    shutdown_calls: list[bool] = []
    app = create_app(
        cfg,
        data_dir=data_dir,
        shutdown_cb=lambda: shutdown_calls.append(True),
        config_path=tmp_path / "config.yaml",
        session_token=token,
    )
    with TestClient(app) as client:
        db = app.state.db
        folder = db.add_or_get_folder(str(photos_dir))
        assert ingest_folder(db, folder, data_dir, cfg.ingestion).new_photos == 1
        pid = int(db.get_conn().execute("SELECT id FROM photos LIMIT 1").fetchone()["id"])

        # /health and CORS OPTIONS preflight stay accessible without token.
        assert client.get("/health").status_code == 200
        preflight = client.options(
            "/api/auth/session",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": SESSION_TOKEN_HEADER,
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
        assert preflight.headers.get("access-control-allow-credentials") == "true"

        # Untrusted origins still get 403 even with a valid token.
        assert (
            client.get(
                "/api/stats",
                headers={"Origin": "https://evil.invalid", SESSION_TOKEN_HEADER: token},
            ).status_code
            == 403
        )

        # Non-ASCII token comparisons must safely return False without TypeError.
        assert _token_matches("é" * 64, token) is False

        # Unauthenticated and wrong-token requests fail with 401.
        for bad_headers in ({}, {SESSION_TOKEN_HEADER: "wrong"}, {SESSION_TOKEN_HEADER: "0" * 64}):
            assert client.get("/api/stats", headers=bad_headers).status_code == 401
            assert client.get(f"/api/media/thumb/{pid}", headers=bad_headers).status_code == 401
            assert client.get("/events/progress", headers=bad_headers).status_code == 401
            assert client.post("/api/auth/session", headers=bad_headers).status_code == 401
            assert client.post("/api/shutdown", headers=bad_headers).status_code == 401
        assert shutdown_calls == []

        # Same-site handshake issues HttpOnly; SameSite=Strict opaque cookie (not the raw token).
        hs_strict = client.post(
            "/api/auth/session",
            headers={SESSION_TOKEN_HEADER: token, "Origin": "http://127.0.0.1:5173"},
        )
        assert hs_strict.status_code == 200
        assert hs_strict.headers.get("cache-control") == "no-store"
        set_cookie_strict = hs_strict.headers.get("set-cookie", "").lower()
        assert f"{SESSION_COOKIE_NAME}=" in set_cookie_strict
        assert "httponly" in set_cookie_strict
        assert "samesite=strict" in set_cookie_strict
        assert token not in set_cookie_strict

        # Cookie alone authenticates read-only media routes, NOT JSON/mutation endpoints.
        assert client.get(f"/api/media/thumb/{pid}").status_code == 200
        assert client.get(f"/api/media/full/{pid}").status_code == 200
        assert client.get("/api/stats").status_code == 401
        assert client.post("/api/backups").status_code == 401
        assert client.post("/api/shutdown").status_code == 401
        assert shutdown_calls == []

        # Cross-site trusted Tauri origin gets HttpOnly; SameSite=None; Secure cookie.
        hs_tauri = client.post(
            "/api/auth/session",
            headers={SESSION_TOKEN_HEADER: token, "Origin": "http://tauri.localhost"},
        )
        assert hs_tauri.status_code == 200
        set_cookie_tauri = hs_tauri.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie_tauri
        assert "samesite=none" in set_cookie_tauri
        assert "secure" in set_cookie_tauri
        assert hs_tauri.headers.get("access-control-allow-origin") == "http://tauri.localhost"
        assert hs_tauri.headers.get("access-control-allow-credentials") == "true"

        # Header token works on JSON endpoints and /api/shutdown.
        client.cookies.clear()
        assert client.get("/api/stats", headers={SESSION_TOKEN_HEADER: token}).status_code == 200
        with client.stream(
            "GET", "/events/progress", headers={SESSION_TOKEN_HEADER: token}
        ) as stream:
            assert stream.status_code == 200
            assert client.post("/api/shutdown", headers={SESSION_TOKEN_HEADER: token}).status_code == 200
        assert shutdown_calls == [True]


def test_loopback_auth_reads_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_token = "b" * 64
    monkeypatch.setenv("LUMINA_SESSION_TOKEN", env_token)
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=tmp_path / "catalog", config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        assert client.get("/api/stats").status_code == 401
        assert (
            client.get("/api/stats", headers={SESSION_TOKEN_HEADER: env_token}).status_code == 200
        )
