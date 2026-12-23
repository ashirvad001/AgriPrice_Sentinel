"""Loopback Playwright harness. Only use with a disposable SQLite copy."""
if __name__ == "__main__":
    import os
    import uvicorn
    from app.config import get_settings
    cfg = get_settings()
    if not cfg.DATABASE_URL.startswith("sqlite+") or cfg.AI_ENABLED or os.getenv("DISPOSABLE_PILOT") != "1":
        raise SystemExit("Use an isolated SQLite copy, AI_ENABLED=false and DISPOSABLE_PILOT=1")
    from app.app import app
    from tests.copilot_double import install
    install(app)
    uvicorn.run(app, host="127.0.0.1", port=8155, access_log=False)
