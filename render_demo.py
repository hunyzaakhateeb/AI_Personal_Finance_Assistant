"""Run only the shareable sample dataset behind Render's HTTPS load balancer."""

import hmac
import os
from urllib.parse import urlsplit

from app import WorkspaceServer, assistant, workspace
from src import financial_intent
from src.security import AccessControl, audit, configure_audit, password_bytes


class DemoCredentials:
    """A single demo password, restricted to profiles in the bundled snapshot."""

    def __init__(self, profiles, password):
        self.profiles = frozenset(profiles)
        self.password = password_bytes(password)

    def verify(self, profile, password):
        return hmac.compare_digest(self.password, password_bytes(password)) and profile in self.profiles


def https_origin(value):
    parsed = urlsplit(value)
    if not parsed.hostname or value != f"https://{parsed.hostname}":
        raise ValueError("Expected an HTTPS origin without a path or port.")
    return value


def main():
    if os.environ.get("RENDER") != "true":
        raise SystemExit("Use app.py locally. This entry point requires Render HTTPS.")
    configure_audit()
    if os.environ.get("FOLIO_ENABLE_GEMINI") == "1":
        if financial_intent.genai is None:
            audit("gemini_sdk_unavailable")
        elif not financial_intent.API_KEY:
            audit("gemini_key_missing")
        else:
            audit("gemini_configured")
    origin = https_origin(os.environ["RENDER_EXTERNAL_URL"])
    frontend = os.environ.get("FOLIO_SITE_ORIGIN")
    sites = {https_origin(frontend)} if frontend else set()

    # Never select the operator's local financial files or credential store.
    demo = assistant.PROJECT_ROOT / "data" / "demo"
    assistant.DATASET_PATH = demo / "cleaned_financial_data.csv"
    assistant.ANOMALY_PATH = demo / "anomaly_detection_results.csv"
    assistant.OUTPUT_PATH = demo
    if os.environ.get("FOLIO_ENCRYPTED_DATA_DIR"):
        raise SystemExit("The public demo must use the bundled sample files.")
    _, profiles, anomalies, forecasts = workspace()
    if not profiles or not anomalies or not forecasts:
        raise SystemExit("Incomplete demo snapshot.")
    access = AccessControl(credentials=DemoCredentials(profiles, os.environ["FOLIO_DEMO_PASSWORD"]))
    with WorkspaceServer(("0.0.0.0", int(os.environ["PORT"])), {origin}, access=access,
                         behind_https_proxy=True, frontend_origins=sites) as server:
        print(f"Folio demo ready with {len(profiles)} profiles", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
