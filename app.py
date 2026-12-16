"""Run the Folio web workspace and terminal assistant."""

import argparse
import getpass
from datetime import datetime
from functools import lru_cache
from http.cookies import CookieError, SimpleCookie
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sqlite3
import ssl
import sys
from threading import BoundedSemaphore, Thread
from urllib.parse import urlsplit

from src import financial_assistant as assistant
from src.model_context import forecast_rows
from src.response import answer
from src.security import AccessControl, SESSION_TTL, audit, configure_audit, password_bytes, profile_id, question_text

WEB = Path(__file__).resolve().parent / "web"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/login": ("login.html", "text/html"),
    "/login.js": ("login.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
    "/dashboard.js": ("dashboard.js", "text/javascript"),
    "/folio.png": ("folio.png", "image/png"),
}
SESSION_COOKIE = "folio_session"

RECORD_FIELDS = {
    "monthly_income": "income",
    "monthly_expense_total": "expenses",
    "actual_savings": "savings",
    "savings_rate": "rate",
    "emergency_fund": "reserve",
    "debt_to_income_ratio": "debt",
    "credit_score": "credit",
    "budget_goal": "budget",
}


def iso_date(value):
    for pattern in ("%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value), pattern).date().isoformat()
        except ValueError:
            continue
    return None


@lru_cache(maxsize=1)
def workspace():
    frame = assistant.load_dataset()
    profiles = assistant.load_user_ids(frame)
    records = {profile: [] for profile in profiles}
    for row in frame.itertuples(index=False):
        date = iso_date(row.date)
        if date is None:
            continue
        record = {"date": date, "profile": row.user_id}
        for column, key in RECORD_FIELDS.items():
            value = getattr(row, column, None)
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            record[key] = number if math.isfinite(number) else None
        for column, key in (("category", "category"), ("cash_flow_status", "cashFlow")):
            value = getattr(row, column, None)
            record[key] = value if isinstance(value, str) else None
        records[row.user_id].append(record)
    for profile_records in records.values():
        profile_records.sort(key=lambda row: row["date"], reverse=True)
    anomalies = forecast_rows(assistant.ANOMALY_PATH)
    forecasts = forecast_rows(assistant.OUTPUT_PATH / "future_financial_forecast.csv")
    return frame, records, anomalies, forecasts


class WorkspaceServer(ThreadingHTTPServer):
    def __init__(self, address, origins=None, tls=None, access=None, *,
                 behind_https_proxy=False, frontend_origins=()):
        self.access = access or AccessControl()
        self.tls = tls
        self.https = bool(tls) or behind_https_proxy
        self.frontend_origins = frozenset(frontend_origins)
        self.workers = BoundedSemaphore(24)
        self.password_workers = BoundedSemaphore(2)
        super().__init__(address, WorkspaceHandler)
        scheme = "https" if self.https else "http"
        self.origins = origins or {f"{scheme}://{host}:{self.server_port}" for host in ("127.0.0.1", "localhost")}

    def process_request(self, request, client_address):
        if not self.workers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.workers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(15)
            if self.tls:
                try:
                    request = self.tls.wrap_socket(request, server_side=True)
                except OSError:
                    self.shutdown_request(request)
                    return
            super().process_request_thread(request, client_address)
        finally:
            self.workers.release()


class WorkspaceHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # The default HTTP logger can record attacker-controlled URLs or headers.
        pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed_request(self):
        origin = self.headers.get("Origin")
        scheme = "https" if self.server.https else "http"
        host_origin = f"{scheme}://{self.headers.get('Host', '')}"
        default_port = ":443" if self.server.https else ":80"
        normalized_host = host_origin.removesuffix(default_port)
        allowed = {item.removesuffix(default_port) for item in self.server.origins}
        if normalized_host in allowed and (origin in (None, normalized_host, host_origin)
                                           or origin in self.server.frontend_origins):
            if self.headers.get("Sec-Fetch-Site") not in {"cross-site", "same-site"} or self.command == "GET":
                return True
        audit("request_origin_denied")
        self.json({"error": "Request origin is not allowed."}, HTTPStatus.FORBIDDEN)
        return False

    def respond(self, status, content, content_type, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        if self.server.https:
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        for header, value in headers:
            self.send_header(header, value)
        self.end_headers()
        self.wfile.write(content)

    def json(self, content, status=HTTPStatus.OK, headers=()):
        self.respond(status, json.dumps(content, allow_nan=False).encode(), "application/json; charset=utf-8", headers)

    def session_token(self):
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
        except CookieError:
            return ""
        return cookie[SESSION_COOKIE].value if SESSION_COOKIE in cookie else ""

    def current_profile(self):
        return self.server.access.sessions.profile(self.session_token())

    def read_json(self, fields):
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding") or not lengths[0].isdigit():
            raise ValueError
        length = int(lengths[0])
        if not 0 < length <= 8192:
            raise ValueError
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError
        payload = json.loads(data.decode("utf-8"))
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError
        return payload

    def authorize(self):
        profile = self.current_profile()
        if profile is None:
            audit("access_denied")
            self.json({"error": "Sign in to continue."}, HTTPStatus.UNAUTHORIZED)
        return profile

    def within_limit(self, limiter, key, maximum):
        if limiter.allow(key, maximum):
            return True
        audit("rate_limited")
        self.json({"error": "Too many requests. Try again in a minute."}, HTTPStatus.TOO_MANY_REQUESTS,
                  headers=(("Retry-After", "60"),))
        return False

    def do_GET(self):
        if not self.allowed_request():
            return
        path = self.path.partition("?")[0]
        profile = self.current_profile()
        if (path == "/" and profile is None) or (path == "/login" and profile is not None):
            destination = "/login" if profile is None else "/"
            self.respond(HTTPStatus.SEE_OTHER, b"", "text/plain", (("Location", destination),))
            return
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            self.respond(HTTPStatus.OK, (WEB / filename).read_bytes(), content_type)
            return
        if path != "/api/workspace":
            self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
            return
        if self.authorize() is None:
            return
        if not self.within_limit(self.server.access.request_rate, ("workspace", profile), 60):
            return
        try:
            frame, records, anomalies, forecasts = workspace()
            self.json({
                "profile": profile,
                "records": records[profile],
                "anomalies": None if not anomalies else [
                    iso_date(row["date"]) for row in anomalies
                    if row.get("anomaly_flag") == "1" and row["user_id"] == profile
                ],
                "forecasts": forecasts,
                "personalForecast": assistant.forecast_profile(assistant.get_user_data(frame, profile)),
            })
        except (OSError, ValueError, KeyError):
            audit("workspace_failure")
            self.json({"error": "The financial records could not be loaded."}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        if not self.allowed_request():
            return
        path = self.path.partition("?")[0]
        if path not in {"/api/login", "/api/logout", "/api/assistant"}:
            self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self.json({"error": "Send the request as JSON."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        if path == "/api/login":
            self.login()
        elif path == "/api/logout":
            self.server.access.sessions.revoke(self.session_token())
            audit("logout")
            self.json({}, headers=(self.session_header("", 0),))
        else:
            self.answer_question()

    def session_header(self, token, max_age):
        secure = "; Secure" if self.server.https else ""
        return "Set-Cookie", f"{SESSION_COOKIE}={token}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Strict{secure}"

    def login(self):
        limit = self.server.access.login_rate
        if not self.within_limit(limit, ("ip", self.client_address[0]), 10):
            return
        try:
            payload = self.read_json({"profile", "password"})
            profile = profile_id(payload["profile"])
            password = payload["password"]
            password_bytes(password)
        except (ValueError, RecursionError):
            self.json({"error": "Enter a valid profile ID and password."}, HTTPStatus.BAD_REQUEST)
            return
        if not self.within_limit(limit, ("profile", profile), 6):
            return
        if not self.server.password_workers.acquire(blocking=False):
            self.json({"error": "Sign-in is busy. Try again shortly."}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        try:
            verified = self.server.access.credentials.verify(profile, password)
        except (OSError, sqlite3.Error, ValueError):
            audit("credential_store_failure")
            self.json({"error": "Sign-in is temporarily unavailable."}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        finally:
            self.server.password_workers.release()
        if not verified:
            audit("login_failure")
            self.json({"error": "Invalid profile ID or password."}, HTTPStatus.UNAUTHORIZED)
            return

        token = self.server.access.sessions.issue(profile, self.session_token())
        audit("login_success")
        self.json({}, headers=(self.session_header(token, SESSION_TTL),))

    def answer_question(self):
        profile = self.authorize()
        if profile is None:
            return
        if not self.within_limit(self.server.access.request_rate, ("assistant", profile), 12):
            return
        try:
            question = question_text(self.read_json({"question"})["question"])
        except (ValueError, RecursionError):
            self.json({"error": "Enter a question of 1 to 500 valid characters."}, HTTPStatus.BAD_REQUEST)
            return
        try:
            frame, _, _, _ = workspace()
            selected = assistant.get_user_data(frame, profile)
            self.json(answer(question, selected))
        except Exception:
            audit("assistant_failure")
            self.json({"error": "The assistant could not answer right now. Try again."}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--web-only", action="store_true", help="Run the browser workspace without a terminal prompt.")
    parser.add_argument("--create-account", metavar="PROFILE", help="Provision a password for an existing dataset profile.")
    parser.add_argument("--bind", default="127.0.0.1", help="Listener address. Public listeners require HTTPS.")
    parser.add_argument("--origin", help="Canonical external origin for HTTPS, including the port if nondefault.")
    parser.add_argument("--tls-cert", type=Path, help="HTTPS certificate chain in PEM format.")
    parser.add_argument("--tls-key", type=Path, help="HTTPS private key in PEM format.")
    args = parser.parse_args()
    configure_audit()
    access = AccessControl()
    if args.create_account:
        try:
            profile = profile_id(args.create_account)
            if profile not in assistant.load_user_ids(assistant.load_dataset()):
                parser.error("The profile does not exist in the dataset.")
            password = getpass.getpass("New password (12 characters minimum): ")
            if password != getpass.getpass("Confirm password: "):
                parser.error("The passwords differ.")
            access.credentials.provision(profile, password)
        except sqlite3.IntegrityError:
            parser.error("An account already exists for this profile.")
        except (OSError, ValueError) as error:
            parser.error(str(error))
        audit("account_created", "operator")
        print("Account created.")
        return

    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("Supply both --tls-cert and --tls-key.")
    if args.bind != "127.0.0.1" and not (args.tls_cert and args.origin):
        parser.error("A non-loopback listener requires an HTTPS certificate and canonical origin.")
    tls = None
    if args.tls_cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(args.tls_cert, args.tls_key)
    if args.origin:
        origin = urlsplit(args.origin)
        if not tls or origin.scheme != "https" or not origin.hostname or origin.username or origin.path or origin.query or origin.fragment:
            parser.error("--origin must be an HTTPS origin without a path, credentials or query.")
    terminal_active = sys.stdin.isatty() and not args.web_only

    with WorkspaceServer((args.bind, args.port), {args.origin} if args.origin else None, tls, access) as server:
        scheme = "https" if tls else "http"
        display_origin = args.origin or f"{scheme}://{args.bind}:{server.server_port}"
        print(f"Folio is running at {display_origin}", flush=True)
        try:
            if not terminal_active:
                server.serve_forever()
                return

            frame, _, _, _ = workspace()
            web_thread = Thread(target=server.serve_forever, name="folio-web", daemon=True)
            web_thread.start()
            try:
                assistant.run_terminal(frame, access=access)
            finally:
                server.shutdown()
                web_thread.join()
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
