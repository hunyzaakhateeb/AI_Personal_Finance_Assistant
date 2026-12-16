"""Credentials, sessions, request validation and privacy-safe audit events."""

from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass, field
import getpass
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Lock
from time import monotonic
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SESSION_TTL = 12 * 60 * 60
AUDIT = logging.getLogger("folio.audit")


def configure_audit():
    if not AUDIT.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        AUDIT.addHandler(handler)
        AUDIT.setLevel(logging.INFO)
        AUDIT.propagate = False


def audit(event, channel="web"):
    AUDIT.info("event=%s channel=%s", event, channel)


def profile_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value.strip()):
        raise ValueError("Enter a valid profile ID.")
    return value.strip()


def password_bytes(value, minimum=1):
    if not isinstance(value, str) or not minimum <= len(value) <= 128:
        raise ValueError("Invalid password length.")
    return value.encode("utf-8")


def question_text(value):
    if not isinstance(value, str):
        raise ValueError("Enter a question of 1 to 500 characters.")
    question = unicodedata.normalize("NFC", value).strip()
    if not 0 < len(question) <= 500 or any(
        unicodedata.category(char).startswith("C") and char not in "\r\n\t\u200c\u200d"
        for char in question
    ):
        raise ValueError("Enter a question of 1 to 500 valid characters.")
    return " ".join(question.split())


def password_hash(password, salt):
    return hashlib.scrypt(password, salt=salt, n=2**16, r=8, p=2, maxmem=96 * 1024**2)


class Credentials:
    def __init__(self, directory=None):
        self.directory = Path(directory or os.environ.get("FOLIO_STATE_DIR") or ROOT / ".folio").resolve()
        self.database = self.directory / "accounts.sqlite3"
        self.dummy_salt = secrets.token_bytes(16)

    def provision(self, profile, password):
        encoded = password_bytes(password, minimum=12)
        salt = secrets.token_bytes(16)
        digest = password_hash(encoded, salt)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.directory.stat().st_mode & 0o077:
            raise ValueError("The Folio state directory requires owner-only permissions (0700).")
        descriptor = os.open(self.database, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(descriptor)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS accounts "
                "(profile TEXT PRIMARY KEY, salt BLOB NOT NULL, digest BLOB NOT NULL)"
            )
            connection.execute("INSERT INTO accounts VALUES (?, ?, ?)", (profile_id(profile), salt, digest))

    def verify(self, profile, password):
        encoded = password_bytes(password)
        row = None
        if self.database.is_file():
            with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as connection:
                row = connection.execute(
                    "SELECT salt, digest FROM accounts WHERE profile = ?", (profile_id(profile),)
                ).fetchone()
        salt, stored = row if row else (self.dummy_salt, bytes(64))
        matches = hmac.compare_digest(password_hash(encoded, salt), stored)
        return row is not None and matches


class Sessions:
    def __init__(self):
        self.active = {}
        self.lock = Lock()

    def issue(self, profile, previous=""):
        token = secrets.token_urlsafe(32)
        now = monotonic()
        with self.lock:
            self.active = {key: value for key, value in self.active.items() if value[1] > now}
            self.active.pop(previous, None)
            self.active[token] = (profile, now + SESSION_TTL)
        return token

    def profile(self, token):
        with self.lock:
            profile, expires = self.active.get(token, (None, 0))
            if expires > monotonic():
                return profile
            self.active.pop(token, None)
        return None

    def revoke(self, token):
        with self.lock:
            self.active.pop(token, None)


class RateLimiter:
    """Bounded in-process sliding window. Saturation fails closed for new keys."""

    def __init__(self, capacity=4096):
        self.windows = OrderedDict()
        self.capacity = capacity
        self.lock = Lock()

    def allow(self, key, limit, period=60):
        now = monotonic()
        with self.lock:
            while self.windows and next(iter(self.windows.values()))[-1] + period <= now:
                self.windows.popitem(last=False)
            recent = [time for time in self.windows.get(key, ()) if time + period > now]
            if len(recent) >= limit or (key not in self.windows and len(self.windows) >= self.capacity):
                return False
            self.windows[key] = [*recent, now]
            self.windows.move_to_end(key)
            return True


@dataclass
class AccessControl:
    credentials: Credentials = field(default_factory=Credentials)
    sessions: Sessions = field(default_factory=Sessions)
    login_rate: RateLimiter = field(default_factory=RateLimiter)
    request_rate: RateLimiter = field(default_factory=RateLimiter)


def terminal_login(credentials, limiter):
    while True:
        try:
            profile = profile_id(input("\nProfile ID: "))
            password = getpass.getpass("Password: ")
            password_bytes(password)
        except (ValueError, UnicodeError):
            print("Invalid profile ID or password.")
            continue
        if not limiter.allow("terminal", 8):
            audit("rate_limited", "terminal")
            print("Too many sign-in attempts. Try again in a minute.")
            continue
        if credentials.verify(profile, password):
            audit("login_success", "terminal")
            return profile
        audit("login_failure", "terminal")
        print("Invalid profile ID or password.")
