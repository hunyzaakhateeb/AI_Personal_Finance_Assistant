"""Optional authenticated encryption for runtime financial CSVs."""

import base64
from contextlib import contextmanager
import io
import os
from pathlib import Path
import secrets
import sys


def protected_path(path):
    directory = os.environ.get("FOLIO_ENCRYPTED_DATA_DIR")
    return Path(directory) / (path.name + ".aes") if directory else path


def cipher():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = base64.b64decode(os.environ["FOLIO_DATA_KEY"], altchars=b"-_", validate=True)
    if len(key) != 32:
        raise ValueError("FOLIO_DATA_KEY must contain 32 base64-encoded bytes.")
    return AESGCM(key)


@contextmanager
def open_financial_csv(path):
    encrypted = protected_path(path)
    if encrypted == path:
        with path.open(encoding="utf-8", newline="") as stream:
            yield stream
        return
    try:
        data = encrypted.read_bytes()
        clear = cipher().decrypt(data[:12], data[12:], path.name.encode("utf-8"))
        with io.StringIO(clear.decode("utf-8"), newline="") as stream:
            yield stream
    except FileNotFoundError:
        raise
    except Exception:
        raise ValueError("Unable to decrypt the configured financial file.") from None


def encrypt_csv(source, destination):
    nonce = secrets.token_bytes(12)
    encrypted = cipher().encrypt(nonce, source.read_bytes(), source.name.encode("utf-8"))
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = destination / (source.name + ".aes")
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(nonce + encrypted)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m src.storage SOURCE_CSV DESTINATION_DIRECTORY")
    encrypt_csv(Path(sys.argv[1]), Path(sys.argv[2]))
