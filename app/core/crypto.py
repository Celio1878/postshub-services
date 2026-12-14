"""Local Fernet credential encryption backed by OS Keyring with `0600` file fallback, plus PBKDF2 backup crypto."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

KEYRING_SERVICE = "posthub-local-vault"
KEYRING_USERNAME = "master-key"
PBKDF2_ITERATIONS = 600_000


class LocalSecretVault:
    """Encrypts and decrypts social credentials at rest using Fernet (AES-128-CBC + HMAC-SHA256)."""

    def __init__(self, data_dir: Path, explicit_key: str = "", *, use_keyring: bool = True) -> None:
        self._data_dir = data_dir
        self._key_path = data_dir / ".master.key"
        self._use_keyring = use_keyring
        self.vault_backend = "file_0600"
        raw_key = self._resolve_key(explicit_key)
        self._fernet = Fernet(raw_key.encode("utf-8"))

    def _try_keyring_get(self) -> str | None:
        if not self._use_keyring:
            return None
        try:
            import keyring

            val = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
            if isinstance(val, str) and val.strip():
                Fernet(val.strip().encode("utf-8"))
                return val.strip()
        except Exception:  # noqa: BLE001
            return None
        return None

    def _try_keyring_set(self, key: str) -> bool:
        if not self._use_keyring:
            return False
        try:
            import keyring

            keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, key)
            read_back = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
            return read_back == key
        except Exception:  # noqa: BLE001
            return False

    def _resolve_key(self, explicit_key: str) -> str:
        clean_explicit = explicit_key.strip()
        if clean_explicit:
            self.vault_backend = "env"
            return clean_explicit

        self._data_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            try:
                self._data_dir.chmod(0o700)
            except OSError:
                pass

        kr_key = self._try_keyring_get()
        if kr_key:
            self.vault_backend = "os_keyring"
            return kr_key

        if self._key_path.is_file():
            disk_key = self._key_path.read_text(encoding="utf-8").strip()
            if disk_key and self._try_keyring_set(disk_key):
                self.vault_backend = "os_keyring"
                try:
                    self._key_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return disk_key
            self.vault_backend = "file_0600"
            return disk_key

        generated = Fernet.generate_key().decode("utf-8")
        if self._try_keyring_set(generated):
            self.vault_backend = "os_keyring"
            return generated

        self._key_path.write_text(generated, encoding="utf-8")
        if os.name == "posix":
            try:
                os.chmod(self._key_path, 0o600)
            except OSError:
                pass
        self.vault_backend = "file_0600"
        return generated

    def encrypt_dict(self, payload: dict[str, Any]) -> str:
        """Serialize and encrypt a dictionary into a URL-safe Fernet token string."""
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return self._fernet.encrypt(raw).decode("utf-8")

    def decrypt_dict(self, token: str) -> dict[str, Any]:
        """Decrypt a Fernet token back into a dictionary; returns empty dict if invalid."""
        if not token:
            return {}
        try:
            raw = self._fernet.decrypt(token.encode("utf-8"))
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except (InvalidToken, ValueError, TypeError):
            return {}


def _derive_fernet_from_passphrase(passphrase: str, salt: bytes, iterations: int = PBKDF2_ITERATIONS) -> Fernet:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    key = base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))
    return Fernet(key)


def encrypt_backup_credentials(creds: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Encrypt credentials for portable backup using PBKDF2-HMAC-SHA256 + Fernet."""
    clean = passphrase.strip()
    if len(clean) < 8:
        raise ValueError("Backup passphrase must be at least 8 characters.")
    salt = os.urandom(16)
    fernet = _derive_fernet_from_passphrase(clean, salt, PBKDF2_ITERATIONS)
    raw = json.dumps(creds, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ciphertext = fernet.encrypt(raw).decode("utf-8")
    return {
        "kdf": "pbkdf2-sha256",
        "iterations": PBKDF2_ITERATIONS,
        "salt_b64": base64.b64encode(salt).decode("ascii"),
        "ciphertext": ciphertext,
    }


def decrypt_backup_credentials(envelope: dict[str, Any], passphrase: str) -> dict[str, Any]:
    """Decrypt a passphrase-protected backup credentials envelope."""
    clean = passphrase.strip()
    if not clean:
        raise ValueError("Passphrase is required to decrypt credentials in this backup.")
    if envelope.get("kdf") != "pbkdf2-sha256":
        raise ValueError("Unsupported credential backup encryption format.")
    try:
        salt = base64.b64decode(str(envelope["salt_b64"]))
        iterations = int(envelope.get("iterations") or PBKDF2_ITERATIONS)
        fernet = _derive_fernet_from_passphrase(clean, salt, iterations)
        raw = fernet.decrypt(str(envelope["ciphertext"]).encode("utf-8"))
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Decrypted backup credentials payload is invalid.")
        return parsed
    except (InvalidToken, KeyError, ValueError, TypeError) as exc:
        raise ValueError("Invalid backup passphrase or corrupted encrypted credentials.") from exc
