"""Wallet abstraction. Secrets are loaded lazily from a file whose PATH comes from an env var.

Nothing here ever prints, logs or returns private key material. `repr()` of a wallet is safe.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class Signer(Protocol):
    def pubkey(self) -> str: ...
    def sign_transaction(self, tx_bytes: bytes) -> bytes: ...


class KeypairFileSigner:
    """Signs with a local keypair file: Solana CLI JSON array (64 ints) or a base58 secret string
    (what Phantom / Fomo 'export private key' gives you, saved into a file with chmod 600)."""

    def __init__(self, path: str):
        self._path = Path(path).expanduser()
        self._kp = None

    def _load(self):
        if self._kp is None:
            from solders.keypair import Keypair
            if not self._path.exists():
                raise FileNotFoundError("keypair file not found (path comes from env var; not shown)")
            if os.name == "posix" and (self._path.stat().st_mode & 0o077):
                raise PermissionError("keypair file must not be group/world readable: chmod 600 it")
            raw = self._path.read_text().strip()
            if raw.startswith("["):
                self._kp = Keypair.from_bytes(bytes(json.loads(raw)))
            else:
                self._kp = Keypair.from_base58_string(raw)
        return self._kp

    def pubkey(self) -> str:
        return str(self._load().pubkey())

    def sign_transaction(self, tx_bytes: bytes) -> bytes:
        from solders.transaction import VersionedTransaction
        kp = self._load()
        tx = VersionedTransaction.from_bytes(tx_bytes)
        signed = VersionedTransaction(tx.message, [kp])
        return bytes(signed)

    def __repr__(self) -> str:
        return "KeypairFileSigner(<redacted>)"


class ExternalSigner:
    """Placeholder for signing outside this process (hardware wallet, remote signer, wallet-adapter bridge).
    Implement `sign_transaction` to hand the unsigned tx to your signer and return signed bytes."""

    def __init__(self, pubkey: str):
        self._pub = pubkey

    def pubkey(self) -> str:
        return self._pub

    def sign_transaction(self, tx_bytes: bytes) -> bytes:
        raise NotImplementedError("ExternalSigner: wire this to your signer (e.g. Phantom deeplink / remote signer)")


@dataclass
class Wallet:
    name: str
    kind: str
    keypair_path_env: str = ""
    pubkey_hint: str = ""
    tokens: list[str] = field(default_factory=list)
    capital_fraction: float = 0.0

    def display_pubkey(self) -> str:
        return self.pubkey_hint or "(not set)"

    def has_secret_configured(self) -> bool:
        return self.kind == "keypair_file" and bool(os.environ.get(self.keypair_path_env))

    def signer(self) -> Signer:
        if self.kind == "keypair_file":
            path = os.environ.get(self.keypair_path_env)
            if not path:
                raise RuntimeError(f"wallet {self.name}: env var {self.keypair_path_env} is not set")
            return KeypairFileSigner(path)
        if self.kind == "external_signer":
            if not self.pubkey_hint:
                raise RuntimeError(f"wallet {self.name}: external_signer needs pubkey")
            return ExternalSigner(self.pubkey_hint)
        raise ValueError(f"unknown wallet kind {self.kind}")


def load_wallets(cfg: dict) -> list[Wallet]:
    ws = []
    for w in cfg.get("wallets", []):
        ws.append(Wallet(name=w["name"], kind=w.get("kind", "keypair_file"),
                         keypair_path_env=w.get("keypair_path_env", ""), pubkey_hint=w.get("pubkey", ""),
                         tokens=list(w.get("tokens", [])), capital_fraction=float(w.get("capital_fraction", 0))))
    total = sum(w.capital_fraction for w in ws)
    if total > 1.0 + 1e-9:
        raise ValueError(f"wallet capital_fraction sums to {total} > 1")
    return ws
