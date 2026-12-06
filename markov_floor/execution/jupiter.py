"""Jupiter Swap API v1: quote + unsigned swap-transaction builder, and (live only) sign + send via RPC."""
from __future__ import annotations

import base64
import os
import time

import requests


class JupiterClient:
    def __init__(self, base_url: str = "https://lite-api.jup.ag/swap/v1", timeout: float = 20):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Accept": "application/json"}
        key = os.environ.get("JUPITER_API_KEY")   # optional, for api.jup.ag paid tiers
        if key:
            self.headers["x-api-key"] = key

    def quote(self, input_mint: str, output_mint: str, amount_atomic: int, slippage_bps: int = 50) -> dict:
        r = requests.get(f"{self.base_url}/quote", headers=self.headers, timeout=self.timeout, params={
            "inputMint": input_mint, "outputMint": output_mint, "amount": int(amount_atomic),
            "slippageBps": int(slippage_bps), "restrictIntermediateTokens": "true"})
        r.raise_for_status()
        return r.json()

    def build_swap_tx(self, quote: dict, user_pubkey: str) -> bytes:
        """Return the UNSIGNED versioned transaction bytes for this quote. Building is harmless; nothing is sent."""
        r = requests.post(f"{self.base_url}/swap", headers=self.headers, timeout=self.timeout, json={
            "quoteResponse": quote, "userPublicKey": user_pubkey, "wrapAndUnwrapSol": True,
            "dynamicComputeUnitLimit": True,
            "prioritizationFeeLamports": {"priorityLevelWithMaxLamports": {"maxLamports": 200_000, "priorityLevel": "high"}}})
        r.raise_for_status()
        return base64.b64decode(r.json()["swapTransaction"])


class SolanaRPC:
    def __init__(self, url: str, timeout: float = 30):
        if not url:
            raise RuntimeError("Solana RPC url not set (env var named in execution.rpc_url_env)")
        self.url, self.timeout = url, timeout

    def _call(self, method: str, params: list) -> dict:
        r = requests.post(self.url, timeout=self.timeout, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        r.raise_for_status()
        js = r.json()
        if "error" in js:
            raise RuntimeError(f"RPC {method} error: {js['error']}")
        return js["result"]

    def sol_balance(self, pubkey: str) -> int:
        return int(self._call("getBalance", [pubkey, {"commitment": "confirmed"}])["value"])

    def token_balance(self, owner: str, mint: str) -> int:
        res = self._call("getTokenAccountsByOwner", [owner, {"mint": mint}, {"encoding": "jsonParsed"}])
        return sum(int(a["account"]["data"]["parsed"]["info"]["tokenAmount"]["amount"]) for a in res["value"])

    def send(self, signed_tx: bytes) -> str:
        b64 = base64.b64encode(signed_tx).decode()
        return self._call("sendTransaction", [b64, {"encoding": "base64", "skipPreflight": False, "maxRetries": 3}])

    def confirm(self, sig: str, timeout_s: float = 60) -> bool:
        end = time.time() + timeout_s
        while time.time() < end:
            st = self._call("getSignatureStatuses", [[sig]])["value"][0]
            if st and st.get("confirmationStatus") in ("confirmed", "finalized"):
                if st.get("err"):
                    raise RuntimeError(f"tx {sig} failed: {st['err']}")
                return True
            time.sleep(2)
        return False
