"""HTTP client for the TrustQA API, used by the Streamlit UI.

The UI talks to the backend only through this class (httpx); it never imports pipeline or model
code. Every call is short: long work is submitted as a job and polled with ``job()``.
Tests inject an ``httpx.Client`` with a mock transport.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import httpx


class APIError(Exception):
    def __init__(self, status: Optional[int], code: str, message: str, details: Optional[dict] = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}


class TrustQAClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", *, http: Optional[httpx.Client] = None,
                 timeout_s: float = 30.0, owner: Optional[str] = None) -> None:
        """``owner``: this visitor's token on a shared deployment (api.private_uploads); sent with every request."""
        self.base_url = base_url
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout_s)
        self._headers = {"X-TrustQA-Owner": owner} if owner else {}

    # ------------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            if self._headers:
                kw["headers"] = {**self._headers, **kw.get("headers", {})}
            r = self._http.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise APIError(None, "API_UNREACHABLE", f"cannot reach the TrustQA API at {self.base_url}: "
                                                    f"{type(e).__name__}") from e
        if r.status_code >= 400:
            code, message, details = f"HTTP_{r.status_code}", r.text[:500], {}
            try:
                body = r.json()
                d = body.get("detail", body) if isinstance(body, dict) else body
                if isinstance(d, dict):
                    code = d.get("code", code)
                    message = d.get("message", message)
                    details = d.get("details", {}) if isinstance(d.get("details"), dict) else {}
                elif isinstance(d, list):                          # FastAPI validation errors
                    message = "; ".join(str(x.get("msg", x)) for x in d)
                    code = "VALIDATION_ERROR"
            except ValueError:
                pass
            raise APIError(r.status_code, code, message, details)
        return r

    def _json(self, method: str, path: str, **kw) -> Any:
        return self._request(method, path, **kw).json()

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict:
        return self._json("GET", "/health")

    def documents(self) -> dict:
        return self._json("GET", "/documents")

    def document(self, doc_id: str) -> dict:
        return self._json("GET", f"/documents/{doc_id}")

    def upload(self, files: Sequence[tuple[str, bytes]]) -> dict:
        parts = [("files", (name, data, "application/pdf")) for name, data in files]
        return self._json("POST", "/documents/upload", files=parts)

    def delete_document(self, doc_id: str) -> dict:
        return self._json("DELETE", f"/documents/{doc_id}")

    def process(self, upload_ids: Sequence[str], force: bool = False, parser: Optional[str] = None) -> dict:
        return self._json("POST", "/documents/process",
                          json={"upload_ids": list(upload_ids), "force": force, "parser": parser})

    def refresh_index(self) -> dict:
        return self._json("POST", "/index/refresh")

    def retrieve(self, query: str) -> dict:
        return self._json("POST", "/retrieve", json={"query": query})

    def ask(self, question: str) -> dict:
        return self._json("POST", "/ask_trustqa", json={"question": question})

    def job(self, job_id: str) -> dict:
        return self._json("GET", f"/jobs/{job_id}")

    def jobs(self) -> list:
        return self._json("GET", "/jobs")

    def page_image(self, doc_id: str, page_num: int, bboxes: Sequence[Sequence[float]] = (),
                   dpi: Optional[int] = None, quote: Optional[str] = None) -> bytes:
        params: list[tuple[str, str]] = [("bbox", ",".join(f"{v:.2f}" for v in b)) for b in bboxes]
        if dpi:
            params.append(("dpi", str(dpi)))
        if quote:
            params.append(("quote", quote[:2000]))
        return self._request("GET", f"/documents/{doc_id}/pages/{page_num}/image", params=params).content
