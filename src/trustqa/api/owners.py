"""Private uploads for a shared, public deployment (``api.private_uploads``).

A document with no owner is public: every visitor sees and searches it (the hosted demo's papers are uploaded
without one). A document uploaded with the ``X-TrustQA-Owner`` header belongs to that visitor: only they see it in
the library, open its pages or get it as evidence. Owners are stored as hashes of the visitor's token, never the
token itself. Re-uploading a public document never makes it private. A private document is removed once no owner
has touched it for ``api.private_upload_ttl_hours``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

OWNER_HEADER = "X-TrustQA-Owner"


def owner_key(token: Optional[str]) -> Optional[str]:
    """Stable, non-reversible key for a visitor token (None for a missing or blank token)."""
    token = (token or "").strip()
    if not token:
        return None
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]


class OwnerStore:
    """``{doc_id: {owner_key: last_seen_epoch_s}}`` in one small JSON file (atomic writes)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._docs: dict[str, dict[str, float]] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._docs = {d: {o: float(t) for o, t in owners.items()} for d, owners in raw.items() if owners}
            except (ValueError, AttributeError):
                self._docs = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._docs, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def is_private(self, doc_id: str) -> bool:
        with self._lock:
            return doc_id in self._docs

    def visible(self, doc_id: str, owner: Optional[str]) -> bool:
        with self._lock:
            owners = self._docs.get(doc_id)
            return owners is None or (owner is not None and owner in owners)

    def hidden_for(self, owner: Optional[str]) -> frozenset[str]:
        """Private documents this visitor may not see."""
        with self._lock:
            return frozenset(d for d, owners in self._docs.items() if owner is None or owner not in owners)

    def claim(self, doc_ids: Iterable[str], owner: str, was_public: Iterable[str] = ()) -> None:
        """Give ``owner`` access to ``doc_ids``; documents that were already public stay public."""
        public = set(was_public)
        now = time.time()
        with self._lock:
            for d in doc_ids:
                if d in public:
                    continue
                self._docs.setdefault(d, {})[owner] = now
            self._save()

    def touch(self, owner: Optional[str]) -> None:
        """Keep a visitor's documents alive while they use the app."""
        if owner is None:
            return
        now = time.time()
        with self._lock:
            hit = False
            for owners in self._docs.values():
                if owner in owners and now - owners[owner] > 60:
                    owners[owner] = now
                    hit = True
            if hit:
                self._save()

    def expired(self, max_age_s: float) -> list[str]:
        now = time.time()
        with self._lock:
            return sorted(d for d, owners in self._docs.items() if all(now - t > max_age_s for t in owners.values()))

    def is_owner(self, doc_id: str, owner: Optional[str]) -> bool:
        with self._lock:
            return owner is not None and owner in self._docs.get(doc_id, {})

    def release(self, doc_id: str, owner: str) -> bool:
        """Remove ``owner``'s access to ``doc_id``. True when nobody else has it (the document can be removed)."""
        with self._lock:
            owners = self._docs.get(doc_id)
            if not owners or owner not in owners:
                return False
            del owners[owner]
            if owners:
                self._save()
                return False
            return True

    def drop(self, doc_ids: Iterable[str]) -> None:
        with self._lock:
            for d in doc_ids:
                self._docs.pop(d, None)
            self._save()
