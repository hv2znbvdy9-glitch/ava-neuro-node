"""Canonical JSON SHA-256 hash chains for tamper detection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable

_GENESIS = "0" * 64


@dataclass(frozen=True)
class HashChainEntry:
    index: int
    payload: dict[str, Any]
    previous_hash: str
    digest: str


def _canonical_bytes(index: int, payload: dict[str, Any], previous_hash: str) -> bytes:
    try:
        encoded = json.dumps(
            {"index": index, "payload": payload, "previous_hash": previous_hash},
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("payload must contain only finite JSON-compatible values") from error
    return encoded.encode("utf-8")


def _entry_digest(index: int, payload: dict[str, Any], previous_hash: str) -> str:
    return hashlib.sha256(_canonical_bytes(index, payload, previous_hash)).hexdigest()


def verify_hash_chain(entries: Iterable[HashChainEntry]) -> bool:
    """Return false if entries are malformed, out of order, or have been changed."""
    previous_hash = _GENESIS
    try:
        for expected_index, entry in enumerate(entries):
            if (
                not isinstance(entry, HashChainEntry)
                or type(entry.index) is not int
                or entry.index != expected_index
            ):
                return False
            if (
                not isinstance(entry.payload, dict)
                or not isinstance(entry.previous_hash, str)
                or entry.previous_hash != previous_hash
            ):
                return False
            expected_digest = _entry_digest(entry.index, entry.payload, entry.previous_hash)
            if not isinstance(entry.digest, str) or entry.digest != expected_digest:
                return False
            previous_hash = entry.digest
    except (TypeError, ValueError):
        return False
    return True


class HashChain:
    """Append-only in-memory chain; the digest detects edits but is not a signature."""

    def __init__(self) -> None:
        self._entries: list[HashChainEntry] = []

    @property
    def entries(self) -> tuple[HashChainEntry, ...]:
        return tuple(self._entries)

    def append(self, payload: dict[str, Any]) -> HashChainEntry:
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dictionary")
        safe_payload = deepcopy(payload)
        index = len(self._entries)
        previous_hash = self._entries[-1].digest if self._entries else _GENESIS
        digest = _entry_digest(index, safe_payload, previous_hash)
        entry = HashChainEntry(index, safe_payload, previous_hash, digest)
        self._entries.append(entry)
        return entry

    def verify(self) -> bool:
        return verify_hash_chain(self._entries)
