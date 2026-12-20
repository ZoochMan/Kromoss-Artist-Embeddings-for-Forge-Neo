"""Standalone loader and prefix-vector utilities for Kromoss artist embeddings.

The table format follows lodestones/kromoss-artist-embeddings: a ``weight``
tensor and a JSON vocabulary stored in the safetensors metadata. This module
does not import ComfyUI runtime code.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

log = logging.getLogger("kromoss_artist_embeddings")
HIDDEN_SIZE = 4096
_WEIGHT_RE = re.compile(r"^\s*(.*?)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*$")
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, int, int], tuple[torch.Tensor, "ArtistVocab"]] = {}


@dataclass(frozen=True)
class ArtistVocab:
    artists: tuple[str, ...]
    counts: dict[str, int]
    token_counts: tuple[int, ...]
    offsets: tuple[int, ...]
    sha256: str

    @property
    def by_name(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for index, name in enumerate(self.artists):
            lowered = name.strip().lower()
            result.setdefault(lowered, index)
            result.setdefault(lowered.replace("_", " "), index)
            result.setdefault(lowered.replace(" ", "_"), index)
        return result


@dataclass(frozen=True)
class ParsedArtist:
    name: str
    index: int
    weight: float


def _vocab_sha256(artists: list[str], version: int) -> str:
    payload = json.dumps(
        {"version": int(version), "artists": artists},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _make_vocab(raw: object, source: str) -> ArtistVocab:
    if isinstance(raw, list):
        artists = [str(name) for name in raw]
        counts: dict[str, int] = {}
        raw_token_counts = None
        expected_sha = ""
        version = 1
    elif isinstance(raw, dict) and isinstance(raw.get("artists"), list):
        artists = [str(name) for name in raw["artists"]]
        raw_counts = raw.get("counts") or {}
        if isinstance(raw_counts, dict):
            counts = {str(name): int(count) for name, count in raw_counts.items()}
        elif isinstance(raw_counts, list) and len(raw_counts) == len(artists):
            counts = {name: int(count) for name, count in zip(artists, raw_counts)}
        else:
            counts = {}
        raw_token_counts = raw.get("token_counts")
        expected_sha = str(raw.get("sha256") or "")
        version = int(raw.get("version", 1))
    else:
        raise ValueError(f"Unsupported artist vocabulary format in {source}")

    if not artists or len(set(artists)) != len(artists):
        raise ValueError(f"Artist vocabulary in {source} is empty or contains duplicate names")
    actual_sha = _vocab_sha256(artists, version)
    if expected_sha and expected_sha != actual_sha:
        raise ValueError(f"Artist vocabulary SHA-256 mismatch in {source}")

    if raw_token_counts is None:
        token_counts = [1] * len(artists)
    elif isinstance(raw_token_counts, list) and len(raw_token_counts) == len(artists):
        token_counts = [int(count) for count in raw_token_counts]
    elif isinstance(raw_token_counts, dict):
        token_counts = [int(raw_token_counts.get(name, 1)) for name in artists]
    else:
        raise ValueError(f"Invalid token_counts in {source}")
    if any(count < 1 for count in token_counts):
        raise ValueError(f"All artist token counts must be positive in {source}")

    offsets: list[int] = []
    offset = 0
    for count in token_counts:
        offsets.append(offset)
        offset += count
    return ArtistVocab(tuple(artists), counts, tuple(token_counts), tuple(offsets), actual_sha)


def load_table_and_vocab(path: str | os.PathLike[str]) -> tuple[torch.Tensor, ArtistVocab]:
    """Load a CPU ``[N, 4096]`` tensor and validate its embedded/sidecar vocab."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Artist embedding file not found: {file_path}")
    stat = file_path.stat()
    key = (str(file_path), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

    with safe_open(str(file_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        if "weight" not in handle.keys():
            raise ValueError(f"Expected a 'weight' tensor in {file_path.name}")
        table = handle.get_tensor("weight")

    vocab_raw = metadata.get("vocab_json")
    sidecar = file_path.with_suffix(".json")
    if vocab_raw:
        vocab = _make_vocab(json.loads(vocab_raw), f"{file_path.name} metadata")
        if sidecar.is_file():
            sidecar_vocab = _make_vocab(json.loads(sidecar.read_text(encoding="utf-8")), str(sidecar))
            if sidecar_vocab.sha256 != vocab.sha256:
                raise ValueError(f"Artist vocabulary sidecar does not match {file_path.name}")
    else:
        if not sidecar.is_file():
            raise ValueError(f"No embedded vocab_json or matching sidecar JSON found for {file_path.name}")
        vocab = _make_vocab(json.loads(sidecar.read_text(encoding="utf-8")), str(sidecar))

    metadata_sha = metadata.get("vocab_sha256", "")
    if metadata_sha and metadata_sha != vocab.sha256:
        raise ValueError(f"vocab_sha256 metadata mismatch in {file_path.name}")
    if table.ndim != 2 or table.shape[1] != HIDDEN_SIZE:
        raise ValueError(f"Expected [N, {HIDDEN_SIZE}] weight tensor, got {tuple(table.shape)}")
    expected_rows = sum(vocab.token_counts)
    if table.shape[0] != expected_rows:
        if len(vocab.artists) == 1 and vocab.token_counts == (1,):
            vocab = ArtistVocab(vocab.artists, vocab.counts, (int(table.shape[0]),), (0,), vocab.sha256)
        else:
            raise ValueError(f"Embedding table has {table.shape[0]} rows, vocabulary expects {expected_rows}")

    loaded = (table.float().contiguous(), vocab)
    with _CACHE_LOCK:
        for stale_key in [item for item in _CACHE if item[0] == str(file_path) and item != key]:
            del _CACHE[stale_key]
        _CACHE[key] = loaded
    return loaded


def _lookup(vocab: ArtistVocab, name: str) -> int | None:
    candidate = " ".join(name.strip().split()).lstrip("@").lower()
    return vocab.by_name.get(candidate)


def parse_artists(text: str, vocab: ArtistVocab) -> tuple[list[ParsedArtist], list[str]]:
    """Parse comma/newline-separated ``@artist`` entries with optional ``:weight``."""
    parsed: list[ParsedArtist] = []
    unknown: list[str] = []
    for raw in re.split(r"[,\n]+", text or ""):
        token = raw.strip()
        if not token:
            continue
        if token.startswith("(") and token.endswith(")"):
            token = token[1:-1].strip()
        weight = 1.0
        direct_index = _lookup(vocab, token)
        if direct_index is not None:
            index = direct_index
        else:
            match = _WEIGHT_RE.match(token)
            if match:
                token, weight_text = match.groups()
                token = token.strip()
                weight = float(weight_text)
            index = _lookup(vocab, token)
        if index is None:
            unknown.append(token.lstrip("@"))
            continue
        if weight > 0:
            parsed.append(ParsedArtist(vocab.artists[index], index, weight))
    return parsed, unknown


@lru_cache(maxsize=8)
def _artist_prompt_pattern(artists: tuple[str, ...]) -> re.Pattern[str] | None:
    """Build a case-insensitive @artist matcher, preferring longer artist names."""
    alternatives = []
    for name in sorted(artists, key=len, reverse=True):
        pieces = []
        for character in name.strip():
            if character in " _":
                pieces.append(r"[\s_]+")
            else:
                pieces.append(re.escape(character))
        alternatives.append("".join(pieces))
    if not alternatives:
        return None
    return re.compile(
        r"(?<![\w])@(?P<artist>" + "|".join(alternatives) + r")(?::(?P<weight>[-+]?(?:\d+(?:\.\d*)?|\.\d+)))?(?![\w])",
        flags=re.IGNORECASE,
    )


def extract_artists_from_prompt(text: str, vocab: ArtistVocab) -> tuple[str, list[ParsedArtist]]:
    """Remove known ``@artist[:weight]`` tags and return their table entries.

    Unknown @-mentions remain in the prompt untouched. Artist names can contain
    spaces or underscores; the prompt form treats those as interchangeable.
    """
    pattern = _artist_prompt_pattern(vocab.artists)
    if pattern is None:
        return text, []

    parsed: list[ParsedArtist] = []

    def replace(match: re.Match[str]) -> str:
        index = _lookup(vocab, match.group("artist"))
        if index is None:
            return match.group(0)
        weight = float(match.group("weight") or 1.0)
        if weight > 0:
            parsed.append(ParsedArtist(vocab.artists[index], index, weight))
        return " "

    clean = pattern.sub(replace, text)
    # Remove list separators left behind by tags while keeping prompt punctuation.
    clean = re.sub(r"(?:\s*,\s*){2,}", ", ", clean)
    clean = re.sub(r"[ \t]+,", ",", clean)
    clean = re.sub(r"^\s*,\s*|\s*,\s*$", "", clean)
    clean = re.sub(r"\(\s*\)", " ", clean)
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    return clean.strip(), parsed


def build_artist_prefix(
    table: torch.Tensor,
    vocab: ArtistVocab,
    artists: list[ParsedArtist],
    *,
    mode: str = "concat",
    strength: float = 1.0,
) -> torch.Tensor | None:
    """Build a CPU fp32 prefix; strength/weights scale vector magnitudes in Forge Neo."""
    if not artists or strength == 0.0:
        return None
    if mode not in {"concat", "blend"}:
        raise ValueError("mode must be 'concat' or 'blend'")

    slices = [
        table[vocab.offsets[item.index] : vocab.offsets[item.index] + vocab.token_counts[item.index]].float()
        for item in artists
    ]
    weights = torch.tensor([item.weight for item in artists], dtype=torch.float32)
    if mode == "concat":
        return torch.cat([part * (item.weight * strength) for part, item in zip(slices, artists)], dim=0)

    if len(slices) == 1:
        return slices[0] * (artists[0].weight * strength)
    if len({int(part.shape[0]) for part in slices}) == 1:
        stacked = torch.stack(slices, dim=0)
        weighted = weights.view(-1, 1, 1)
        mixed = (stacked * weighted).sum(dim=0) / weighted.sum().clamp_min(1e-8)
        target_norm = (stacked.norm(dim=-1, keepdim=True) * weighted).sum(dim=0) / weighted.sum().clamp_min(1e-8)
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    else:
        pooled = []
        for part in slices:
            mean = part.mean(dim=0, keepdim=True)
            target_norm = part.norm(dim=-1).mean()
            pooled.append(mean * (target_norm / mean.norm(dim=-1, keepdim=True).clamp_min(1e-6)))
        stacked = torch.cat(pooled, dim=0)
        weighted = weights.unsqueeze(-1)
        mixed = (stacked * weighted).sum(dim=0, keepdim=True) / weighted.sum().clamp_min(1e-8)
        target_norm = (stacked.norm(dim=-1, keepdim=True) * weighted).sum(dim=0, keepdim=True) / weighted.sum().clamp_min(1e-8)
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return mixed * strength


def inject_artist_prefix(
    conditioning: torch.Tensor,
    table: torch.Tensor,
    vocab: ArtistVocab,
    artists: list[ParsedArtist],
    *,
    mode: str = "concat",
    strength: float = 1.0,
) -> torch.Tensor:
    """Prepend artist vectors to a ``[B, L, 4096]`` Qwen conditioning tensor."""
    if not artists or strength == 0.0:
        return conditioning
    if conditioning.ndim != 3:
        raise ValueError(f"Expected [B, L, D] conditioning, got {tuple(conditioning.shape)}")
    prefix = build_artist_prefix(table, vocab, artists, mode=mode, strength=strength)
    if prefix is None:
        return conditioning
    if conditioning.shape[-1] != prefix.shape[-1]:
        raise ValueError(f"Conditioning width {conditioning.shape[-1]} != artist vector width {prefix.shape[-1]}")
    prefix = prefix.to(device=conditioning.device, dtype=conditioning.dtype)
    return torch.cat((prefix.unsqueeze(0).expand(conditioning.shape[0], -1, -1), conditioning), dim=1)


def artists_summary(artists: list[ParsedArtist]) -> str:
    return ", ".join(f"@{item.name}:{item.weight:g}" if item.weight != 1.0 else f"@{item.name}" for item in artists)
