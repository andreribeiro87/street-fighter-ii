"""Persisting and reusing synthetic transitions.

The collector writes one ``.npz`` per match under ``data/<name>/shards``.  That
is good for incremental collection -- a crashed worker loses one match -- but
bad for reuse: every training run has to open hundreds of small archives and
concatenate them in RAM.

This module adds a single consolidated cache:

* ``build_cache`` writes one ``.npy`` per field, memory-mapped, plus a
  ``cache.json`` describing the shapes and the source shards.
* ``load_cache`` opens them with ``mmap_mode="r"``, so a 2.3 GB dataset costs
  address space, not resident memory, and several processes can share it.

The cache is content-addressed by the shard list, so adding a shard invalidates
it instead of silently mixing old and new data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Fields stored per transition.
FIELDS: tuple[str, ...] = ("frames", "actions", "next_frames")


@dataclass(slots=True)
class TransitionCache:
    """Memory-mapped view of a consolidated dataset."""

    root: Path
    arrays: dict[str, np.ndarray]
    metadata: dict

    def __len__(self) -> int:
        return int(self.arrays["actions"].shape[0])

    @property
    def size_bytes(self) -> int:
        return sum(array.nbytes for array in self.arrays.values())


def _shard_digest(shards: list[Path]) -> str:
    """Stable fingerprint of the shard set, so the cache cannot go stale."""
    digest = hashlib.sha256()
    for path in sorted(shards):
        digest.update(path.name.encode())
        digest.update(str(path.stat().st_size).encode())
    return digest.hexdigest()[:16]


def build_cache(root: Path, *, force: bool = False) -> Path:
    """Consolidate the shards under ``root`` into one memory-mapped cache.

    Returns the cache directory.  Existing valid caches are reused.
    """
    shard_dir = root / "shards"
    shards = sorted(shard_dir.glob("match-*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards under {shard_dir}")

    cache_dir = root / "cache"
    metadata_path = cache_dir / "cache.json"
    digest = _shard_digest(shards)

    if metadata_path.exists() and not force:
        existing = json.loads(metadata_path.read_text())
        if existing.get("digest") == digest:
            return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)

    # First pass: total size per field, so the output can be allocated once.
    totals = {field: 0 for field in FIELDS}
    sample: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    for path in shards:
        with np.load(path) as data:
            for field in FIELDS:
                array = data[field]
                totals[field] += array.shape[0]
                sample[field] = array.shape[1:]
                dtypes[field] = str(array.dtype)

    outputs = {
        field: np.lib.format.open_memmap(
            cache_dir / f"{field}.npy",
            mode="w+",
            dtype=np.dtype(dtypes[field]),
            shape=(totals[field], *sample[field]),
        )
        for field in FIELDS
    }
    offsets = {field: 0 for field in FIELDS}
    for path in shards:
        with np.load(path) as data:
            for field in FIELDS:
                array = data[field]
                count = array.shape[0]
                outputs[field][offsets[field] : offsets[field] + count] = array
                offsets[field] += count
    for field in FIELDS:
        outputs[field].flush()
    del outputs

    metadata = {
        "digest": digest,
        "shards": len(shards),
        "transitions": totals["actions"],
        "fields": {
            field: {"shape": [totals[field], *sample[field]], "dtype": dtypes[field]}
            for field in FIELDS
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return cache_dir


def load_cache(root: Path, *, build: bool = True) -> TransitionCache:
    """Open the cache for ``root``, building it first if needed."""
    cache_dir = root / "cache"
    if build and not (cache_dir / "cache.json").exists():
        build_cache(root)
    metadata_path = cache_dir / "cache.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"no cache at {cache_dir}; run build_cache first")
    metadata = json.loads(metadata_path.read_text())
    arrays = {
        field: np.load(cache_dir / f"{field}.npy", mmap_mode="r") for field in FIELDS
    }
    return TransitionCache(cache_dir, arrays, metadata)
