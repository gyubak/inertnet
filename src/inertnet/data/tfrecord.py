"""Minimal TFRecord reader (no TensorFlow).

Record layout: uint64 length | uint32 masked_crc(length) | data | uint32 masked_crc(data).
CRCs are not verified (no crc32c dependency); truncated tails raise.
"""
from __future__ import annotations

import json
import os
import struct
from typing import Iterator


def scan_offsets(path: str) -> list[tuple[int, int]]:
    """Return [(data_offset, data_length)] for every complete record."""
    out = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        pos = 0
        while pos < size:
            head = f.read(12)
            if len(head) < 12:
                raise ValueError(f"{path}: truncated record header at byte {pos}")
            (length,) = struct.unpack("<Q", head[:8])
            end = pos + 12 + length + 4
            if end > size:
                raise ValueError(f"{path}: truncated record at byte {pos} (file still downloading?)")
            out.append((pos + 12, length))
            f.seek(length + 4, os.SEEK_CUR)
            pos = end
    return out


def load_offsets(path: str, cache_dir: str | None = None) -> list[tuple[int, int]]:
    """Offsets with a small JSON cache next to the shard (or in cache_dir)."""
    base = os.path.basename(path) + ".offidx.json"
    idx_path = os.path.join(cache_dir, base) if cache_dir else path + ".offidx.json"
    st = os.stat(path)
    try:
        with open(idx_path) as f:
            d = json.load(f)
        if d["size"] == st.st_size and d["mtime"] == int(st.st_mtime):
            return [tuple(x) for x in d["offsets"]]
    except (OSError, ValueError, KeyError):
        pass
    offs = scan_offsets(path)
    try:
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        with open(idx_path, "w") as f:
            json.dump({"size": st.st_size, "mtime": int(st.st_mtime), "offsets": offs}, f)
    except OSError:
        pass
    return offs


def read_record(path: str, offset: int, length: int, fh=None) -> bytes:
    if fh is None:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read(length)
    fh.seek(offset)
    return fh.read(length)


def iter_records(path: str) -> Iterator[bytes]:
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if not head:
                return
            if len(head) < 12:
                raise ValueError(f"{path}: truncated record header")
            (length,) = struct.unpack("<Q", head[:8])
            data = f.read(length)
            if len(data) < length or len(f.read(4)) < 4:
                raise ValueError(f"{path}: truncated record")
            yield data
