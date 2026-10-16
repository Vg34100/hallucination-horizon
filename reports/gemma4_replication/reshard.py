"""Bit-exact re-sharding of a single-file safetensors checkpoint WITHOUT mmap (storage-format change only).

Why: google/gemma-4-12B-it @ 707f0a3b ships one 23.9 GB model.safetensors. Under WSL (15 GB RAM + 4 GB swap,
vm.overcommit_memory = 0) torch cannot mmap it ("Cannot allocate memory"). Phi-4's ~5 GB shards loaded fine.

What: reads the safetensors header and copies each tensor's raw bytes (plain file reads, streamed) into shards
of at most --max-gb, written with standard safetensors headers, plus model.safetensors.index.json. The
non-weight files are symlinked from the pinned snapshot. Tensor names, dtypes, shapes and bytes are unchanged.
The per-tensor SHA-256 of the source and destination bytes is compared for every tensor (a mismatch aborts).

    python reports/gemma4_replication/reshard.py --src <snapshot dir> --dst <local dir> [--max-gb 4.5]
"""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

CHUNK = 64 * 2**20


def read_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def copy_range(src, start, length, dst):
    h = hashlib.sha256()
    src.seek(start)
    left = length
    while left:
        buf = src.read(min(CHUNK, left))
        if not buf:
            raise IOError("unexpected EOF")
        h.update(buf)
        dst.write(buf)
        left -= len(buf)
    return h.hexdigest()


def sha_range(path, start, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while left:
            buf = f.read(min(CHUNK, left))
            h.update(buf)
            left -= len(buf)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--max-gb", type=float, default=4.5)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=False)
    sf = src / "model.safetensors"
    with open(sf, "rb") as f:
        header, data_start = read_header(f)
    meta = header.pop("__metadata__", None)
    names = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    limit = int(a.max_gb * 2**30)
    shards, cur, size = [], [], 0
    for n in names:
        b = header[n]["data_offsets"][1] - header[n]["data_offsets"][0]
        if cur and size + b > limit:
            shards.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += b
    shards.append(cur)
    weight_map, report = {}, []
    with open(sf, "rb") as f:
        for i, group in enumerate(shards, 1):
            fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            hdr, off = {}, 0
            for n in group:
                b = header[n]["data_offsets"][1] - header[n]["data_offsets"][0]
                hdr[n] = {"dtype": header[n]["dtype"], "shape": header[n]["shape"], "data_offsets": [off, off + b]}
                off += b
            if meta:
                hdr["__metadata__"] = meta
            hb = json.dumps(hdr, separators=(",", ":")).encode()
            hb += b" " * ((8 - len(hb) % 8) % 8)
            with open(dst / fname, "wb") as out:
                out.write(struct.pack("<Q", len(hb)))
                out.write(hb)
                for n in group:
                    s0, s1 = header[n]["data_offsets"]
                    src_sha = copy_range(f, data_start + s0, s1 - s0, out)
                    weight_map[n] = fname
                    report.append({"tensor": n, "shard": fname, "sha256": src_sha})
            # verify destination bytes tensor by tensor
            with open(dst / fname, "rb") as chk:
                h2, ds = read_header(chk)
            for r in report:
                if r["shard"] == fname:
                    d0, d1 = h2[r["tensor"]]["data_offsets"]
                    if sha_range(dst / fname, ds + d0, d1 - d0) != r["sha256"]:
                        raise SystemExit(f"MISMATCH {r['tensor']}")
            print(fname, len(group), "tensors verified", flush=True)
    total = sum(header[n]["data_offsets"][1] - header[n]["data_offsets"][0] for n in names)
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    for p in src.iterdir():
        if p.name != "model.safetensors" and not (dst / p.name).exists():
            os.symlink(p.resolve(), dst / p.name)
    (dst / "RESHARD_PROVENANCE.json").write_text(json.dumps({
        "source_snapshot": str(src.resolve()), "source_file": "model.safetensors",
        "source_file_sha256_note": "per-tensor SHA-256 below; tensors byte-identical",
        "n_tensors": len(names), "n_shards": len(shards), "total_bytes": total, "tensors": report}, indent=1))
    print("DONE", len(names), "tensors in", len(shards), "shards; all byte-identical")


if __name__ == "__main__":
    main()
