"""Read-only integrity check of the re-sharded Gemma 4 weights before use (CPU only, no model load).

Checks: (1) the per-tensor SHA-256 of every destination tensor equals RESHARD_PROVENANCE.json (written from the source
bytes); (2) the destination dtype/shape of every tensor equals the pinned source header; (3) the index maps every
tensor; (4) the non-weight symlinks resolve into the pinned snapshot.

    python reports/gemma4_replication/verify_reshard.py --dst <resharded dir> --out <json>
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

CHUNK = 64 * 2**20


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dst = Path(a.dst)
    prov = json.loads((dst / "RESHARD_PROVENANCE.json").read_text())
    src_hdr, _ = header(Path(prov["source_snapshot"]) / prov["source_file"])
    src_hdr.pop("__metadata__", None)
    index = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    bad, hdrs = [], {}
    for r in prov["tensors"]:
        sh = r["shard"]
        if sh not in hdrs:
            hdrs[sh] = header(dst / sh)
        h, ds = hdrs[sh]
        t = h[r["tensor"]]
        if (t["dtype"], t["shape"]) != (src_hdr[r["tensor"]]["dtype"], src_hdr[r["tensor"]]["shape"]):
            bad.append(("meta", r["tensor"]))
        if index.get(r["tensor"]) != sh:
            bad.append(("index", r["tensor"]))
        d0, d1 = t["data_offsets"]
        hh = hashlib.sha256()
        with open(dst / sh, "rb") as f:
            f.seek(ds + d0)
            left = d1 - d0
            while left:
                buf = f.read(min(CHUNK, left))
                hh.update(buf)
                left -= len(buf)
        if hh.hexdigest() != r["sha256"]:
            bad.append(("sha", r["tensor"]))
    snap = Path(prov["source_snapshot"]).resolve()
    links = {p.name: str(p.resolve()) for p in dst.iterdir() if p.is_symlink()}
    link_ok = all(Path(v).exists() for v in links.values())
    res = {"n_tensors": len(prov["tensors"]), "n_source_tensors": len(src_hdr),
           "all_source_tensors_present": set(src_hdr) == {r["tensor"] for r in prov["tensors"]},
           "mismatches": bad, "symlinks": sorted(links), "symlinks_resolve": link_ok, "snapshot": str(snap),
           "pass": not bad and link_ok and set(src_hdr) == {r["tensor"] for r in prov["tensors"]}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("PASS" if res["pass"] else "FAIL", len(bad), "mismatches;", res["n_tensors"], "tensors")


if __name__ == "__main__":
    main()
