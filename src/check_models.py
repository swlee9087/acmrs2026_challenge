#!/usr/bin/env python
"""
Check which v6 models under /data/siwon/models/ are fully downloaded vs partial/missing.

Run on the server:
    python3 check_models.py

Status meanings:
    OK                         -> complete (config + all safetensors shards present, non-zero)
    PARTIAL (.incomplete)      -> a download is mid-flight / was interrupted
    INCOMPLETE (shards missing)-> index references shards that are absent or zero-byte
    MISSING                    -> directory does not exist yet
    NO WEIGHTS/CONFIG          -> dir exists but has no weights or config.json
The three models NB03 needs are flagged explicitly.
"""
import json, glob
from pathlib import Path

ROOT = Path("/data/siwon/models")
NEEDED_FOR_NB03 = {"Qwen3-Embedding-0.6B", "clap-htsat-fused", "siglip2-so400m-patch14-384"}

expected = [
    "Qwen3-32B", "gemma-4-12B-it", "gemma-4-31B-it", "Mistral-Small-3.2-24B-Instruct",
    "phi-4", "Ministral-8B-Instruct-2410", "Ministral-3-3B-Instruct-2512",
    "Ministral-3-8B-Instruct-2512", "Ministral-3-14B-Instruct-2512",
    "Qwen3-Embedding-0.6B", "Qwen3-Embedding-8B", "embeddinggemma-300m",
    "Qwen3-Reranker-4B", "clap-htsat-fused", "siglip2-so400m-patch14-384",
]

def dir_size_gb(d):
    total = 0
    for p in d.rglob("*"):
        if p.is_file():
            try: total += p.stat().st_size
            except OSError: pass
    return total / 1e9

def status(d):
    if not d.exists():
        return "MISSING"
    inc = glob.glob(str(d / "**/*.incomplete"), recursive=True)
    if inc:
        return f"PARTIAL ({len(inc)} .incomplete)"
    idx = list(d.glob("*.safetensors.index.json"))
    if idx:
        wm = json.load(open(idx[0])).get("weight_map", {})
        miss = [s for s in set(wm.values())
                if not (d / s).exists() or (d / s).stat().st_size == 0]
        return f"INCOMPLETE ({len(miss)} shards missing)" if miss else "OK"
    has_w = list(d.glob("*.safetensors")) or list(d.glob("*.bin"))
    has_cfg = (d / "config.json").exists()
    return "OK" if (has_w and has_cfg) else "NO WEIGHTS/CONFIG"

print(f"{'STATUS':30s} {'SIZE':>8s}  MODEL")
print("-" * 70)
for n in expected:
    d = ROOT / n
    s = status(d)
    sz = f"{dir_size_gb(d):.1f}G" if d.exists() else "-"
    flag = "  <-- NB03 NEEDS" if (n in NEEDED_FOR_NB03 and s != "OK") else ""
    print(f"{s:30s} {sz:>8s}  {n}{flag}")
