#!/usr/bin/env python
"""
check_turn_artifact.py - is v7's 0.1035 dev nDCG the all-turns artifact?

Recomputes v7 dev nDCG@20 from recs_dev_v7.json TWO ways:
  (A) ALL 8000 turns, macro over turn-depth then mean   (what NB03b reported = 0.1035)
  (B) DEEPEST turn per session only (~1000)              (how blind A/B actually score)

If (B) >> (A), then 0.1035 was deflated by shallow turns and v7 retrieval is better than it looked.
No GPU. ~seconds.
"""
import json, math
from pathlib import Path
import pandas as pd

PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
VER = "v7"

recs = json.load(open(PROCESSED_DIR / f"recs_dev_{VER}.json"))
gt = json.load(open(PROCESSED_DIR / f"ground_truth_dev_{VER}.json"))
gt_key = {(g["session_id"], int(g["turn_number"])): g["ground_truth_track_id"] for g in gt}

def ndcg20(rec):
    key = (rec["session_id"], int(rec["turn_number"]))
    if key not in gt_key: return None
    gold = gt_key[key]
    return sum((1 if t==gold else 0)/math.log2(i+2) for i,t in enumerate(rec["predicted_track_ids"][:20]))

# (A) all turns, macro over turn_number then mean
perA = [(int(r["turn_number"]), ndcg20(r)) for r in recs if ndcg20(r) is not None]
dA = pd.DataFrame(perA, columns=["t","n"])
ndcg_all = dA.groupby("t")["n"].mean().mean()

# (B) deepest turn per session only
deepest = {}
for r in recs:
    sid = r["session_id"]; tn = int(r["turn_number"])
    if sid not in deepest or tn > deepest[sid]["turn_number"]:
        deepest[sid] = {"turn_number": tn, "rec": r}
perB = [ndcg20(d["rec"]) for d in deepest.values() if ndcg20(d["rec"]) is not None]
ndcg_deep = sum(perB)/len(perB) if perB else 0.0

# also: per-turn-depth breakdown
print("=== v7 dev nDCG@20 ===")
print(f"(A) ALL turns (NB03b method)        = {ndcg_all:.4f}   [n={len(perA)}]")
print(f"(B) DEEPEST turn/session (blind-like) = {ndcg_deep:.4f}   [n={len(perB)}]")
print(f"\nv4 live baseline = 0.2128")
print("\nper-turn-depth nDCG@20:")
print(dA.groupby("t")["n"].agg(["mean","count"]).round(4).to_string())
