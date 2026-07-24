#!/usr/bin/env python
"""
probe_query_construction.py - isolate the query-construction effect on dense retrieval (metadata view).

Why: v6 fusion lost to single-view, and even solo:metadata (0.083) < BM25 baseline (0.118). Prime suspect
is dialogue_to_text concatenating the WHOLE history (incl. dumped track metadata), washing out the current
request. This probe re-scores the SAME metadata view with several query builders and prints nDCG@20, so we
fix query construction from evidence instead of guessing.

Reads (NB02 v6 artefacts):
    catalog_v6.parquet, turns_dev_v6.parquet, ground_truth_dev_v6.json,
    track_view_metadata_v6.npy (+ _ids), preprocess_meta_v6.json
Loads only Qwen3-Embedding-0.6B. No fusion, no other channels. ~2-3 min on one A6000.

Run:
    python probe_query_construction.py                 # 400 dev rows (fast)
    DEV_LIMIT=0 python probe_query_construction.py     # all dev turns
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,5")
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from tqdm.auto import tqdm
import torch, torch.nn.functional as F

PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
MODELS_DIR    = Path("/data/siwon/models")
EMB_DIR       = MODELS_DIR / "Qwen3-Embedding-0.6B"
DEVICE        = os.environ.get("RETRIEVAL_DEVICE", "cuda:0")
DEV_LIMIT     = int(os.environ.get("DEV_LIMIT", "400"))
ENC_BATCH     = int(os.environ.get("ENC_BATCH", "32"))
TOPK          = 20
SRC           = "v6"

catalog = pd.read_parquet(PROCESSED_DIR / f"catalog_{SRC}.parquet")
turns   = pd.read_parquet(PROCESSED_DIR / f"turns_dev_{SRC}.parquet").reset_index(drop=True)
gt      = json.load(open(PROCESSED_DIR / f"ground_truth_dev_{SRC}.json"))
track_ids = catalog["track_id"].astype(str).tolist()
gt_key = {(g["session_id"], int(g["turn_number"])): g["ground_truth_track_id"] for g in gt}

mat = np.load(PROCESSED_DIR / f"track_view_metadata_{SRC}.npy")
ids = json.load(open(PROCESSED_DIR / f"track_view_metadata_ids_{SRC}.json"))
assert ids == track_ids, "metadata view id order != catalog"
V = F.normalize(torch.tensor(mat, dtype=torch.float32), dim=1).to(DEVICE).contiguous()

dev = turns if DEV_LIMIT == 0 else turns.head(DEV_LIMIT)
print(f"probing {len(dev)} dev turns | catalog={len(catalog)}")

# ── query builders (the variable under test) ───────────────────────────────────
def hist(row):
    h = row["chat_history"]
    return json.loads(h) if isinstance(h, str) else (h or [])

def q_full_dialogue(row):                       # v6 current behaviour
    parts = [f"{m['role']}: {m['content']}" for m in hist(row)]
    parts.append(f"user: {row['user_query']}")
    return "\n".join(parts)

def q_current_only(row):                         # just the latest user request
    return str(row["user_query"])

def q_last2_user_only(row):                       # last 2 USER turns + current, drop assistant/track dumps
    users = [m["content"] for m in hist(row) if m.get("role") == "user"][-1:]
    return "\n".join(users + [str(row["user_query"])])

def q_current_x3(row):                            # emphasise current request (repeat), tiny user context
    users = [m["content"] for m in hist(row) if m.get("role") == "user"][-1:]
    q = str(row["user_query"])
    return "\n".join(users + [q, q, q])

BUILDERS = {
    "full_dialogue(v6)": q_full_dialogue,
    "current_only":      q_current_only,
    "last1user+current": q_last2_user_only,
    "current_x3+1ctx":   q_current_x3,
}

# ── encoder ────────────────────────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
print("loading Qwen3-Embedding-0.6B ...")
st = SentenceTransformer(str(EMB_DIR), device=DEVICE)
try: st.max_seq_length = 1024
except Exception: pass
INSTR = "Instruct: Given a multi-turn music conversation, retrieve tracks matching the user's stated and latent preferences\nQuery: "

def ndcg20(row_iter, queries):
    # encode, score vs metadata view, dedup top-20, nDCG@20 macro over turns
    arr = st.encode([INSTR + q for q in queries], batch_size=ENC_BATCH,
                    normalize_embeddings=True, convert_to_numpy=True)
    Q = torch.tensor(arr, device=DEVICE)
    per = []
    B = 256
    for s in range(0, len(Q), B):
        sims = (Q[s:s+B] @ V.T)
        idx = torch.topk(sims, k=min(TOPK*3, V.shape[0]), dim=1).indices.cpu().numpy()
        for j, rrow in enumerate(row_iter[s:s+B]):
            key = (rrow["session_id"], int(rrow["turn_number"]))
            if key not in gt_key:
                continue
            seen, top = set(), []
            for i in idx[j]:
                t = track_ids[i]
                if t not in seen:
                    seen.add(t); top.append(t)
                    if len(top) == TOPK: break
            gold = gt_key[key]
            dcg = sum((1 if t == gold else 0)/math.log2(r+2) for r, t in enumerate(top))
            per.append((int(rrow["turn_number"]), dcg))   # idcg=1 (one gold) -> ndcg=dcg
    df = pd.DataFrame(per, columns=["turn_number", "ndcg20"])
    return df.groupby("turn_number")["ndcg20"].mean().mean()

rows = dev.to_dict("records")
print(f"\n{'query builder':22s} {'nDCG@20':>9s}   vs BM25=0.1181")
print("-" * 48)
results = {}
for name, fn in BUILDERS.items():
    queries = [fn(r) for r in rows]
    score = ndcg20(rows, queries)
    results[name] = score
    flag = "  <-- beats BM25" if score > 0.1181 else ("  (beats v6 metadata 0.083)" if score > 0.083 else "")
    print(f"{name:22s} {score:9.4f}{flag}")

best = max(results, key=results.get)
print("-" * 48)
print(f"best: {best} = {results[best]:.4f}")
print("\nIf 'current_only' or 'last1user+current' >> full_dialogue -> fix is query construction (no new models).")
print("If all stay ~0.08 -> dense text retrieval is capped here; BM25-hybrid needed to clear baseline.")
