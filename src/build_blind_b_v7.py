#!/usr/bin/env python
"""
build_blind_b_v7.py - standalone builder for turns_blind_b_v7.parquet (CPU only, no VRAM).

Mirrors NB02_v7's build_blind_inputs EXACTLY, but reads the already-saved catalog_v7.parquet
(for track_meta_map) instead of re-downloading/rebuilding it. Only pulls the Blind B conversation repo.

Blind B specifics (per org email): 40/80 sessions are cold-start -> user_id may be null/missing.
This handles that gracefully (keeps whatever user_id the row has, even None) so downstream NB04/05
can route cold users. conversation_goal/goal_progress/thought are absent in B; we don't use them anyway.

Reads:  catalog_v7.parquet, HF talkpl-ai/TalkPlayData-Challenge-Blind-B
Writes: /data/siwon/datasets/RS2026_challenge/processed/turns_blind_b_v7.parquet
Run:    python build_blind_b_v7.py
"""
import os, json
from pathlib import Path
os.environ.setdefault("HF_HOME", "/data/siwon/datasets/RS2026_challenge/originals/hf_cache")
import pandas as pd, numpy as np
from tqdm.auto import tqdm
from datasets import load_dataset, concatenate_datasets

PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
ENV_PATH      = Path("/home/siwon/apps/.env")
VER = "v7"
BLIND_B_REPO = "talkpl-ai/TalkPlayData-Challenge-Blind-B"

# --- HF login (same loader as NB02) ---
def load_hf_token(env_path):
    if not env_path.exists(): return os.environ.get("HF_TOKEN")
    keys = {"HF_TOKEN","HUGGINGFACE_TOKEN","HUGGING_FACE_HUB_TOKEN","HF_HUB_TOKEN"}
    for line in env_path.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k,v=line.split("=",1)
        if k.strip().upper() in keys: return v.strip().strip('"').strip("'")
    return os.environ.get("HF_TOKEN")
tok = load_hf_token(ENV_PATH)
if tok:
    os.environ["HF_TOKEN"]=tok; os.environ["HUGGING_FACE_HUB_TOKEN"]=tok
    try:
        from huggingface_hub import login; login(token=tok); print("[ok] HF login")
    except Exception as e: print("[warn] login:", e)

# --- rebuild track_meta_map from the saved catalog (NO re-download, NO embedding) ---
cat = pd.read_parquet(PROCESSED_DIR / f"catalog_{VER}.parquet")
track_meta_map = {r["track_id"]: r["corpus_text"] for _, r in cat.iterrows()}
print(f"[ok] catalog loaded: {len(cat)} tracks")

def load_concat(repo, prefer="test"):
    ds = load_dataset(repo)
    if prefer in ds: return ds[prefer].to_pandas()
    return concatenate_datasets([ds[k] for k in ds.keys()]).to_pandas()

# --- identical helpers to NB02_v7 ---
def normalize_conv(conv):
    if isinstance(conv, dict):
        conv = [dict(zip(conv, vals)) for vals in zip(*conv.values())]
    return list(conv)

def _user_query_for_turn(cur_df):
    if "role" in cur_df.columns:
        u = cur_df[cur_df["role"] == "user"]
        if len(u): return u.iloc[0]["content"]
    return cur_df.iloc[0]["content"]

def build_blind_inputs(repo, out_name):
    try:
        dfb = load_concat(repo)
    except Exception as e:
        print(f"[FAIL] {repo}: {e}"); raise
    print(f"[ok] Blind B loaded: {len(dfb)} sessions | cols={list(dfb.columns)}")
    rows = []
    for _, item in tqdm(dfb.iterrows(), total=len(dfb), desc="blind B inputs"):
        sid = item.get("session_id")
        uid = item.get("user_id", None)          # cold-start: may be missing/None
        cdf = pd.DataFrame(normalize_conv(item["conversations"]))
        if "turn_number" not in cdf.columns or len(cdf)==0: continue
        t_max = int(cdf["turn_number"].max())
        cur = cdf[cdf["turn_number"]==t_max].reset_index(drop=True)
        if len(cur) < 1: continue
        hist_df = cdf[cdf["turn_number"] < t_max]
        history = []
        for m in hist_df.to_dict("records"):
            role, content = m["role"], m["content"]
            if role == "music":
                role="assistant"; content = track_meta_map.get(content, content)
            history.append({"role": role, "content": content})
        rows.append({"session_id": sid, "user_id": uid, "turn_number": t_max,
                     "chat_history": json.dumps(history, ensure_ascii=False),
                     "user_query": _user_query_for_turn(cur)})
    out = pd.DataFrame(rows)
    out.to_parquet(PROCESSED_DIR / out_name, index=False)
    n_cold = int(out["user_id"].isna().sum()) if "user_id" in out.columns else -1
    print(f"saved {out_name} | rows: {len(out)} | null user_id (cold-start): {n_cold}")

build_blind_inputs(BLIND_B_REPO, f"turns_blind_b_{VER}.parquet")
