#!/usr/bin/env python
"""
infer_v6_1_devset.py - RS2026 Music-CRS, compiled NB03+NB04+NB05 (v6.1), DEV split, ONE process.

Pipeline (sequential; each model freed before the next so peak VRAM = the largest single stage):
  A. Retrieval  : 6-view fusion (+CF, dim-guarded) over ALL dev turns         [Qwen3-Embedding-0.6B + CLAP + SigLIP2*]
  B. Reasoner   : Qwen3-32B, thinking ON, on a subset (DEV_LIMIT)             [optional, USE_REASONER]
  C. Summarizer : phi-4, thinking OFF, opener-varied + NO emojis, same subset [the v5 judge fix lives here]
  D. Assemble   : ALL turns get predicted_track_ids; the subset also gets predicted_response.
  E. Validate   : schema check. NO zip (we are not submitting dev / Blind A).

*SigLIP2 image channel auto-disables (provided view is 768-dim; so400m text is 1152) - handled by the dim-guard.

v6.1 vs v6: summarizer SYS prompt now (1) forces varied openers and (2) bans emojis; outputs are emoji-stripped.
Retrieval & reasoner are unchanged from v6 (so nDCG@20 / CatDiv are identical to v6); only response STYLE changes.

Reads  (NB02 v6 artefacts, under processed/):
    catalog_v6.parquet, users_v6.parquet, turns_dev_v6.parquet,
    track_view_<view>_v6.npy (+ _ids), user_cf_v6.npy (+ _ids),
    preprocess_meta_v6.json, retrieval_weights_v6.json (optional; else defaults)
Writes (v6.1):
    processed/recs_dev_v6_1.json                                  (all dev turns, top-20)
    processed/reasoning_dev_v6_1.json                             (subset; if USE_REASONER)
    processed/exp/inference/devset/<TID>.json                     (prediction file for the evaluator)
    processed/exp/inference/devset/<TID>.meta.json                (run metadata -> consumed by the eval CSV)
Logs to /home/siwon/apps/RS2026_challenge/logs/  (same dir/scheme as v6).

Env knobs (all optional):
    TID=dev_v6_1_phi4   DEV_LIMIT=600   USE_REASONER=1   USE_RERANK=0
    SUMMARIZER_DIR=/data/siwon/models/phi-4
    REASONER_DIR=/data/siwon/models/Qwen3-32B
    RETRIEVAL_DEVICE=cuda:0  ENC_BATCH=32  GEN_BATCH=16  SUM_MAX_NEW=120  SUM_TEMPERATURE=0.9
    CUDA_VISIBLE_DEVICES=0,1,2,3,5
Run:  python infer_v6_1_devset.py
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,5")   # GPU 4 shared -> avoid
import sys, json, gc, time, math, re, logging, warnings
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
from tqdm.auto import tqdm
warnings.filterwarnings("ignore")

# ── paths / config ────────────────────────────────────────────────────────────
APP_DIR       = Path("/home/siwon/apps/RS2026_challenge")
PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
INFER_DIR     = PROCESSED_DIR / "exp" / "inference" / "devset"      # evaluator-style layout
LOGS_DIR      = APP_DIR / "logs"
MODELS_DIR    = Path("/data/siwon/models")
for d in (INFER_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SRC_VER  = "v6"      # which preprocessing artefacts to read
VER      = "v6_1"    # what we write
TID      = os.environ.get("TID", "dev_v6_1_phi4")
TOPK     = 20

DEVICE        = os.environ.get("RETRIEVAL_DEVICE", "cuda:0")
ENC_BATCH     = int(os.environ.get("ENC_BATCH", "32"))
ENC_MAXLEN    = int(os.environ.get("ENC_MAXLEN", "1024"))
CAND_POOL     = int(os.environ.get("CAND_POOL", "100"))
USE_RERANK    = bool(int(os.environ.get("USE_RERANK", "0")))
RERANK_TOPN   = int(os.environ.get("RERANK_TOPN", "100"))

USE_REASONER  = bool(int(os.environ.get("USE_REASONER", "1")))
DEV_LIMIT     = int(os.environ.get("DEV_LIMIT", "600"))            # turns sent through reason+summarize (0 = all)
REASONER_DIR  = Path(os.environ.get("REASONER_DIR", str(MODELS_DIR / "Qwen3-32B")))
SUMMARIZER_DIR= Path(os.environ.get("SUMMARIZER_DIR", str(MODELS_DIR / "phi-4")))
REASON_MAX_NEW= int(os.environ.get("REASON_MAX_NEW", "512"))
SUM_MAX_NEW   = int(os.environ.get("SUM_MAX_NEW", "120"))
GEN_BATCH     = int(os.environ.get("GEN_BATCH", "16"))
SUM_TEMP      = float(os.environ.get("SUM_TEMPERATURE", "0.9"))
SUM_TOP_P     = float(os.environ.get("SUM_TOP_P", "0.95"))
SEED          = int(os.environ.get("SEED", "42"))

EMB_DIR    = MODELS_DIR / "Qwen3-Embedding-0.6B"
CLAP_DIR   = MODELS_DIR / "clap-htsat-fused"
SIG_DIR    = MODELS_DIR / "siglip2-so400m-patch14-384"
RERANK_DIR = MODELS_DIR / "Qwen3-Reranker-4B"

import torch, torch.nn.functional as F
_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(LOGS_DIR / f"infer_{VER}_{_ts}.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("infer_v6_1")
log.info("v6.1 dev inference | tid=%s dev_limit=%s use_reasoner=%s summarizer=%s",
         TID, DEV_LIMIT, USE_REASONER, SUMMARIZER_DIR.name)

def free(*objs):
    for o in objs:
        try: del o
        except Exception: pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ── prompts (recorded into the meta sidecar) ─────────────────────────────────
REASONER_SYS = ("You are a music-recommendation analyst. Think step by step about the user's request, then "
                "output a SHORT rationale (<=80 words). Do not list track IDs.")

SUMMARIZER_SYS = (
    "You are a warm, concise music-recommendation assistant. Given the analyst notes and the top track, "
    "write ONE short reply (2-3 sentences) that names the track and artist, ties it to the user's request, "
    "and invites a small refinement.\n"
    "Style rules:\n"
    "- Vary how you OPEN every reply. Do NOT start with 'You might', 'Here', 'Based on', 'If you', or repeat an "
    "opening you've used. Begin differently each time: with the track name, a mood, a question, or an observation.\n"
    "- Use NO emojis, emoticons, kaomoji, or decorative symbols of any kind.\n"
    "- No lists, no track IDs, no preamble, no markdown.\n"
    "- Be natural and specific.")

SUMMARIZER_SYS_NOREASON = (
    "You are a warm, concise music-recommendation assistant. Given the user's request and the top recommended "
    "track, write ONE short reply (2-3 sentences) naming the track and artist and tying it to the request, then "
    "invite a small refinement.\n"
    "Style rules:\n"
    "- Vary how you OPEN every reply. Do NOT start with 'You might', 'Here', 'Based on', 'If you', or repeat an "
    "opening. Begin differently each time.\n"
    "- Use NO emojis, emoticons, kaomoji, or decorative symbols.\n"
    "- No lists, no track IDs, no preamble, no markdown.\n- Be natural and specific.")

# emoji / pictograph stripper (guarantees no emojis regardless of model output)
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F0FF"
    "\U0000FE00-\U0000FE0F\U0001F1E6-\U0001F1FF\U00002B00-\U00002BFF\U0000200D\U0000FE0F]+",
    flags=re.UNICODE)
def strip_emojis(t):
    t = EMOJI_RE.sub("", t or "")
    return re.sub(r"[ \t]{2,}", " ", t).strip()
def strip_think(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.DOTALL)
    return t.replace("<think>", "").replace("</think>", "").strip()

# ── load NB02 v6 artefacts ───────────────────────────────────────────────────
catalog = pd.read_parquet(PROCESSED_DIR / f"catalog_{SRC_VER}.parquet")
users   = pd.read_parquet(PROCESSED_DIR / f"users_{SRC_VER}.parquet")
turns   = pd.read_parquet(PROCESSED_DIR / f"turns_dev_{SRC_VER}.parquet").reset_index(drop=True)
meta    = json.load(open(PROCESSED_DIR / f"preprocess_meta_{SRC_VER}.json"))
CATALOG_SIZE = int(meta["catalog_size"])
track_ids = catalog["track_id"].astype(str).tolist()
name_by_id   = dict(zip(catalog["track_id"].astype(str),
                        catalog.get("track_name_disp", catalog["track_id"]).astype(str)))
artist_by_id = dict(zip(catalog["track_id"].astype(str),
                        catalog.get("artist_disp", pd.Series([""]*len(catalog))).astype(str)))
profile_str  = dict(zip(users["user_id"].astype(str), users["profile_str"]))
log.info("catalog=%d dev_turns=%d", len(catalog), len(turns))

# ===================== STAGE A - retrieval over ALL dev turns =====================
TEXT_VIEWS = ["metadata", "attributes", "lyrics"]; CLAP_VIEW="audio"; SIG_VIEW="image"; CF_VIEW="cf"

def load_view(view):
    p = PROCESSED_DIR / f"track_view_{view}_{SRC_VER}.npy"; q = PROCESSED_DIR / f"track_view_{view}_ids_{SRC_VER}.json"
    if not (p.exists() and q.exists()):
        log.warning("view %s missing -> disabled", view); return None
    ids = json.load(open(q)); assert ids == track_ids, f"view {view} id order != catalog"
    return F.normalize(torch.tensor(np.load(p), dtype=torch.float32), dim=1).to(DEVICE).contiguous()

view_vecs = {v: load_view(v) for v in TEXT_VIEWS + [CLAP_VIEW, SIG_VIEW, CF_VIEW]}
ucf = np.load(PROCESSED_DIR / f"user_cf_{SRC_VER}.npy")
ucf_ids = json.load(open(PROCESSED_DIR / f"user_cf_ids_{SRC_VER}.json"))
ucf_row = {u: i for i, u in enumerate(map(str, ucf_ids))}
ucf_t = torch.tensor(ucf, dtype=torch.float32)

def dialogue_to_text(h, q):
    hist = json.loads(h) if isinstance(h, str) else (h or [])
    return "\n".join([f"{m['role']}: {m['content']}" for m in hist] + [f"user: {q}"])
def _cap(d):
    c = ENC_MAXLEN * 4
    return d if len(d) <= c else d[-c:]
def zscore_rows(M):
    M = np.asarray(M, dtype=np.float64)
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-8)
def _dedup_topk(order_row, k):
    seen, out = set(), []
    for i in order_row:
        t = track_ids[i]
        if t not in seen:
            seen.add(t); out.append(t)
            if len(out) == k: break
    return out

_st_emb = _clap = _clap_tok = _sig = _sig_proc = None
def _dim_ok(qd, view):
    vt = view_vecs.get(view)
    if vt is None: return False
    if qd != vt.shape[1]:
        log.warning("[channel %s DISABLED] query dim %d != view dim %d", view, qd, vt.shape[1]); return False
    return True

def emb_scores(dlgs, view):
    global _st_emb
    if view_vecs[view] is None: return None
    if _st_emb is None:
        from sentence_transformers import SentenceTransformer
        log.info("loading Qwen3-Embedding-0.6B"); _st_emb = SentenceTransformer(str(EMB_DIR), device=DEVICE)
        try: _st_emb.max_seq_length = ENC_MAXLEN
        except Exception: pass
    instr = "Instruct: Given a multi-turn music conversation, retrieve tracks matching the user's stated and latent preferences\nQuery: "
    arr = _st_emb.encode([instr + _cap(d) for d in dlgs], batch_size=ENC_BATCH,
                         normalize_embeddings=True, convert_to_numpy=True)
    if not _dim_ok(arr.shape[1], view): return None
    return (torch.tensor(arr, device=DEVICE) @ view_vecs[view].T).float().cpu().numpy()

def clap_scores(dlgs):
    global _clap, _clap_tok
    if view_vecs[CLAP_VIEW] is None: return None
    if _clap is None:
        from transformers import ClapModel, AutoTokenizer
        log.info("loading CLAP"); _clap = ClapModel.from_pretrained(str(CLAP_DIR)).to(DEVICE).eval()
        _clap_tok = AutoTokenizer.from_pretrained(str(CLAP_DIR))
    outs = []
    with torch.no_grad():
        for s in range(0, len(dlgs), ENC_BATCH):
            enc = _clap_tok([_cap(d) for d in dlgs[s:s+ENC_BATCH]], return_tensors="pt",
                            padding=True, truncation=True, max_length=77).to(DEVICE)
            outs.append(F.normalize(_clap.get_text_features(**enc), dim=1).cpu())
    q = torch.cat(outs)
    if not _dim_ok(q.shape[1], CLAP_VIEW): return None
    return (q.to(DEVICE) @ view_vecs[CLAP_VIEW].T).float().cpu().numpy()

def siglip_scores(dlgs):
    global _sig, _sig_proc
    if view_vecs[SIG_VIEW] is None: return None
    if _sig is None:
        from transformers import AutoModel, AutoProcessor
        log.info("loading SigLIP2"); _sig = AutoModel.from_pretrained(str(SIG_DIR)).to(DEVICE).eval()
        _sig_proc = AutoProcessor.from_pretrained(str(SIG_DIR))
    outs = []
    with torch.no_grad():
        for s in range(0, len(dlgs), ENC_BATCH):
            enc = _sig_proc(text=[_cap(d) for d in dlgs[s:s+ENC_BATCH]], return_tensors="pt",
                            padding="max_length", truncation=True, max_length=64).to(DEVICE)
            outs.append(F.normalize(_sig.get_text_features(**enc), dim=1).cpu())
    q = torch.cat(outs)
    if not _dim_ok(q.shape[1], SIG_VIEW): return None
    return (q.to(DEVICE) @ view_vecs[SIG_VIEW].T).float().cpu().numpy()

def cf_scores(user_ids):
    if view_vecs[CF_VIEW] is None: return None
    rows = [ucf_t[ucf_row[str(u)]] if str(u) in ucf_row else torch.zeros(ucf_t.shape[1]) for u in user_ids]
    q = F.normalize(torch.stack(rows), dim=1)
    if not _dim_ok(q.shape[1], CF_VIEW): return None
    return (q.to(DEVICE) @ view_vecs[CF_VIEW].T).float().cpu().numpy()

CHANNELS = {"metadata": lambda d,u: emb_scores(d,"metadata"), "attributes": lambda d,u: emb_scores(d,"attributes"),
            "lyrics": lambda d,u: emb_scores(d,"lyrics"), "audio": lambda d,u: clap_scores(d),
            "image": lambda d,u: siglip_scores(d), "cf": lambda d,u: cf_scores(u)}
DEFAULT_WEIGHTS = {"metadata":1.0,"attributes":0.5,"lyrics":0.5,"audio":0.5,"image":0.25,"cf":1.0}
wpath = PROCESSED_DIR / f"retrieval_weights_{SRC_VER}.json"
WEIGHTS = json.load(open(wpath)).get("weights", DEFAULT_WEIGHTS) if wpath.exists() else dict(DEFAULT_WEIGHTS)
log.info("fusion weights: %s", WEIGHTS)

def channel_matrices(hs, qs, us):
    dlgs = [dialogue_to_text(h, q) for h, q in zip(hs, qs)]
    mats = {}
    for name, fn in CHANNELS.items():
        M = fn(dlgs, list(us))
        if M is not None: mats[name] = zscore_rows(M)
    return mats, dlgs

def fuse_topk(mats, k=TOPK, pool=None):
    names = [n for n in mats if WEIGHTS.get(n, 0) != 0]
    wsum = sum(abs(WEIGHTS[n]) for n in names) or 1.0
    fused = sum((WEIGHTS[n]/wsum) * mats[n] for n in names)
    pool = pool or k; cut = min(pool, fused.shape[1]-1)
    part = np.argpartition(-fused, kth=cut, axis=1)[:, :pool]
    return [cand[np.argsort(-fused[r, cand])].tolist() for r, cand in zip(range(fused.shape[0]), part)]

_reranker = None
def rerank(dlgs, idx_lists, k=TOPK):
    global _reranker
    if not USE_RERANK:
        return [_dedup_topk(ix, k) for ix in idx_lists]
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        log.info("loading reranker"); _reranker = CrossEncoder(str(RERANK_DIR), device=DEVICE, max_length=ENC_MAXLEN)
    out = []
    for d, ix in zip(dlgs, idx_lists):
        cand = ix[:RERANK_TOPN]
        sc = _reranker.predict([[_cap(d), catalog.iloc[i]["corpus_text"]] for i in cand], batch_size=ENC_BATCH)
        out.append(_dedup_topk([cand[j] for j in np.argsort(-np.asarray(sc))], k))
    return out

log.info("STAGE A: retrieval over %d dev turns ...", len(turns))
recs, t0 = [], time.time()
B = 256
for s in tqdm(range(0, len(turns), B), desc="retrieval"):
    chunk = turns.iloc[s:s+B]
    mats, dlgs = channel_matrices(chunk["chat_history"].tolist(), chunk["user_query"].tolist(),
                                  chunk["user_id"].tolist())
    idxs = fuse_topk(mats, k=TOPK, pool=max(CAND_POOL, TOPK))
    topk = rerank(dlgs, idxs)
    for (_, r), ids in zip(chunk.iterrows(), topk):
        recs.append({"session_id": r["session_id"], "user_id": r["user_id"],
                     "turn_number": int(r["turn_number"]), "predicted_track_ids": ids})
json.dump(recs, open(PROCESSED_DIR / f"recs_dev_{VER}.json", "w"), ensure_ascii=False, indent=2)
log.info("STAGE A done: recs_dev_%s.json (%d rows, %.1fs)", VER, len(recs), time.time()-t0)
channels_used = sorted(set(WEIGHTS) & set(channel_matrices(turns.head(1)["chat_history"].tolist(),
                        turns.head(1)["user_query"].tolist(), turns.head(1)["user_id"].tolist())[0].keys()))
free(_st_emb, _clap, _sig, _reranker); _st_emb = _clap = _sig = _reranker = None
for v in list(view_vecs): view_vecs[v] = None
free()

# subset that will receive generated responses
SUB = recs if DEV_LIMIT == 0 else recs[:DEV_LIMIT]
turn_lookup = {(r["session_id"], int(r["turn_number"])): r for _, r in turns.iterrows()}
log.info("response subset: %d turns", len(SUB))

# ===================== STAGE B - reasoner (subset, optional) =====================
reason_key = {}
if USE_REASONER:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    log.info("STAGE B: loading reasoner %s", REASONER_DIR)
    rtok = AutoTokenizer.from_pretrained(str(REASONER_DIR), padding_side="left")
    if rtok.pad_token is None: rtok.pad_token = rtok.eos_token
    rmodel = AutoModelForCausalLM.from_pretrained(str(REASONER_DIR), torch_dtype=torch.bfloat16,
                                                  device_map="auto").eval()
    rdm = getattr(rmodel, "hf_device_map", None); rdev = next(iter(rdm.values())) if rdm else "cuda:0"
    rdev = f"cuda:{rdev}" if isinstance(rdev, int) else rdev

    def render_reason(u):
        msgs = [{"role":"system","content":REASONER_SYS},{"role":"user","content":u}]
        try: return rtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError: return rtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def build_reason_user(rec):
        tr = turn_lookup.get((rec["session_id"], int(rec["turn_number"])), {})
        hist = json.loads(tr.get("chat_history","[]"))
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in hist[-6:])
        tops = rec["predicted_track_ids"][:5]
        cand = "\n".join(f"- {name_by_id.get(t,'?')} by {artist_by_id.get(t,'?')}" for t in tops)
        return (f"Conversation so far:\n{convo}\n\nCurrent user request: {tr.get('user_query','')}\n\n"
                f"Top candidate tracks:\n{cand}\n\nSummarise: (1) the user's inferred preferences "
                "(genre/mood/era/intent); (2) why the top candidate fits. <=80 words, no IDs.")

    t0 = time.time()
    for s in tqdm(range(0, len(SUB), GEN_BATCH), desc="reasoning"):
        chunk = SUB[s:s+GEN_BATCH]
        texts = [render_reason(build_reason_user(r)) for r in chunk]
        enc = rtok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(rdev)
        with torch.no_grad():
            out = rmodel.generate(**enc, max_new_tokens=REASON_MAX_NEW, do_sample=False, pad_token_id=rtok.pad_token_id)
        for r, g in zip(chunk, rtok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            reason_key[(r["session_id"], int(r["turn_number"]))] = strip_think(g)
    json.dump([{"session_id":k[0],"turn_number":k[1],"reasoning":v} for k,v in reason_key.items()],
              open(PROCESSED_DIR / f"reasoning_dev_{VER}.json","w"), ensure_ascii=False, indent=2)
    log.info("STAGE B done: %d rationales (%.1fs)", len(reason_key), time.time()-t0)
    free(rmodel, rtok); rmodel = rtok = None; free()
else:
    log.info("STAGE B skipped (USE_REASONER=0)")

# ===================== STAGE C - summarizer (phi-4, thinking OFF) =====================
from transformers import AutoTokenizer, AutoModelForCausalLM
import random
random.seed(SEED); torch.manual_seed(SEED)
log.info("STAGE C: loading summarizer %s", SUMMARIZER_DIR)
stok = AutoTokenizer.from_pretrained(str(SUMMARIZER_DIR), padding_side="left")
if stok.pad_token is None: stok.pad_token = stok.eos_token
smodel = AutoModelForCausalLM.from_pretrained(str(SUMMARIZER_DIR), torch_dtype=torch.bfloat16,
                                              device_map="auto").eval()
sdm = getattr(smodel, "hf_device_map", None); sdev = next(iter(sdm.values())) if sdm else "cuda:0"
sdev = f"cuda:{sdev}" if isinstance(sdev, int) else sdev
SYS = SUMMARIZER_SYS if USE_REASONER else SUMMARIZER_SYS_NOREASON

def render_sum(u):
    msgs = [{"role":"system","content":SYS},{"role":"user","content":u}]
    try: return stok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        try: return stok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return stok.apply_chat_template([{"role":"user","content":SYS+"\n\n"+u}], tokenize=False, add_generation_prompt=True)

def build_sum_user(rec):
    tr = turn_lookup.get((rec["session_id"], int(rec["turn_number"])), {})
    q = tr.get("user_query",""); prof = profile_str.get(str(rec["user_id"]), "")
    top = rec["predicted_track_ids"][0] if rec["predicted_track_ids"] else ""
    head = f"Top track: {name_by_id.get(top,'this track')} by {artist_by_id.get(top,'')}"
    if USE_REASONER:
        note = reason_key.get((rec["session_id"], int(rec["turn_number"])), "")
        return f"User request: {q}\nUser profile: {prof or '(none)'}\n{head}\nAnalyst notes: {note}\n\nWrite the reply now."
    return f"User request: {q}\nUser profile: {prof or '(none)'}\n{head}\n\nWrite the reply now."

def fallback(rec):
    top = rec["predicted_track_ids"][0] if rec["predicted_track_ids"] else ""
    nm, ar = name_by_id.get(top,"this track"), artist_by_id.get(top,"")
    return strip_emojis(f'"{nm}"{(" by " + ar) if ar else ""} fits what you described - give it a listen. '
                        "Want a different mood or tempo next?")

resp_by_key, t0 = {}, time.time()
for s in tqdm(range(0, len(SUB), GEN_BATCH), desc="summarizing"):
    chunk = SUB[s:s+GEN_BATCH]
    texts = [render_sum(build_sum_user(r)) for r in chunk]
    enc = stok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(sdev)
    with torch.no_grad():
        out = smodel.generate(**enc, max_new_tokens=SUM_MAX_NEW, do_sample=True, temperature=SUM_TEMP,
                              top_p=SUM_TOP_P, pad_token_id=stok.pad_token_id)
    for r, g in zip(chunk, stok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
        resp = strip_emojis(strip_think(g))                       # v6.1: emojis + any <think> removed
        if not resp or "<think>" in resp.lower():
            resp = fallback(r)
        resp_by_key[(r["session_id"], int(r["turn_number"]))] = resp
n_emoji_fb = sum(1 for v in resp_by_key.values() if not v)
log.info("STAGE C done: %d responses (%.1fs)", len(resp_by_key), time.time()-t0)
free(smodel, stok); smodel = stok = None; free()

# ===================== STAGE D - assemble prediction (+ meta), NO zip =====================
preds = []
for r in recs:
    key = (r["session_id"], int(r["turn_number"]))
    preds.append({"session_id": r["session_id"], "user_id": r["user_id"], "turn_number": int(r["turn_number"]),
                  "predicted_track_ids": r["predicted_track_ids"],
                  "predicted_response": resp_by_key.get(key, "")})   # subset has text; others empty
pred_path = INFER_DIR / f"{TID}.json"
json.dump(preds, open(pred_path, "w"), ensure_ascii=False, indent=2)

def distinct2(rs):
    ng, tot = set(), 0
    for r in rs:
        t = (r or "").split()
        for i in range(len(t)-1): ng.add((t[i], t[i+1])); tot += 1
    return (len(ng)/tot) if tot else 0.0
nonempty = [v for v in resp_by_key.values() if v.strip()]
meta_out = {
    "rec_version": "v6.1", "tid": TID,
    "dataset_origin": "talkpl-ai/TalkPlayData-Challenge-Dataset (test/dev split)",
    "n_predictions": len(preds), "n_responses": len(nonempty),
    "models": {"retriever": f"Qwen3-Embedding-0.6B + CLAP(audio){' + SigLIP2' if view_vecs.get('image') else ' [image disabled:dim]'} ; channels={channels_used}",
               "reasoner": ("Qwen3-32B (thinking ON)" if USE_REASONER else "none"),
               "summarizer": f"{SUMMARIZER_DIR.name} (thinking OFF)"},
    "prompts": {"reasoner_sys": (REASONER_SYS if USE_REASONER else ""),
                "summarizer_sys": SYS},
    "retrieval_weights": WEIGHTS, "use_rerank": USE_RERANK,
    "dev_limit": DEV_LIMIT, "created": datetime.now().isoformat(timespec="seconds"),
    "self_distinct2_subset": round(distinct2(nonempty), 4),
}
json.dump(meta_out, open(INFER_DIR / f"{TID}.meta.json", "w"), ensure_ascii=False, indent=2)
log.info("self Distinct-2 over %d responses: %.4f", len(nonempty), meta_out["self_distinct2_subset"])

# ===================== STAGE E - validate (NO zip) =====================
req = {"session_id","user_id","turn_number","predicted_track_ids","predicted_response"}
bad = 0
for i, e in enumerate(preds):
    if req - set(e): bad += 1
    ids = e["predicted_track_ids"]
    if len(ids) != 20 or len(ids) != len(set(ids)): bad += 1
assert bad == 0, f"{bad} schema problems"
log.info("VALID: %d rows, 20 unique tracks each. prediction -> %s", len(preds), pred_path)
log.info("meta -> %s", INFER_DIR / f"{TID}.meta.json")
log.info("Next: python eval_composite_2026-06-24.py --tid %s", TID)
