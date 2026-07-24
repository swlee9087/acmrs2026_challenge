#!/usr/bin/env python
"""
crs_blind_b_v11.py - RS2026 Music-CRS, Blind B end-to-end, ONE FILE.

WHY v11 (v10 RRF retrieval + Qwen3-Reranker-4B cross-encoder over top-100): v7's fine-tuned fusion collapsed on deep turns (deepest-turn dev nDCG@20 = 0.06 << v5's 0.2076).
This file RESTORES v5's validated retrieval recipe unchanged (BM25 ⊕ Qwen3-text-dense ⊕ history, z-score fusion,
ALPHA=0.5, request-focused dense query) and runs it on Blind B, then applies the v7 response improvements
(top-3 grounding, hedging, anti-filler prompt) to produce the final submission JSON.

Pipeline (all in this process, sequential, VRAM freed between stages):
  1. RETRIEVAL - v5 SparseRetriever + QwenDenseRetriever + history channel + batch_recommend (verbatim).
                  Reads v5 catalog + the v5 Qwen catalog embeddings already on disk.
  2. REASONER - Qwen3-32B (thinking ON) over the TOP-3 candidates -> short rationale.
  3. SUMMARIZER - phi-4 (thinking OFF) -> final predicted_response (top-3 grounded, hedged, no filler/emoji).
  4. PRELIM - CatDiv + LexDiv (+ proxy judge) for Blind B (no GT -> no nDCG; that's leaderboard-only).

Reads (v5 artifacts, already on disk):
  catalog_v5.parquet, users_v5.parquet, preprocess_meta_v5.json,
  track_text_embeddings_v5.npy (+ ids/meta), user_history_v5.json,
  turns_blind_b_v7.parquet   (Blind B inputs; same corpus_text construction as v5 -> embeddings align)
Writes (v11):
  recs_blind_b_v11.json          (retrieval only: session_id,user_id,turn_number,predicted_track_ids)
  reasoning_blind_b_v11.json     (rationales)
  prediction_blind_b_v11.json    (FINAL submission: + predicted_response)  <-- you rename/zip this
  prelim_composite_blind_b_v11.json

GPUs: all exposed (0-6). Retrieval pins to cuda:0; LLMs shard via device_map="auto".
Run:  python crs_blind_b_v11.py
Knobs (env): ALPHA=0.5 HISTORY_WEIGHT=0.15 RETRIEVAL_DEVICE=cuda:0 GEN_BATCH=8/16 JUDGE=proxy|none
             STAGE=all|retrieve|generate   LIMIT=0
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json, math, re, time, logging, warnings, random, collections
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
import scipy.sparse as sp
warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
MODELS_DIR    = Path("/data/siwon/models")
LOGS_DIR      = Path("/home/siwon/apps/RS2026_challenge/logs"); LOGS_DIR.mkdir(parents=True, exist_ok=True)
V5, VER = "v5", "v11"
TOPK = 20

RETRIEVAL_DEVICE = os.environ.get("RETRIEVAL_DEVICE", "cuda:0")
ALPHA            = float(os.environ.get("ALPHA", "0.5"))
RRF_K            = int(os.environ.get("RRF_K", "60"))   # standard RRF damping constant
USE_RERANK       = os.environ.get("USE_RERANK", "1") == "1"
RERANK_TOPN      = int(os.environ.get("RERANK_TOPN", "100"))
RERANKER_DIR     = Path(os.environ.get("RERANKER_DIR", str(MODELS_DIR / "Qwen3-Reranker-4B")))            # BM25 vs dense (v5 best)
_beta_env = os.environ.get("BETA", ""); BETA = float(_beta_env) if _beta_env else None
HISTORY_WEIGHT     = float(os.environ.get("HISTORY_WEIGHT", "0.15"))
HISTORY_MAX_TRACKS = int(os.environ.get("HISTORY_MAX_TRACKS", "50"))
QENC_BATCH  = int(os.environ.get("QENC_BATCH", "16"))
QENC_MAXLEN = int(os.environ.get("QENC_MAXLEN", "1024"))
GEN_BATCH   = int(os.environ.get("GEN_BATCH", "8"))
SUM_BATCH   = int(os.environ.get("SUM_BATCH", "16"))
SEED        = int(os.environ.get("SEED", "42"))
TOP_FOR_REASON = int(os.environ.get("TOP_FOR_REASON", "3"))
TOP_FOR_RESP   = int(os.environ.get("TOP_FOR_RESP", "3"))
SUM_MAX_NEW = int(os.environ.get("SUM_MAX_NEW", "120"))
REASON_MAX_NEW = int(os.environ.get("REASON_MAX_NEW", "512"))
SUM_TEMP = float(os.environ.get("SUM_TEMPERATURE", "0.9")); SUM_TOP_P = float(os.environ.get("SUM_TOP_P", "0.95"))
JUDGE = os.environ.get("JUDGE", "proxy"); JUDGE_SAMPLE = int(os.environ.get("JUDGE_SAMPLE", "120"))
STAGE = os.environ.get("STAGE", "all")  # all | retrieve | generate
LIMIT = int(os.environ.get("LIMIT", "0"))
REASONER_DIR   = Path(os.environ.get("REASONER_DIR", str(MODELS_DIR / "Qwen3-32B")))
SUMMARIZER_DIR = Path(os.environ.get("SUMMARIZER_DIR", str(MODELS_DIR / "phi-4")))
QWEN_DIR       = Path(os.environ.get("QWEN_DIR", str(MODELS_DIR / "Qwen3-Embedding-4B")))
BLINDB_TURNS   = PROCESSED_DIR / "turns_blind_b_v7.parquet"   # built by build_blind_b_v7.py (same corpus as v5)

_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(LOGS_DIR / f"crs_blindb_{VER}_{_ts}.log", encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.getLogger("v11")
random.seed(SEED); np.random.seed(SEED)
log.info("v11 Blind B | ALPHA=%.2f HISTORY_WEIGHT=%.2f stage=%s", ALPHA, HISTORY_WEIGHT, STAGE)

import torch, torch.nn.functional as F
torch.manual_seed(SEED)
try: torch.cuda.manual_seed_all(SEED)
except Exception: pass

# ─────────────────────────── load v5 artifacts ───────────────────────────
catalog = pd.read_parquet(PROCESSED_DIR / f"catalog_{V5}.parquet")
meta = json.load(open(PROCESSED_DIR / f"preprocess_meta_{V5}.json"))
CATALOG_SIZE = int(meta["catalog_size"])
track_ids = catalog["track_id"].astype(str).tolist()
tid2row = {t: i for i, t in enumerate(track_ids)}
try:
    users = pd.read_parquet(PROCESSED_DIR / f"users_{V5}.parquet")
    user_profile_str = dict(zip(users["user_id"].astype(str), users["profile_str"]))
except Exception:
    user_profile_str = {}

# Qwen catalog text embeddings (v5) - loader mirrors v5 NB03 load_emb() exactly
def load_emb(prefix):
    p = PROCESSED_DIR / f"{prefix}_embeddings_{V5}.npy"
    q = PROCESSED_DIR / f"{prefix}_emb_ids_{V5}.json"
    if p.exists() and q.exists():
        mat = np.load(p); ids = json.load(open(q))
        log.info("%s embeddings: %s", prefix, mat.shape)
        return mat, {i: k for k, i in enumerate(map(str, ids))}
    log.info("%s embeddings not found.", prefix)
    return None, None
track_text_emb_mat, track_text_emb_idx = load_emb("track_text")
_meta_p = PROCESSED_DIR / f"track_text_emb_meta_{V5}.json"
qwen_emb_meta = json.load(open(_meta_p)) if _meta_p.exists() else {}

# listening history (v5) - cold-start Blind B rows simply won't have entries -> channel auto-zeroes
user_history_map = {}
_uh = PROCESSED_DIR / f"user_history_{V5}.json"
if _uh.exists():
    user_history_map = {str(k): [str(t) for t in v] for k, v in json.load(open(_uh)).items()}

# Blind B inputs
turns_b = pd.read_parquet(BLINDB_TURNS).reset_index(drop=True)
if LIMIT: turns_b = turns_b.head(LIMIT)
log.info("catalog=%d | qwen_emb=%s | blindB_turns=%d", len(catalog),
         None if track_text_emb_mat is None else track_text_emb_mat.shape, len(turns_b))

# ─────────────────── v5 retrieval primitives (unchanged) ───────────────────
_tok = re.compile(r"[a-z0-9]+")
def tokenize(text): return _tok.findall((text or "").lower())

def zscore_rows(M):
    M = np.asarray(M, dtype=np.float64)
    mu = M.mean(axis=1, keepdims=True); sd = M.std(axis=1, keepdims=True)
    return (M - mu) / (sd + 1e-8)

def _dedup_topk(track_ids, order_row, k):
    seen, out = set(), []
    for i in order_row:
        t = track_ids[i]
        if t not in seen:
            seen.add(t); out.append(t)
            if len(out) == k: break
    return out

def dialogue_to_text(chat_history_json, user_query):
    """Full dialogue text - LEXICAL (BM25) channel."""
    hist = json.loads(chat_history_json) if isinstance(chat_history_json, str) else (chat_history_json or [])
    parts = [f"{m['role']}: {m['content']}" for m in hist]
    parts.append(f"user: {user_query}")
    return "\n".join(parts)

def build_dense_query(chat_history_json, user_query, prior_user_turns=3):
    """Dense-side: emphasize CURRENT request (repeated), keep a little prior-USER context, drop assistant turns."""
    hist = json.loads(chat_history_json) if isinstance(chat_history_json, str) else (chat_history_json or [])
    prev_user = [m["content"] for m in hist if m.get("role") == "user"]
    parts = []
    if prev_user:
        parts.append("Conversation so far (user preferences): " + " | ".join(prev_user[-prior_user_turns:]))
    parts.append(f"Current request: {user_query}")
    parts.append(f"Current request: {user_query}")   # repeated so it dominates the pooled vector
    return "\n".join(parts)

class SparseRetriever:
    """Batched BM25 over track corpus_text (rank_bm25.BM25Okapi IDF). Verbatim from v5."""
    def __init__(self, catalog, k1=1.5, b=0.75, epsilon=0.25):
        self.track_ids = catalog["track_id"].astype(str).tolist()
        self.k1, self.b = k1, b
        log.info("Tokenizing catalog for BM25 ...")
        docs = [tokenize(t) for t in catalog["corpus_text"].tolist()]
        N = len(docs)
        vocab = {}
        for d in docs:
            for w in d:
                if w not in vocab: vocab[w] = len(vocab)
        V = len(vocab); self.vocab = vocab
        dl = np.array([len(d) for d in docs], dtype=np.float64)
        avgdl = dl.mean() if N else 0.0
        rows, cols, vals = [], [], []
        df = np.zeros(V, dtype=np.float64)
        for di, d in enumerate(docs):
            tf = {}
            for w in d: tf[w] = tf.get(w, 0) + 1
            for w, c in tf.items():
                wi = vocab[w]; rows.append(di); cols.append(wi); vals.append(c); df[wi] += 1
        TF = sp.csr_matrix((vals, (rows, cols)), shape=(N, V), dtype=np.float64)
        idf = np.log(N - df + 0.5) - np.log(df + 0.5)
        avg_idf = idf.mean() if V else 0.0
        idf = np.where(idf < 0, epsilon * avg_idf, idf)
        denom_len = self.k1 * (1.0 - self.b + self.b * (dl / (avgdl + 1e-12)))
        TF = TF.tocoo()
        contrib = (TF.data * (self.k1 + 1.0)) / (TF.data + denom_len[TF.row]) * idf[TF.col]
        self.D = sp.csr_matrix((contrib, (TF.row, TF.col)), shape=(N, V), dtype=np.float64)
        log.info("BM25 index over %d tracks (vocab=%d)", N, V)

    def batch_scores(self, query_texts) -> np.ndarray:
        rows, cols, data = [], [], []
        for qi, qt in enumerate(query_texts):
            for w in tokenize(qt):
                wi = self.vocab.get(w)
                if wi is not None: rows.append(wi); cols.append(qi); data.append(1.0)
        Q = sp.csr_matrix((data, (rows, cols)), shape=(self.D.shape[1], len(query_texts)), dtype=np.float64)
        return np.asarray((self.D @ Q).todense()).T   # (B x N)

class QwenDenseRetriever:
    """Cosine retrieval in Qwen3 TEXT space. Verbatim from v5."""
    def __init__(self, catalog, text_emb_mat, text_emb_idx, model_dir, meta, device="cpu"):
        self.track_ids = catalog["track_id"].astype(str).tolist()
        self.device = device; self.ok = False
        if text_emb_mat is None:
            log.info("Qwen text-dense disabled (no track_text_embeddings)."); return
        idx = [text_emb_idx.get(t) for t in self.track_ids]
        if not all(i is not None for i in idx):
            log.warning("Qwen track embeddings miss some ids; channel disabled."); return
        self.track_vecs = torch.tensor(text_emb_mat[idx], dtype=torch.float32)
        self.track_vecs = F.normalize(self.track_vecs, dim=1).to(device).contiguous()
        self.dim = self.track_vecs.shape[1]
        self.q_instruction = (meta or {}).get("query_instruction", "")
        self._model_dir = str(model_dir); self.encoder = None; self.ok = True
        log.info("Qwen text-dense index on %s: %s", device, tuple(self.track_vecs.shape))

    def _ensure_encoder(self):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            log.info("Loading Qwen3 query encoder from %s", self._model_dir)
            self.encoder = SentenceTransformer(self._model_dir, device=self.device,
                                               truncate_dim=self.dim,
                                               model_kwargs={"torch_dtype": torch.bfloat16})

    def score_from_vectors(self, qvecs):
        if not self.ok or qvecs is None: return None
        q = torch.as_tensor(qvecs, dtype=torch.float32, device=self.device)
        q = F.normalize(q, dim=1)
        with torch.no_grad():
            s = q @ self.track_vecs.T; out = s.float().cpu().numpy()
        del q, s; torch.cuda.empty_cache()
        return out

    def batch_scores(self, dialogues):
        if not self.ok: return None
        self._ensure_encoder()
        try: self.encoder.max_seq_length = QENC_MAXLEN
        except Exception: pass
        instr = self.q_instruction or ""
        texts = [instr + d for d in dialogues]
        with torch.no_grad():
            q = self.encoder.encode(texts, batch_size=QENC_BATCH, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        q = torch.tensor(q, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            s = (q @ self.track_vecs.T).float().cpu().numpy()
        del q; torch.cuda.empty_cache()
        return s

def get_user_vec(user_id):  # provided multimodal channel unused in v5 (beta auto=1.0) -> returns None
    return None

# build retrieval channels
sparse = SparseRetriever(catalog)
qwen_dense = QwenDenseRetriever(catalog, track_text_emb_mat, track_text_emb_idx,
                                model_dir=QWEN_DIR, meta=qwen_emb_meta, device=RETRIEVAL_DEVICE)
USE_QWEN = qwen_dense.ok
USE_HISTORY = bool(user_history_map) and USE_QWEN
log.info("USE_QWEN=%s USE_HISTORY=%s", USE_QWEN, USE_HISTORY)

def _history_centroid(user_id):
    hist = user_history_map.get(str(user_id), [])
    rows = [track_text_emb_idx[t] for t in hist if t in track_text_emb_idx]
    if not rows: return None
    rows = rows[:HISTORY_MAX_TRACKS]
    v = track_text_emb_mat[rows].astype(np.float32).mean(axis=0)
    n = np.linalg.norm(v)
    return (v / n) if n > 0 else None

def history_batch_scores(user_ids):
    if not USE_HISTORY: return None
    dim = qwen_dense.dim
    Q = np.zeros((len(user_ids), dim), dtype=np.float32); have = False
    for i, u in enumerate(user_ids):
        c = _history_centroid(u)
        if c is not None: Q[i] = c; have = True
    if not have: return None
    return qwen_dense.score_from_vectors(Q)

def batch_recommend(chat_histories, user_queries, user_ids, alpha=None, beta=None, gamma=None, k=TOPK):
    if alpha is None: alpha = ALPHA
    if beta  is None: beta  = (1.0 if USE_QWEN else 0.0) if BETA is None else BETA
    if gamma is None: gamma = HISTORY_WEIGHT if USE_HISTORY else 0.0
    sparse_dlgs = [dialogue_to_text(h, q) for h, q in zip(chat_histories, user_queries)]
    dense_dlgs  = [build_dense_query(h, q) for h, q in zip(chat_histories, user_queries)]
    # ---- channel score matrices [B, N] ----
    sparse_M = sparse.batch_scores(sparse_dlgs) if alpha > 0.0 else None
    qwen_M   = qwen_dense.batch_scores(dense_dlgs) if (beta > 0.0 and USE_QWEN and alpha < 1.0) else None
    hist_M   = history_batch_scores(user_ids) if gamma > 0.0 else None

    # ---- Reciprocal Rank Fusion across channels ----
    # RRF(d) = sum_c w_c / (RRF_K + rank_c(d)); rank from each channel's own score ordering.
    # weights follow the v5 operating point: sparse=alpha, dense=(1-alpha), history=gamma.
    channels = []
    if sparse_M is not None: channels.append((sparse_M, alpha))
    if qwen_M   is not None: channels.append((qwen_M, (1.0 - alpha)))
    if hist_M   is not None: channels.append((hist_M, gamma))
    if not channels:  # degenerate guard
        return [[] for _ in range(len(chat_histories))]

    Bn = channels[0][0].shape[0]; Nn = channels[0][0].shape[1]
    rrf = np.zeros((Bn, Nn), dtype=np.float64)
    POOL = min(k * 5, Nn)
    for M, w in channels:
        if w <= 0: continue
        # per-row: take top-POOL by this channel, assign reciprocal rank
        top = np.argpartition(-M, kth=POOL - 1, axis=1)[:, :POOL]
        for r in range(Bn):
            cand = top[r]
            order = cand[np.argsort(-M[r, cand])]
            for rank, d in enumerate(order):
                rrf[r, d] += w / (RRF_K + rank)

    topk_idx = np.argpartition(-rrf, kth=min(k * 3, Nn - 1), axis=1)[:, :k * 3]
    out = []
    for row, cand in zip(range(Bn), topk_idx):
        order = cand[np.argsort(-rrf[row, cand])]
        out.append(_dedup_topk(sparse.track_ids, order.tolist(), k))
    return out

# ─────────────────────────── STAGE 1: retrieval ───────────────────────────
RECS_PATH = PROCESSED_DIR / f"recs_blind_b_{VER}.json"
def run_retrieval():
    recs = []
    B = 256
    for s in range(0, len(turns_b), B):
        chunk = turns_b.iloc[s:s+B]
        outs = batch_recommend(chunk["chat_history"].tolist(), chunk["user_query"].tolist(),
                               [str(u) if u is not None else None for u in chunk["user_id"].tolist()])
        for (_, r), ids in zip(chunk.iterrows(), outs):
            recs.append({"session_id": r["session_id"], "user_id": r.get("user_id"),
                         "turn_number": int(r["turn_number"]), "predicted_track_ids": ids})
        log.info("retrieved %d/%d", min(s+B, len(turns_b)), len(turns_b))
    json.dump(recs, open(RECS_PATH, "w"), ensure_ascii=False, indent=2)
    log.info("wrote %s (%d rows)", RECS_PATH.name, len(recs))
    return recs

if STAGE in ("all", "retrieve"):
    recs = run_retrieval()
    # free retrieval VRAM before LLMs load
    try:
        del qwen_dense.encoder
    except Exception: pass
    qwen_dense.encoder = None
    import gc; gc.collect(); torch.cuda.empty_cache()
else:
    recs = json.load(open(RECS_PATH))

if STAGE == "retrieve":
    log.info("STAGE=retrieve done -> %s", RECS_PATH); raise SystemExit(0)

# ─────────────────── STAGE 1.5: cross-encoder rerank (Qwen3-Reranker-4B) ───────────────────
# Re-pull a WIDE pool (top-RERANK_TOPN) with the same RRF fusion, then cross-encode (query, track_text)
# and keep the reranker's top-20. Cross-encoder = genuine new relevance signal (not channel reshuffling).
def _track_text(tid):
    r = tid2row.get(tid)
    return catalog.iloc[r]["corpus_text"] if r is not None else ""

if USE_RERANK and RERANKER_DIR.exists():
    from sentence_transformers import CrossEncoder
    ce = None
    try:
        ce = CrossEncoder(str(RERANKER_DIR), device=RETRIEVAL_DEVICE, max_length=512)
        # FIX: Qwen reranker has no pad token by default -> set it so batched predict works
        if ce.tokenizer.pad_token is None:
            ce.tokenizer.pad_token = ce.tokenizer.eos_token
        if getattr(ce.model.config, "pad_token_id", None) is None:
            ce.model.config.pad_token_id = ce.tokenizer.pad_token_id
        log.info("reranker loaded (pad_token=%s)", ce.tokenizer.pad_token)
    except Exception as e:
        log.warning("reranker load failed (%s) -> skipping rerank", e); ce = None

    if ce is not None:
        # wide retrieval pool
        wide = batch_recommend(turns_b["chat_history"].tolist(), turns_b["user_query"].tolist(),
                               [str(u) if u is not None else None for u in turns_b["user_id"].tolist()],
                               k=RERANK_TOPN)
        qfn_map = {(r["session_id"], int(r["turn_number"])): None for r in recs}
        new_recs = []
        for i, (_, tr) in enumerate(turns_b.iterrows()):
            q = build_dense_query(tr["chat_history"], tr["user_query"])
            cand_ids = wide[i][:RERANK_TOPN]
            if not cand_ids:
                new_recs.append({"session_id": tr["session_id"], "user_id": tr.get("user_id"),
                                 "turn_number": int(tr["turn_number"]), "predicted_track_ids": []}); continue
            pairs = [(q, _track_text(t)) for t in cand_ids]
            scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
            order = np.argsort(-np.asarray(scores))
            ids = [cand_ids[j] for j in order][:TOPK]
            new_recs.append({"session_id": tr["session_id"], "user_id": tr.get("user_id"),
                             "turn_number": int(tr["turn_number"]), "predicted_track_ids": ids})
            if i % 20 == 0: log.info("reranked %d/%d", i, len(turns_b))
        recs = new_recs
        json.dump(recs, open(RECS_PATH, "w"), ensure_ascii=False, indent=2)
        log.info("rerank done -> overwrote %s (%d rows)", RECS_PATH.name, len(recs))
        del ce; import gc; gc.collect(); torch.cuda.empty_cache()
else:
    log.info("rerank skipped (USE_RERANK=%s, dir exists=%s)", USE_RERANK, RERANKER_DIR.exists())

# ─────────────────── name/artist maps for generation ───────────────────
name_by_id   = dict(zip(catalog["track_id"].astype(str),
                        catalog.get("track_name_disp", catalog["track_id"]).astype(str)))
artist_by_id = dict(zip(catalog["track_id"].astype(str),
                        catalog.get("artist_disp", pd.Series([""]*len(catalog))).astype(str)))
turn_key = {(r["session_id"], int(r["turn_number"])): r for _, r in turns_b.iterrows()}

# ─────────────────────────── STAGE 2: reasoner ───────────────────────────
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_llm(model_dir):
    tok = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16,
                                                 device_map="auto").eval()
    dm = getattr(model, "hf_device_map", None)
    dev = next(iter(dm.values())) if dm else "cuda:0"
    if isinstance(dev, int): dev = f"cuda:{dev}"
    return tok, model, dev

REASON_SYS = ("You are a music-recommendation analyst. Think step by step about the user's request, then output a "
       "SHORT rationale (<=90 words). Cover the user's inferred preferences AND briefly why EACH of the top "
       "candidates fits, or state plainly if a candidate is a weak match. Be direct and specific: name concrete "
       "attributes (genre, mood, era, instrumentation, tempo) that tie each track to the request. No emojis. No "
       "vague cushion words (e.g. 'maybe', 'perhaps', 'kind of', 'something for everyone'), no hedging filler, and "
       "no repeated phrasing across candidates. Do not list track IDs.")

def strip_think(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.DOTALL)
    return t.replace("<think>", "").replace("</think>", "").strip()

REASON_PATH = PROCESSED_DIR / f"reasoning_blind_b_{VER}.json"
def run_reasoner():
    tok, model, dev = load_llm(REASONER_DIR)
    def render(sys, usr):
        msgs=[{"role":"system","content":sys},{"role":"user","content":usr}]
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    def build_user(rec):
        key=(rec["session_id"], int(rec["turn_number"])); tr=turn_key.get(key, {})
        hist=json.loads(tr.get("chat_history","[]")); convo="\n".join(f"{m['role']}: {m['content']}" for m in hist[-6:])
        q=tr.get("user_query",""); tops=rec["predicted_track_ids"][:TOP_FOR_REASON]
        cand="\n".join(f"{i+1}. {name_by_id.get(t,'?')} by {artist_by_id.get(t,'?')}" for i,t in enumerate(tops))
        return (f"Conversation so far:\n{convo}\n\nCurrent user request: {q}\n\n"
                f"Top {len(tops)} candidate tracks:\n{cand}\n\nSummarise: (1) inferred preferences "
                "(genre/mood/era/intent); (2) for EACH candidate one phrase on fit or weak match. <=90 words, no IDs.")
    out_rows=[]; t0=time.time()
    for s in range(0, len(recs), GEN_BATCH):
        chunk=recs[s:s+GEN_BATCH]; texts=[render(REASON_SYS, build_user(r)) for r in chunk]
        enc=tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(dev)
        with torch.no_grad():
            o=model.generate(**enc, max_new_tokens=REASON_MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        gen=tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for r,a in zip(chunk, gen):
            out_rows.append({"session_id":r["session_id"],"turn_number":int(r["turn_number"]),"reasoning":strip_think(a)})
        log.info("reasoned %d/%d (%.0fs)", min(s+GEN_BATCH,len(recs)), len(recs), time.time()-t0)
    json.dump(out_rows, open(REASON_PATH,"w"), ensure_ascii=False, indent=2)
    del model; import gc; gc.collect(); torch.cuda.empty_cache()
    return out_rows

reasoning = run_reasoner()
reason_key = {(r["session_id"], int(r["turn_number"])): r["reasoning"] for r in reasoning}

# ─────────────────────────── STAGE 3: summarizer ───────────────────────────
SUM_SYS = ("You are a music-recommendation assistant. Using the analyst notes and the candidate tracks, write ONE "
       "reply of 2-3 sentences. Name the single best-fit track (title and artist) and tie it directly to the "
       "user's request; you MAY mention one alternative from the other candidates if it genuinely fits. If the "
       "analyst notes say the match is weak, be honest that it is an approximate fit rather than overstating. "
       "Be specific and direct: reference the concrete attribute (genre, mood, era, tempo, instrumentation) that "
       "makes it fit. Then invite one refinement. Hard rules: no emojis; no vague cushion words ('maybe', "
       "'perhaps', 'kind of', 'I think you'll enjoy', 'something for everyone'); no hedging filler; vary your "
       "wording (do not reuse a fixed opener); no lists; no track IDs; no preamble.")
_EMOJI = re.compile("[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF" "\U00002B00-\U00002BFF" "\U0000FE00-\U0000FE0F" "]+", flags=re.UNICODE)
def strip_emojis(t): return _EMOJI.sub("", t or "").strip()
def clean_resp(t): return strip_emojis(strip_think(t))
_STOCK = "based on our conversation, i think you'll enjoy"

PRED_PATH = PROCESSED_DIR / f"prediction_blind_b_{VER}.json"
def run_summarizer():
    tok, model, dev = load_llm(SUMMARIZER_DIR)
    def render(sys, usr):
        msgs=[{"role":"system","content":sys},{"role":"user","content":usr}]
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                return tok.apply_chat_template([{"role":"user","content":sys+"\n\n"+usr}], tokenize=False, add_generation_prompt=True)
    def build_user(rec):
        key=(rec["session_id"], int(rec["turn_number"])); tr=turn_key.get(key, {})
        q=tr.get("user_query",""); uid=rec.get("user_id", tr.get("user_id"))
        prof=user_profile_str.get(str(uid),"") if uid is not None else ""
        tops=rec["predicted_track_ids"][:TOP_FOR_RESP]
        cand="\n".join(f"{i+1}. {name_by_id.get(t,'this track')} by {artist_by_id.get(t,'')}" for i,t in enumerate(tops))
        rat=reason_key.get(key,"")
        return (f"User request: {q}\nUser profile: {prof or '(none - treat as a new listener, do not fabricate history)'}\n"
                f"Candidate tracks (1 = best fit):\n{cand}\nAnalyst notes: {rat}\n\nWrite the reply now.")
    def fallback(rec):
        tops=rec["predicted_track_ids"][:TOP_FOR_RESP]
        nm,ar=name_by_id.get(tops[0],"this track"), artist_by_id.get(tops[0],"")
        tail=f" by {ar}" if ar else ""
        return f'"{nm}"{tail} lines up closest with what you described. Want me to lean toward a particular mood or tempo?'
    preds=[]; t0=time.time()
    for s in range(0, len(recs), SUM_BATCH):
        chunk=recs[s:s+SUM_BATCH]; texts=[render(SUM_SYS, build_user(r)) for r in chunk]
        torch.manual_seed(SEED)
        enc=tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
        with torch.no_grad():
            o=model.generate(**enc, max_new_tokens=SUM_MAX_NEW, do_sample=True, temperature=SUM_TEMP,
                             top_p=SUM_TOP_P, pad_token_id=tok.pad_token_id)
        gen=tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for r,a in zip(chunk, gen):
            resp=clean_resp(a)
            if (not resp) or ("<think>" in resp.lower()) or resp.lower().startswith(_STOCK):
                resp=fallback(r)
            key=(r["session_id"], int(r["turn_number"])); tr=turn_key.get(key, {})
            preds.append({"session_id":r["session_id"], "user_id":tr.get("user_id", r.get("user_id")),
                          "turn_number":int(r["turn_number"]),
                          "predicted_track_ids":r["predicted_track_ids"][:TOPK], "predicted_response":resp})
        log.info("summarized %d/%d (%.0fs)", min(s+SUM_BATCH,len(recs)), len(recs), time.time()-t0)
    json.dump(preds, open(PRED_PATH,"w"), ensure_ascii=False, indent=2)
    log.info("wrote %s (%d rows)", PRED_PATH.name, len(preds))
    keep_model = (tok, model, dev) if JUDGE == "proxy" else None
    if keep_model is None:
        del model; import gc; gc.collect(); torch.cuda.empty_cache()
    return preds, keep_model

preds, judge_model = run_summarizer()

# ─────────────────────────── STAGE 4: prelim composite ───────────────────────────
def distinct2(resps):
    seen, grams = set(), 0
    for r in resps:
        toks=(r or "").lower().split()
        for i in range(len(toks)-1): seen.add((toks[i], toks[i+1])); grams+=1
    return (len(seen)/grams) if grams else 0.0

all_rec=[t for p in preds for t in p["predicted_track_ids"]]
catdiv=len(set(all_rec))/CATALOG_SIZE if CATALOG_SIZE else 0.0
lexdiv=distinct2([p["predicted_response"] for p in preds])
judge_raw=judge_norm=None; judge_source="none"
if JUDGE=="proxy" and judge_model is not None and preds:
    tok, model, dev = judge_model
    random.seed(SEED)
    sample=random.sample([p["predicted_response"] for p in preds], min(JUDGE_SAMPLE, len(preds)))
    JSYS=("You are a strict evaluator of music-recommendation replies. Rate the reply 1-5 on Personalization "
          "and Explanation Quality combined (1=generic/unhelpful, 5=specific, well-justified, natural). Output ONLY the integer.")
    def render(sys,usr):
        msgs=[{"role":"system","content":sys},{"role":"user","content":usr}]
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    scores=[]
    for s in range(0, len(sample), SUM_BATCH):
        batch=sample[s:s+SUM_BATCH]; texts=[render(JSYS, f"Reply:\n{r}\n\nScore (1-5):") for r in batch]
        enc=tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
        with torch.no_grad():
            o=model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        for g in tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
            ds="".join(ch for ch in g if ch.isdigit())
            if ds: scores.append(max(1, min(5, int(ds[0]))))
    if scores:
        judge_raw=float(np.mean(scores)); judge_norm=(judge_raw-1)/4; judge_source=f"proxy:{SUMMARIZER_DIR.name}"
    del model; import gc; gc.collect(); torch.cuda.empty_cache()

measurable=0.10*catdiv+0.10*lexdiv
composite_proxy=(measurable+0.30*judge_norm) if judge_norm is not None else None
out={"split":"blind_b","n":len(preds),"total_catalog":CATALOG_SIZE,"ndcg@20":None,
     "catalog_diversity":catdiv,"lexical_diversity":lexdiv,"judge_raw":judge_raw,"judge_norm":judge_norm,
     "judge_source":judge_source,"composite_partial_measurable":measurable,"composite_proxy":composite_proxy,
     "note":"Blind B has no GT -> nDCG is leaderboard-only; judge is LOCAL proxy, not official Gemini."}
json.dump(out, open(PROCESSED_DIR / f"prelim_composite_blind_b_{VER}.json","w"), indent=2)
print(f"\n=== v11 Blind B PRELIM ===")
print(f"CatDiv={catdiv:.4f}  LexDiv={lexdiv:.4f}  proxy judge raw={judge_raw} norm={judge_norm}")
print(f"-> {PRED_PATH.name}  ({len(preds)} rows)  [rename/zip to prediction.json for submission]")
log.info("v11 done.")
