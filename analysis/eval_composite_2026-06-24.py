#!/usr/bin/env python
"""
eval_composite_2026-06-24.py - RS2026 Music-CRS local evaluator (dev split).

Computes the SAME metrics as the official repo (nlp4musa/music-crs-evaluator) and adds the weighted
composite, then APPENDS one richly-annotated row to a CSV under /home/siwon/apps/RS2026_challenge/.

Metric parity with the official evaluator (verified against evaluate_devset.py + readme):
  - nDCG@{1,10,20} : DCG@k = sum_i (2^rel_i - 1)/log2(i+1), rel binary; macro-avg over sessions
                     within each turn, then mean over turns.  (Identical to official.)
  - catalog_diversity : |unique recommended tracks| / total_catalog_size,
                        total_catalog_size = len(Track-Metadata, split="all_tracks").
  - lexical_diversity : Distinct-2 = unique whitespace-bigrams / total bigrams, pooled across responses.
  - composite = 0.50*nDCG@20 + 0.10*CatDiv + 0.10*LexDiv + 0.30*LLMJudge_norm,  LLMJudge_norm=(raw-1)/4.

If the official repo is importable (--evaluator-repo PATH or already on sys.path), this script imports
its metric functions so numbers match EXACTLY; otherwise it uses the faithful in-file port below.

LLM-Judge: the official judge is Gemini 2.5 Pro with an UNPUBLISHED prompt -> not reproducible locally.
  --judge none   (default) : composite_full left blank; composite_partial (the measurable 0.70) is reported.
  --judge proxy  : a LOCAL model (default phi-4) scores Personalization+Explanation on a transparent
                   rubric (1-5). Clearly a PROXY, not the official score.

Reads:
  predictions : /data/siwon/datasets/RS2026_challenge/processed/exp/inference/devset/<tid>.json
  meta        : same dir, <tid>.meta.json  (written by infer_v6_1_devset.py; optional)
  ground truth: processed/ground_truth_dev_v6.json  (NB02; or --gt PATH to the official exp/.../devset.json)
Writes / appends:
  /home/siwon/apps/RS2026_challenge/eval_composite_log.csv   (one row per run; header written once)
  processed/exp/scores/devset/<tid>.json                     (per-run metric dump, like the official repo)

Run:
  python eval_composite_2026-06-24.py --tid dev_v6_1_phi4
  python eval_composite_2026-06-24.py --tid dev_v6_1_phi4 --judge proxy --judge-model /data/siwon/models/phi-4
"""
import os, sys, json, math, argparse, logging
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd

APP_DIR       = Path("/home/siwon/apps/RS2026_challenge")
PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
INFER_DIR     = PROCESSED_DIR / "exp" / "inference" / "devset"
SCORES_DIR    = PROCESSED_DIR / "exp" / "scores" / "devset"
LOGS_DIR      = APP_DIR / "logs"
CSV_PATH      = APP_DIR / "eval_composite_log.csv"
for d in (SCORES_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

W_NDCG, W_CATDIV, W_LEXDIV, W_JUDGE = 0.50, 0.10, 0.10, 0.30

ap = argparse.ArgumentParser()
ap.add_argument("--tid", required=True, help="prediction id (file <tid>.json under exp/inference/devset/)")
ap.add_argument("--gt", default=str(PROCESSED_DIR / "ground_truth_dev_v6.json"),
                help="ground-truth json (NB02 default, or the official exp/ground_truth/devset.json)")
ap.add_argument("--evaluator-repo", default="", help="path to a cloned music-crs-evaluator (to import its exact metrics)")
ap.add_argument("--catalog-size", type=int, default=0, help="override total catalog size (else from catalog_v6.parquet)")
ap.add_argument("--judge", choices=["none", "proxy"], default="none")
ap.add_argument("--judge-model", default="/data/siwon/models/phi-4")
ap.add_argument("--judge-sample", type=int, default=120, help="responses to proxy-judge (sampled)")
args = ap.parse_args()

_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(LOGS_DIR / f"eval_{_ts}.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("eval")

# ── metric implementations: prefer the official repo's, else faithful port ──
OFFICIAL = None
def _try_import_official(repo):
    global OFFICIAL
    cand = [repo] if repo else []
    cand += [str(APP_DIR / "music-crs-evaluator"), str(Path.cwd()), str(Path.cwd() / "music-crs-evaluator")]
    for p in cand:
        if p and (Path(p) / "metrics").exists():
            sys.path.insert(0, p)
            try:
                from metrics import compute_recsys_metrics, compute_lexical_diversity, compute_catalog_diversity
                OFFICIAL = (compute_recsys_metrics, compute_lexical_diversity, compute_catalog_diversity)
                log.info("using OFFICIAL metric functions from %s", p); return
            except Exception as e:
                log.warning("found %s/metrics but import failed: %s", p, e)
    log.info("official evaluator not importable -> using faithful in-file port")
_try_import_official(args.evaluator_repo)

def port_recsys(pred_ids, gold_ids, ks=(1,10,20)):
    gold = set(gold_ids); out = {}
    for k in ks:
        dcg = sum((2**(1 if t in gold else 0) - 1) / math.log2(i+2) for i, t in enumerate(pred_ids[:k]))
        nrel = min(len(gold), k); idcg = sum(1/math.log2(i+2) for i in range(nrel))
        out[f"ndcg@{k}"] = 0.0 if idcg == 0 else dcg/idcg
    return out

def port_catalog_diversity(all_recommended, total):
    return (len(set(all_recommended)) / total) if total else 0.0

def port_lexical_diversity(responses):
    ng, tot = set(), 0
    for r in responses:
        t = (r or "").split()
        for i in range(len(t)-1): ng.add((t[i], t[i+1])); tot += 1
    return (len(ng)/tot) if tot else 0.0

recsys_fn  = OFFICIAL[0] if OFFICIAL else port_recsys
lexdiv_fn  = OFFICIAL[1] if OFFICIAL else port_lexical_diversity
catdiv_fn  = OFFICIAL[2] if OFFICIAL else port_catalog_diversity

# ── load predictions, meta, ground truth ──
pred_path = INFER_DIR / f"{args.tid}.json"
preds = json.load(open(pred_path))
meta_path = INFER_DIR / f"{args.tid}.meta.json"
M = json.load(open(meta_path)) if meta_path.exists() else {}
gt = json.load(open(args.gt))
gt_key = {(g["session_id"], int(g["turn_number"])): g["ground_truth_track_id"] for g in gt}

# total catalog size (match official: len of all_tracks). Use catalog_v6 length as the local equivalent.
if args.catalog_size:
    total_catalog = args.catalog_size
else:
    cat_p = PROCESSED_DIR / "catalog_v6.parquet"
    total_catalog = len(pd.read_parquet(cat_p, columns=["track_id"])) if cat_p.exists() else \
                    int(json.load(open(PROCESSED_DIR / "preprocess_meta_v6.json"))["catalog_size"])
log.info("total_catalog_size=%d", total_catalog)

# ── per-turn retrieval metrics over the INTERSECTION (so subset runs are scorable) ──
rows, all_recommended, responses = [], [], []
scored = skipped = 0
for p in preds:
    key = (p["session_id"], int(p["turn_number"]))
    if key not in gt_key:
        skipped += 1; continue
    m = recsys_fn(p["predicted_track_ids"], [gt_key[key]], [1, 10, 20])
    rows.append({"turn_number": int(p["turn_number"]), **{k: float(v) for k, v in m.items()}})
    all_recommended.extend(p["predicted_track_ids"])
    if (p.get("predicted_response") or "").strip():
        responses.append(p["predicted_response"])
    scored += 1
assert scored, "no predictions matched ground truth - check tid / gt / session_id format"

dfr = pd.DataFrame(rows)
turnwise = dfr.groupby("turn_number").mean(numeric_only=True)
macro = turnwise.mean(axis=0).to_dict()                          # mean over turns of (mean over sessions)
ndcg1, ndcg10, ndcg20 = macro.get("ndcg@1",0.0), macro.get("ndcg@10",0.0), macro.get("ndcg@20",0.0)
catdiv = float(catdiv_fn(all_recommended, total_catalog))
lexdiv = float(lexdiv_fn(responses)) if responses else 0.0
log.info("scored=%d skipped=%d | nDCG@20=%.4f CatDiv=%.4f LexDiv=%.4f (responses=%d)",
         scored, skipped, ndcg20, catdiv, lexdiv, len(responses))

# ── optional PROXY judge (local model; NOT the official Gemini judge) ──
judge_raw = float("nan"); judge_norm = float("nan"); judge_source = "none"
if args.judge == "proxy" and responses:
    try:
        import torch, random
        from transformers import AutoTokenizer, AutoModelForCausalLM
        random.seed(0)
        sample = random.sample(responses, min(args.judge_sample, len(responses)))
        log.info("PROXY judge: %s on %d responses", args.judge_model, len(sample))
        jtok = AutoTokenizer.from_pretrained(args.judge_model, padding_side="left")
        if jtok.pad_token is None: jtok.pad_token = jtok.eos_token
        jmodel = AutoModelForCausalLM.from_pretrained(args.judge_model, torch_dtype=torch.bfloat16,
                                                      device_map="auto").eval()
        jdm = getattr(jmodel, "hf_device_map", None); jdev = next(iter(jdm.values())) if jdm else "cuda:0"
        jdev = f"cuda:{jdev}" if isinstance(jdev, int) else jdev
        JSYS = ("You are a strict evaluator of music-recommendation replies. Rate the reply 1-5 on "
                "Personalization and Explanation Quality combined (1=generic/unhelpful, 5=specific, "
                "well-justified, natural). Output ONLY the integer.")
        scores = []
        for s in range(0, len(sample), 8):
            batch = sample[s:s+8]
            texts = []
            for resp in batch:
                msgs = [{"role":"system","content":JSYS},{"role":"user","content":f"Reply:\n{resp}\n\nScore (1-5):"}]
                try: texts.append(jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                except TypeError: texts.append(jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = jtok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(jdev)
            with torch.no_grad():
                out = jmodel.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=jtok.pad_token_id)
            for g in jtok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
                d = "".join(ch for ch in g if ch.isdigit())
                if d: scores.append(max(1, min(5, int(d[0]))))
        if scores:
            judge_raw = float(np.mean(scores)); judge_norm = (judge_raw - 1) / 4
            judge_source = f"proxy:{Path(args.judge_model).name}"
        del jmodel; import gc; gc.collect(); torch.cuda.empty_cache()
        log.info("PROXY judge raw=%.3f norm=%.3f (n=%d)", judge_raw, judge_norm, len(scores))
    except Exception as e:
        log.warning("proxy judge failed (%s) -> judge=none", e)

composite_partial = W_NDCG*ndcg20 + W_CATDIV*catdiv + W_LEXDIV*lexdiv
composite_full = (composite_partial + W_JUDGE*judge_norm) if judge_source != "none" else float("nan")

# ── per-run score dump (mirrors official repo layout) ──
json.dump({"ndcg@1":ndcg1,"ndcg@10":ndcg10,"ndcg@20":ndcg20,"catalog_diversity":catdiv,
           "lexical_diversity":lexdiv,"total_catalog_size":total_catalog,
           "llm_judge_raw":judge_raw,"llm_judge_norm":judge_norm,"judge_source":judge_source,
           "composite_partial":composite_partial,"composite_full":composite_full,
           "scored":scored,"skipped":skipped},
          open(SCORES_DIR / f"{args.tid}.json","w"), indent=2)

# ── append the metadata-rich CSV row ──
mm = M.get("models", {})
pp = M.get("prompts", {})
row = {
    "eval_datetime": datetime.now().isoformat(timespec="seconds"),
    "rec_version": M.get("rec_version", ""),
    "tid": args.tid,
    "dataset_origin": M.get("dataset_origin", ""),
    "n_predictions": M.get("n_predictions", len(preds)),
    "n_scored": scored,
    "n_responses": len(responses),
    "retriever_models": mm.get("retriever", ""),
    "reasoner_model": mm.get("reasoner", ""),
    "summarizer_model": mm.get("summarizer", ""),
    "reasoner_prompt": pp.get("reasoner_sys", ""),
    "summarizer_prompt": pp.get("summarizer_sys", ""),
    "retrieval_weights": json.dumps(M.get("retrieval_weights", {})),
    "ndcg@1": round(ndcg1, 5), "ndcg@10": round(ndcg10, 5), "ndcg@20": round(ndcg20, 5),
    "catalog_diversity": round(catdiv, 5), "lexical_diversity": round(lexdiv, 5),
    "llm_judge_raw": (round(judge_raw, 4) if judge_raw == judge_raw else ""),
    "llm_judge_norm": (round(judge_norm, 4) if judge_norm == judge_norm else ""),
    "judge_source": judge_source,
    "composite_partial_070": round(composite_partial, 5),
    "composite_full": (round(composite_full, 5) if composite_full == composite_full else ""),
    "metrics_source": ("official_repo" if OFFICIAL else "in_file_port"),
}
cols = list(row.keys())
df_row = pd.DataFrame([row], columns=cols)
header = not CSV_PATH.exists()
df_row.to_csv(CSV_PATH, mode="a", header=header, index=False)
log.info("appended row -> %s", CSV_PATH)
print("\n=== RESULT (%s) ===" % args.tid)
print(f"nDCG@20={ndcg20:.4f}  CatDiv={catdiv:.4f}  LexDiv={lexdiv:.4f}  "
      f"judge={judge_source}  composite_partial(0.70)={composite_partial:.4f}"
      + (f"  composite_full={composite_full:.4f}" if composite_full == composite_full else ""))
print("CSV:", CSV_PATH)
