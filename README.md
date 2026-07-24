# RecSys Challenge 2026 - Music-CRS

Code and results for my entry to the ACM RecSys Challenge 2026 Music-CRS track
(conversational music recommendation). CodaBench account `swlee9087`. Solo entry.

Final Blind B score: composite 0.3542 (nDCG@20 0.1395, catalog diversity 0.0305,
lexical diversity 0.7135, LLM-judge 3.80). Rank 13/17 in the academic track,
33rd overall.

Challenge: https://www.recsyschallenge.com/2026/
Task and data: https://nlp4musa.github.io/music-crs-challenge/

## System

Frozen, inference-only, seed 42. No weights are trained in the submitted pipeline.

Retrieval combines three channels with Reciprocal Rank Fusion (k=60):

- BM25 over the dialogue against per-track text (id, name, artist, album, tags,
  release date). Vectorised sparse-matmul implementation; IDF matches
  `rank_bm25.BM25Okapi` exactly (score diff 0.00e+00, identical top-20), about
  89x faster than the loop version.
- Dense retrieval with a frozen Qwen3-Embedding-4B over the same per-track text
  (d=1024).
- Listening-history centroid, weight 0.15, dropped on cold-start sessions.

Response generation: Qwen3-32B writes a rationale over the top-3 candidates,
phi-4 rewrites it into the final response. Prompts require grounding in the
top-3, hedging, and no filler or emoji.

Retrieval always runs over the full `all_tracks` catalogue (54,476 items), with
no subsetting at any stage.

## Layout

```
src/          pipeline scripts (Blind B end-to-end, input builder, fine-tuning)
analysis/     standalone probes behind the reported measurements
notebooks/    development pipeline, versioned
results/      metric outputs, submission scores, both leaderboards
logs/         raw stdout for the runs the reported numbers come from
```

### src/

| File | Role |
|---|---|
| `build_blind_b_v7.py` | Builds Blind B inputs, one row per session (deepest turn), which is the only turn with held-out ground truth. |
| `crs_blind_b_v8.py` | Blind B attempt 1, z-score fusion. Composite 0.30. |
| `crs_blind_b_v9.py` | Blind B attempt 2, adds MMR diversification. Composite 0.27. |
| `crs_blind_b_v10.py` | Final submission. v8 retrieval with RRF replacing the z-score blend. Composite 0.3542. |
| `crs_blind_b_v11.py` | Qwen3-Reranker-4B cross-encoder over the RRF top-100. Written but never scored; Blind B allowed three submissions and v8/v9/v10 used them. |
| `finetune_full_v7.py` | Full fine-tune of the dense embedder (FSDP). Not used in the submitted system. |
| `infer_v6_1_devset.py` | Dev-set inference for the v6 pipeline. |
| `check_models.py` | Checks that local checkpoints load. |

Each Blind B script runs retrieval, reasoner, summariser and preliminary metrics
in one process, freeing VRAM between stages.

### analysis/

| File | Produces |
|---|---|
| `check_turn_artifact.py` | nDCG@20 by turn depth, and all-turn macro vs deepest-turn-only. See `logs/turndepth_0724_2226.log`. |
| `probe_query_construction.py` | nDCG@20 for four query builders on the same metadata view. See `logs/probe_0724_2238.log`. |
| `eval_composite_2026-06-24.py` | Local reimplementation of the composite metric. |

## Results

### Retrieval signal ablation

`results/retrieval_eval_v6.csv`, 400 dev turns, all-turn macro,
Qwen3-Embedding-0.6B.

Single views: metadata text 0.0829, attributes 0.0364, lyrics 0.0228, CF 0.0064,
audio 0.0006. Every weighted-sum fusion (0.0731 or below) scores worse than
metadata alone. BM25 alone reaches 0.1181 and beats all of them.

### Turn depth

`logs/turndepth_0724_2226.log`, 8,000 dev turns, 1,000 per depth.

| Turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| v6 | 0.1140 | 0.0716 | 0.0545 | 0.0405 | 0.0431 | 0.0289 | 0.0345 | 0.0263 |
| v7 | 0.1692 | 0.1602 | 0.1194 | 0.0973 | 0.0837 | 0.0702 | 0.0679 | 0.0600 |

Both pipelines lose most of their retrieval quality as dialogues deepen (v6 by
4.3x, v7 by 2.8x). Blind evaluation scores only the deepest turn, so an all-turn
macro overstates blind performance by 1.97x for v6 (0.0517 vs 0.0263) and 1.73x
for v7 (0.1035 vs 0.0600).

### Query construction

`logs/probe_0724_2238.log`, 400 dev turns, same metadata view, four builders.

| Builder | nDCG@20 |
|---|---|
| full dialogue | 0.0908 |
| current request x3 plus one context turn | 0.0888 |
| last user turn plus current | 0.0846 |
| current request only | 0.0823 |
| BM25 reference | 0.1181 |

Rewriting the query around the pending request does not improve retrieval. All
four builders land within 0.082 to 0.091, and BM25 beats every one of them.

### Submissions

`results/submissions/` holds the scored Blind A submissions with the metrics the
server returned. `prediction_3rd.json` and `prediction_4th.json` are byte
identical (md5 `1f921517edc7816fd5ce12e23c55c601`) but received LLM-judge scores
of 1.70 and 1.50, a 0.015 composite difference from the evaluator alone.

`results/leaderboards/` holds both final boards (Blind A, 181 entries; Blind B,
42 entries).

## Running

This repository holds code and metrics, not the challenge data or model weights,
so it does not run end to end on its own. You need the TalkPlayData-Challenge
release from the organisers and the checkpoints listed above on local disk.

```bash
python -m venv ring && source ring/bin/activate
pip install -r requirements.txt
python src/build_blind_b_v7.py
python src/crs_blind_b_v10.py
```

Data and model paths are set at the top of each script. Secrets are read from an
external `.env` file and none are committed.

Hardware: 8x RTX A6000 (48 GB), 2x Xeon Gold 6258R, about 1.5 TiB RAM.
