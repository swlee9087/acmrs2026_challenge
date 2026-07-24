#!/usr/bin/env python
"""
finetune_full_v7.py - FULL fine-tune of Qwen3-Embedding-4B on train_pairs_v7.jsonl (FSDP, GPUs 0-5).

Companion to NB03a (which does LoRA on one card). This does a FULL-parameter fine-tune, sharded with
FSDP via torchrun across all 6 GPUs (4B + Adam optimizer states exceed one 47GB card -> sharding required).

Same data + loss + query instruction as NB03a, so NB03b can compare base vs LoRA vs full apples-to-apples.

Writes: /data/siwon/models/qwen4b_ft_full_v7/   (full model, ~8-16GB)

Run (ALL 6 GPUs):
    cd /home/siwon/apps/RS2026_challenge
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 torchrun --nproc_per_node=6 finetune_full_v7.py

Knobs (env): FT_EPOCHS=1  FT_BATCH=16  FT_LR=2e-5  FT_MAXLEN=256  VAL_FRAC=0.01
Note: per-device batch 16 x 6 = effective 96. Lower FT_BATCH if a card OOMs.
"""
import os, json, logging
from pathlib import Path
from datetime import datetime

PROCESSED_DIR = Path("/data/siwon/datasets/RS2026_challenge/processed")
MODELS_DIR    = Path("/data/siwon/models")
LOGS_DIR      = Path("/home/siwon/apps/RS2026_challenge/logs"); LOGS_DIR.mkdir(parents=True, exist_ok=True)
VER = "v7"
BASE_EMB = MODELS_DIR / "Qwen3-Embedding-4B"
OUT_DIR  = MODELS_DIR / f"qwen4b_ft_full_{VER}"      # full-FT artifact (named for NB03b)
EMB_DIM  = 1024
MAXLEN   = int(os.environ.get("FT_MAXLEN", "256"))
EPOCHS   = float(os.environ.get("FT_EPOCHS", "1"))
BATCH    = int(os.environ.get("FT_BATCH", "16"))
LR       = float(os.environ.get("FT_LR", "2e-5"))
VAL_FRAC = float(os.environ.get("VAL_FRAC", "0.01"))

# torchrun sets these; rank 0 logs/saves
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_MAIN    = LOCAL_RANK == 0

_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(level=logging.INFO if IS_MAIN else logging.WARNING,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(LOGS_DIR / f"ft_full_{VER}_{_ts}.log"),
                              logging.StreamHandler()])
log = logging.getLogger("ft_full")
if IS_MAIN: log.info("FULL FT | base=%s out=%s | world=%s", BASE_EMB, OUT_DIR, os.environ.get("WORLD_SIZE"))

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                    SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

QINSTR = ("Instruct: Given a multi-turn music conversation, retrieve tracks matching the user's stated "
          "and latent preferences\nQuery: ")

# data
rows = [json.loads(l) for l in open(PROCESSED_DIR / f"train_pairs_{VER}.jsonl", encoding="utf-8")]
ds = Dataset.from_dict({"anchor":[QINSTR + r["query"] for r in rows],
                        "positive":[r["positive"] for r in rows]})
ds = ds.train_test_split(test_size=VAL_FRAC, seed=42)
if IS_MAIN: log.info("train=%d val=%d", len(ds["train"]), len(ds["test"]))

# model (no device= ; FSDP/accelerate places shards. truncate_dim keeps 1024-d parity)
model = SentenceTransformer(str(BASE_EMB), truncate_dim=EMB_DIM,
                            model_kwargs={"torch_dtype": torch.bfloat16},
                            tokenizer_kwargs={"padding_side": "left"})
model.max_seq_length = MAXLEN
try: model.tokenizer.model_max_length = MAXLEN
except Exception: pass

loss = MultipleNegativesRankingLoss(model)

# FSDP full-shard config passed through TrainingArguments
fsdp_cfg = {
    "backward_prefetch": "backward_pre",
    "forward_prefetch": False,
    "use_orig_params": True,
    "sync_module_states": True,
}
args = SentenceTransformerTrainingArguments(
    output_dir=str(OUT_DIR / "_trainer"),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH,
    learning_rate=LR, warmup_ratio=0.1,
    bf16=True, fp16=False,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="steps", eval_steps=300,
    save_strategy="steps", save_steps=300, save_total_limit=1,
    logging_steps=50, logging_first_step=True,
    report_to=[],
    dataloader_num_workers=4,
    fsdp="full_shard auto_wrap",
    fsdp_config=fsdp_cfg,
    fsdp_transformer_layer_cls_to_wrap="Qwen3DecoderLayer",
)
trainer = SentenceTransformerTrainer(model=model, args=args,
                                     train_dataset=ds["train"], eval_dataset=ds["test"], loss=loss)
trainer.train()

# save full model on rank 0
if IS_MAIN:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_DIR))
    log.info("saved FULL model -> %s", OUT_DIR)
    print(f"\nFULL FT done -> {OUT_DIR}")
