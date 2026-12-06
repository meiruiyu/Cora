"""Optional second stage: Direct Preference Optimization (DPO).

Starts from the SFT model and teaches it to prefer policy-following replies
over rule-breaking ones (pairs from build_dpo.py). The SFT adapter is merged
into the base weights first, so the DPO reference model is the SFT model.

    python training/train_dpo.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --sft training/outputs/sft --out training/outputs/dpo
Outputs: <out>/ (DPO LoRA adapter) and <out>/merged (full merged model for export).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--sft", default=str(ROOT / "training/outputs/sft"))
    ap.add_argument("--data", default=str(ROOT / "training/data/dpo_train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "training/outputs/dpo"))
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    random.Random(0).shuffle(rows)
    if args.max_samples:
        rows = rows[: args.max_samples]
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows])

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    fp16 = cuda and not bf16
    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, args.sft).merge_and_unload()  # SFT model = DPO reference

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = DPOConfig(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr, beta=args.beta,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len, max_prompt_length=args.max_len - 512, truncation_mode="keep_end",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=fp16, logging_steps=5, save_strategy="no", report_to="none",
        lr_scheduler_type="cosine", warmup_ratio=0.1,
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    Path(args.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(Path(args.out) / "merged")
    tok.save_pretrained(Path(args.out) / "merged")
    print("saved DPO adapter and merged model to", args.out)


if __name__ == "__main__":
    main()
