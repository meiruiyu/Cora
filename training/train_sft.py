"""Supervised fine-tuning (SFT) of Qwen2.5-Instruct with LoRA.

The model learns to act like the agents in successful store conversations:
when to ask for identity, which lookup to make, how to phrase a confirmation,
and when to act. Only Cora's own messages are trained on (loss masking);
customer messages and tool results are context.

Run on a GPU (e.g. Colab T4, ~40 min for 1 epoch on Qwen2.5-1.5B):
    python training/train_sft.py --model Qwen/Qwen2.5-1.5B-Instruct --out training/outputs/sft
"""

from __future__ import annotations

import argparse
import math
import json
import random
from pathlib import Path

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

ROOT = Path(__file__).resolve().parent.parent
IGNORE = -100


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, messages: list[dict], max_len: int) -> dict:
    """Tokenize a conversation; labels are -100 except on assistant messages."""
    full = tok.apply_chat_template(messages, tokenize=False)
    spans = []  # character spans of each assistant message (content + end-of-turn token)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(messages[: i + 1], tokenize=False)
        assert full.startswith(upto) and upto.startswith(before), "chat template is not append-only"
        spans.append((len(before), len(upto)))
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_len)
    labels = [IGNORE] * len(enc["input_ids"])
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a and b <= e and b > a for s, e in spans):
            labels[t] = enc["input_ids"][t]
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


def windows(tok, messages: list[dict], max_len: int) -> list[list[dict]]:
    """Split a long conversation into pieces that each fit in `max_len` tokens.

    Every piece keeps the system prompt (policy + tools, ~3.8k tokens) and then a run of
    consecutive (customer, Cora) exchanges; each of Cora's messages is trained on in exactly
    one piece. This matches what Cora sees when serving: the agent keeps the system prompt and
    only the most recent part of a long conversation (cora/agent.py, MAX_HISTORY_CHARS).
    """
    system, rest = messages[0], messages[1:]
    units, cur = [], []  # unit = the customer/tool messages before one Cora message, plus that message
    for m in rest:
        cur.append(m)
        if m["role"] == "assistant":
            units.append(cur)
            cur = []
    def n_tokens(msgs):  # tokenize the rendered text: works on transformers 4.x and 5.x alike
        return len(tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"])
    out, piece = [], []
    for u in units:
        if piece and n_tokens([system] + piece + u) > max_len:
            out.append([system] + piece)
            piece = []
        piece += u
    if piece:
        out.append([system] + piece)
    return out


class MaskedLossTrainer(Trainer):
    """Computes logits only where there is a target token.

    A full-vocabulary logits tensor for an 8k-token conversation is ~5 GB in
    fp32 (Qwen's vocabulary has 152k entries) and does not fit on a T4 next to
    its gradient. Since the loss only covers Cora's own messages, we ask the
    model for the logits at those positions only (`logits_to_keep` indices).
    Batch size is 1, so no padding and no attention mask is needed.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        targets = labels[:, 1:]
        keep = (targets[0] != IGNORE).nonzero(as_tuple=True)[0]  # position t predicts token t+1
        # With batch 1 there is no padding, so leave the mask out: attention then runs as a plain
        # causal kernel that never stores the full (heads x tokens x tokens) score matrix.
        # Passing an all-ones mask makes PyTorch fall back to that matrix (~2.3 GB at 7k tokens).
        mask = inputs["attention_mask"]
        out = model(input_ids=inputs["input_ids"], attention_mask=None if bool(mask.all()) else mask,
                    logits_to_keep=keep)
        logits = out.logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, targets[0, keep])
        return (loss, out) if return_outputs else loss


def use_memory_efficient_attention(dtype) -> None:
    """Make attention run without storing the (heads x tokens x tokens) score matrix.

    Qwen2.5 shares each key/value head across 6 query heads (GQA). With no attention mask,
    transformers asks PyTorch for its GQA mode, which only the FlashAttention kernel (A100/H100)
    and the plain "math" kernel support. A T4 has no FlashAttention, so PyTorch silently used the
    math kernel and stored the full score matrix (3 GiB for an 8k-token conversation). Expanding
    the key/value heads ourselves lets the memory-efficient kernel run on a T4 instead.
    """
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda attention_mask, key: False
    if not torch.cuda.is_available():
        return
    q = torch.randn(1, 12, 256, 128, device="cuda", dtype=dtype, requires_grad=True)
    try:  # forbid the math kernel, but only if the memory-efficient one really works here
        torch.backends.cuda.enable_math_sdp(False)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        print("attention: memory-efficient kernel")
    except RuntimeError as e:
        torch.backends.cuda.enable_math_sdp(True)
        print(f"warning: memory-efficient attention not available ({e}); try --max-len 6144")


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default=str(ROOT / "training/data/sft_train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "training/data/sft_val.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "training/outputs/sft"))
    ap.add_argument("--max-len", type=int, default=5120,
                    help="tokens per training piece; long conversations are split into pieces")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_rows = load_jsonl(Path(args.train))
    random.shuffle(train_rows)
    if args.max_samples:
        train_rows = train_rows[: args.max_samples]
    val_rows = load_jsonl(Path(args.val))[:10] if Path(args.val).exists() else []  # 10 keeps the end-of-run check short
    def build(rows):  # drop conversations whose assistant turns were all cut off by max_len
        pieces = [w for r in rows for w in windows(tok, r["messages"], args.max_len)]
        enc = [encode(tok, w, args.max_len) for w in pieces]
        return ListDataset([e for e in enc if any(l != IGNORE for l in e["labels"])])

    train_ds = build(train_rows)
    val_ds = build(val_rows) if val_rows else None
    n_tok = sum(len(x["input_ids"]) for x in train_ds.rows)
    n_lab = sum(sum(l != IGNORE for l in x["labels"]) for x in train_ds.rows)
    print(f"train conversations={len(train_rows)} pieces={len(train_ds)} (max {args.max_len} tokens each) "
          f"tokens={n_tok:,} trained-on tokens={n_lab:,}")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    fp16 = cuda and not bf16
    dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    use_memory_efficient_attention(dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype,
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    for p in model.parameters():  # keep trainable LoRA weights in fp32 for stable fp16 training
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,  # batch 1 is assumed by MaskedLossTrainer
        gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_steps=max(1, math.ceil(len(train_ds) / args.grad_accum * args.epochs * 0.05)),
        logging_steps=5, save_strategy="no",
        prediction_loss_only=True,
        eval_strategy="epoch" if val_ds else "no", bf16=bf16, fp16=fp16, report_to="none",
        gradient_checkpointing=False, remove_unused_columns=False, seed=args.seed,
    )
    trainer = MaskedLossTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=IGNORE))
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    logs = [h for h in trainer.state.log_history]
    Path(args.out, "train_log.json").write_text(json.dumps(logs, indent=1))
    print("saved LoRA adapter to", args.out)


if __name__ == "__main__":
    main()
