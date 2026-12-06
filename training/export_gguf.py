"""Merge the fine-tuned weights into one model, convert it to GGUF (the format
Ollama runs on a CPU) and optionally upload it to the Hugging Face Hub so the
Docker image can download it.

    # after SFT only
    python training/export_gguf.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter training/outputs/sft
    # after DPO (already merged)
    python training/export_gguf.py --merged training/outputs/dpo/merged
    # add --hf-repo <your-hf-user>/cora-qwen2.5-1.5b-GGUF  (needs HF_TOKEN) to upload

Then put  hf.co/<your-hf-user>/cora-qwen2.5-1.5b-GGUF:Q8_0  in models/MODEL and rebuild the image.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_CPP = ROOT / "training/outputs/llama.cpp"


def merge(model: str, adapter: str, out: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(model).save_pretrained(out)  # original tokenizer + chat template
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter dir (SFT)")
    ap.add_argument("--merged", help="Already merged model dir (DPO output)")
    ap.add_argument("--name", default="cora-qwen2.5-1.5b")
    ap.add_argument("--outtype", default="q8_0", choices=["q8_0", "f16", "bf16"])
    ap.add_argument("--hf-repo", help="e.g. yourname/cora-qwen2.5-1.5b-GGUF")
    args = ap.parse_args()

    out_dir = ROOT / "training/outputs"
    if args.merged:
        merged = Path(args.merged)
    elif args.adapter:
        merged = merge(args.model, args.adapter, out_dir / "merged")
    else:
        sys.exit("give --adapter or --merged")

    if not LLAMA_CPP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(LLAMA_CPP)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"], check=True)
    gguf = out_dir / f"{args.name}-{args.outtype.upper()}.gguf"
    subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(merged),
                    "--outfile", str(gguf), "--outtype", args.outtype], check=True)
    print("wrote", gguf, f"({gguf.stat().st_size / 1e9:.2f} GB)")

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.create_repo(args.hf_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=str(gguf), path_in_repo=gguf.name, repo_id=args.hf_repo)
        print(f"uploaded. Put this line in models/MODEL:\n  hf.co/{args.hf_repo}:{args.outtype.upper()}")


if __name__ == "__main__":
    main()
