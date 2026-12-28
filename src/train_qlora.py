"""QLoRA fine-tune of Llama 3 8B Instruct on the handbook Q&A pairs. Runs on a free Colab T4.

Why not locally: bitsandbytes' 4-bit NF4 kernels are CUDA-only, so true QLoRA does not run on
Apple Silicon. The M3 Pro does the generation, filtering and all four evaluation arms; only this
step needs the T4. The artefact that comes back is the adapter (~80 MB), not a full model.

On Colab (Runtime -> Change runtime type -> T4 GPU):

    !pip -q install "transformers>=4.44" "peft>=0.12" "trl>=0.9" "bitsandbytes>=0.43" "datasets>=2.20" accelerate
    !python train_qlora.py --train train.jsonl --val val.jsonl --out adapter/

Meta's own Llama-3 repo is gated and needs an accepted licence plus an HF token. Pass
--base NousResearch/Meta-Llama-3-8B-Instruct to use the ungated mirror of the same weights
if the gate is a blocker on the day.
"""
import argparse
import json
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--train", default="train.jsonl")
    ap.add_argument("--val", default="val.jsonl")
    ap.add_argument("--out", default="adapter")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)      # effective batch 16 on one T4
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",                       # the 'Q' in QLoRA
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,            # T4 is Turing: fp16, not bf16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=quant, device_map="auto")
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        # Attention and MLP projections both: attention-only adapters underfit factual recall,
        # which is the whole thing arm B is being asked to do.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    data = load_dataset("json", data_files={"train": args.train, "validation": args.val})
    print({k: len(v) for k, v in data.items()})

    trainer = SFTTrainer(
        model=model,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        peft_config=peft_config,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
            gradient_checkpointing=True, optim="paged_adamw_8bit", fp16=True,
            logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
            warmup_ratio=0.03, lr_scheduler_type="cosine", max_length=args.max_seq,
            # Train on the answer only. Without this the loss is dominated by the fixed instruction
            # block, which is identical in every example and teaches the model nothing.
            completion_only_loss=True,
            seed=args.seed, report_to="none",
        ),
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    history = [h for h in trainer.state.log_history if "eval_loss" in h]
    pathlib.Path(args.out, "train_summary.json").write_text(json.dumps({
        "base": args.base, "epochs": args.epochs, "lr": args.lr, "rank": args.rank,
        "effective_batch": args.batch * args.accum, "seed": args.seed,
        "train_pairs": len(data["train"]), "val_pairs": len(data["validation"]),
        "eval_loss_by_epoch": [{"epoch": h.get("epoch"), "eval_loss": h["eval_loss"]} for h in history],
    }, indent=2))
    print(f"adapter saved to {args.out}/")


if __name__ == "__main__":
    main()
