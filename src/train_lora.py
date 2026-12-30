"""QLoRA fine-tune of Llama 3 8B Instruct on the handbook pairs, on this Mac. No Colab, no HF gate.

    python src/train_lora.py                  # ~3 epochs, sized from the dataset
    python src/train_lora.py --epochs 2 --dry-run

bitsandbytes' 4-bit NF4 kernels are CUDA-only, so the usual peft/bitsandbytes QLoRA recipe
cannot run on Apple Silicon. MLX does the same thing natively: LoRA adapters over a 4-bit
quantised base, on Metal. mlx_lm calls this "LoRA or QLoRA finetuning" in its own CLI.

The base is mlx-community/Meta-Llama-3-8B-Instruct-4bit, an ungated mirror, so no Meta licence
acceptance and no HF token are needed. eval_arms.py loads these same weights for every arm, so
the only difference between arm A and arm B is this adapter.

Writes adapter/ and results/train_summary.json.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "mlx"
ADAPTER = ROOT / "adapter"
SUMMARY = ROOT / "results" / "train_summary.json"
sys.path.insert(0, str(ROOT / "src"))
from eval_arms import BASE_MODEL as BASE   # noqa: E402  single source of truth for the weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=4)
    # 1e-5 is mlx_lm's own default. The first run of this script used 1e-4 while also adapting
    # every layer, and diverged: validation loss went 3.195 at iter 1 -> 7.086 at iter 133, i.e.
    # the adapter made the model markedly worse than the base it started from, and train loss
    # spiked to 14.9 before plateauing near 6.5. Raising the layer count and the learning rate
    # together is what did it; all layers is fine at this rate.
    # See results/diverged_run_lr1e-4/train.log.
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--num-layers", type=int, default=-1,
                    help="-1 adapts every layer; the default 16 underfits factual recall, "
                         "which is exactly what arm B is being asked to do")
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    # v1's adapter and dataset are what every committed v1 number was measured on. v2 writes
    # beside them, not over them, so the two runs stay independently re-evaluable.
    ap.add_argument("--data", default=str(DATA), help="directory holding train.jsonl and valid.jsonl")
    ap.add_argument("--adapter-path", default=str(ADAPTER))
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--log", default=str(ROOT / "results" / "train.log"))
    args = ap.parse_args()

    adapter_dir = pathlib.Path(args.adapter_path)
    summary_path = pathlib.Path(args.summary)

    train_file = pathlib.Path(args.data) / "train.jsonl"
    if not train_file.exists():
        raise SystemExit(f"{train_file} missing - run src/build_dataset.py first")
    n_train = sum(1 for l in train_file.open() if l.strip())
    steps_per_epoch = max(1, n_train // args.batch_size)
    iters = int(steps_per_epoch * args.epochs)

    cmd = [sys.executable, "-m", "mlx_lm", "lora",
           "--model", args.base, "--train", "--data", str(args.data),
           "--fine-tune-type", "lora", "--num-layers", str(args.num_layers),
           "--batch-size", str(args.batch_size), "--iters", str(iters),
           "--learning-rate", str(args.learning_rate),
           "--max-seq-length", str(args.max_seq_length),
           "--adapter-path", str(adapter_dir),
           # Validate every 50 steps, not once an epoch. At one eval per epoch the first run's
           # divergence was invisible for 25 minutes; at 50 it surfaces in about three.
           "--steps-per-report", "10", "--steps-per-eval", str(min(50, steps_per_epoch)),
           "--val-batches", "-1", "--save-every", str(steps_per_epoch),
           "--grad-checkpoint",
           # Loss on the assistant turn only. Without it the loss is dominated by the fixed
           # instruction block, identical in every example, which teaches the model nothing.
           "--mask-prompt",
           "--seed", str(args.seed)]

    print(f"{n_train} training pairs, batch {args.batch_size} -> {steps_per_epoch} steps/epoch "
          f"x {args.epochs} = {iters} iters")
    print(" ".join(cmd))
    if args.dry_run:
        return

    adapter_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
    minutes = (time.perf_counter() - started) / 60
    if proc.wait() != 0:
        raise SystemExit(f"mlx_lm lora exited {proc.returncode}; see {log_path}")

    # mlx_lm prints validation loss as "Iter N: Val loss X.XXX, ..." - keep the curve, not just the end.
    text = log_path.read_text()
    val = [{"iter": int(i), "val_loss": float(v)}
           for i, v in re.findall(r"Iter (\d+): Val loss ([\d.]+)", text)]
    summary_path.parent.mkdir(exist_ok=True)
    summary_path.write_text(json.dumps({
        "base": args.base, "method": "LoRA over a 4-bit quantised base (QLoRA), MLX on Apple Silicon",
        "train_pairs": n_train, "epochs": args.epochs, "iters": iters,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "num_layers": args.num_layers, "mask_prompt": True, "seed": args.seed,
        "data": args.data, "adapter_path": args.adapter_path,
        "wall_clock_minutes": round(minutes, 1), "val_loss_curve": val,
    }, indent=2))
    print(f"\nadapter -> {adapter_dir.relative_to(ROOT)}/   summary -> {summary_path.relative_to(ROOT)}")
    print(f"trained in {minutes:.1f} min; val loss {val[0]['val_loss'] if val else '?'} -> "
          f"{val[-1]['val_loss'] if val else '?'}")


if __name__ == "__main__":
    main()
