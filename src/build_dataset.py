"""Turn the filtered pairs into train/val files in the exact prompt format the eval uses.

    python src/build_dataset.py --val-pages 12

Two decisions here carry the experiment:

1. The training prompt is imported from eval_arms.closed_book_prompt, not retyped. If the
   fine-tune were trained on a different wrapper than the one arm B is scored with, arm B would
   lose on formatting rather than on knowledge, and the headline "fine-tuning lost to RAG" would
   be an artefact of this file. Importing it makes that drift impossible.

2. The split is by PAGE, never by pair. Ten pairs from page 40 all describe the same facts, so
   splitting at random puts near-copies of a val fact in train and makes val loss meaningless
   as a signal of anything but memorisation.

Writes data/mlx/train.jsonl and data/mlx/valid.jsonl ("messages" records, the chat format
mlx_lm reads directly; the directory layout and those two filenames are what --data expects).
"""
import argparse
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_arms import closed_book_prompt   # noqa: E402  - the single source of prompt truth

CLEAN = ROOT / "data" / "qa_clean.jsonl"
# mlx_lm's --data takes a DIRECTORY and insists on these two filenames.
MLX_DIR = ROOT / "data" / "mlx"
TRAIN = MLX_DIR / "train.jsonl"
VAL = MLX_DIR / "valid.jsonl"
STATS = ROOT / "results" / "dataset_stats.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-pages", type=int, default=12, help="how many whole pages to hold out")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rows = [json.loads(l) for l in CLEAN.open() if l.strip()]
    if not rows:
        raise SystemExit(f"{CLEAN} is empty - run decontaminate.py first")

    pages = sorted({r["page"] for r in rows})
    rng = random.Random(args.seed)
    val_pages = set(rng.sample(pages, min(args.val_pages, len(pages) // 4)))

    def record(r: dict) -> dict:
        return {"messages": [{"role": "user", "content": closed_book_prompt(r["question"])},
                             {"role": "assistant", "content": r["answer"]}],
                "page": r["page"]}

    train = [record(r) for r in rows if r["page"] not in val_pages]
    val = [record(r) for r in rows if r["page"] in val_pages]
    MLX_DIR.mkdir(parents=True, exist_ok=True)
    for path, data in ((TRAIN, train), (VAL, val)):
        with path.open("w") as f:
            for rec in data:
                f.write(json.dumps(rec) + "\n")

    stats = {"seed": args.seed, "train_pairs": len(train), "val_pairs": len(val),
             "train_pages": len(pages) - len(val_pages), "val_pages": sorted(val_pages),
             "split": "by page, so no page appears in both files",
             "prompt_source": "eval_arms.closed_book_prompt (imported, not copied)"}
    STATS.parent.mkdir(exist_ok=True)
    STATS.write_text(json.dumps(stats, indent=2))
    print(f"train {len(train)} pairs over {stats['train_pages']} pages")
    print(f"val   {len(val)} pairs over {len(val_pages)} pages: {sorted(val_pages)}")
    print(f"-> {TRAIN.relative_to(ROOT)}, {VAL.relative_to(ROOT)}, {STATS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
