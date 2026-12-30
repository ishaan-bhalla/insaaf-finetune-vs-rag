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
REFUSALS = ROOT / "data" / "refusals.jsonl"
# mlx_lm's --data takes a DIRECTORY and insists on these two filenames.
MLX_DIR = ROOT / "data" / "mlx"
TRAIN = MLX_DIR / "train.jsonl"
VAL = MLX_DIR / "valid.jsonl"
STATS = ROOT / "results" / "dataset_stats.json"



def rel(path) -> str:
    """Display path; a relative --out-dir is not under ROOT, so relative_to() raises."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-pages", type=int, default=12, help="how many whole pages to hold out")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--clean", default=str(CLEAN), help="filtered+decontaminated pairs to build from")
    ap.add_argument("--refusals", nargs="?", const=str(REFUSALS), default=None,
                    help="mix in the out-of-scope refusals from make_refusals.py. Off by default so "
                         "the v1 dataset still rebuilds byte-identically. v1 trained 532 pairs that all "
                         "answer, and the adapter stopped declining anything at all (3/6 -> 0/6 "
                         "closed-book); these are the pairs that teach the behaviour back.")
    ap.add_argument("--out-dir", default=str(MLX_DIR),
                    help="where train.jsonl/valid.jsonl go. v1's dataset is the basis every v1 "
                         "number was measured on, so v2 writes to its own directory rather than "
                         "overwriting the files the committed v1 results were trained from.")
    ap.add_argument("--stats", default=str(STATS))
    ap.add_argument("--refusal-val-share", type=float, default=0.15,
                    help="fraction of refusals held out. They carry no page, so the page-based split "
                         "below cannot place them and would otherwise put every one in train, leaving "
                         "val loss blind to the one behaviour v2 exists to change.")
    args = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(args.clean).open() if l.strip()]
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

    n_refusals = n_refusal_train = 0
    refusal_counts: dict[str, int] = {}
    if args.refusals:
        refusals = [json.loads(l) for l in pathlib.Path(args.refusals).open() if l.strip()]
        if not refusals:
            raise SystemExit(f"{args.refusals} is empty - run make_refusals.py first")
        # Shuffled before splitting, otherwise the val slice is whichever category happens to sit
        # at the end of the file (off-domain trivia) rather than a sample of all four.
        rng.shuffle(refusals)
        cut = max(1, round(len(refusals) * args.refusal_val_share))
        for r in refusals[:cut]:
            val.append(record(r))
        for r in refusals[cut:]:
            train.append(record(r))
        n_refusals, n_refusal_train = len(refusals), len(refusals) - cut
        for r in refusals:
            refusal_counts[r.get("category", "?")] = refusal_counts.get(r.get("category", "?"), 0) + 1
        # Interleave rather than leaving 43 refusals in one block at the end of train.jsonl.
        # mlx_lm reads the file in order, so a tail-end block is seen only in the last steps of
        # each epoch, at whatever the learning rate has decayed to by then.
        rng.shuffle(train)

    out_dir = pathlib.Path(args.out_dir)
    train_path, val_path = out_dir / "train.jsonl", out_dir / "valid.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, data in ((train_path, train), (val_path, val)):
        with path.open("w") as f:
            for rec in data:
                f.write(json.dumps(rec) + "\n")

    stats = {"seed": args.seed, "train_pairs": len(train), "val_pairs": len(val),
             "train_pages": len(pages) - len(val_pages), "val_pages": sorted(val_pages),
             "split": "by page, so no page appears in both files",
             "prompt_source": "eval_arms.closed_book_prompt (imported, not copied)",
             "refusals": n_refusals, "refusal_categories": refusal_counts,
             "refusal_share_of_train": round(n_refusal_train / max(len(train), 1), 3)}
    stats_path = pathlib.Path(args.stats)
    stats_path.parent.mkdir(exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))
    if n_refusals:
        print(f"refusals {n_refusals} ({n_refusal_train} train / {n_refusals - n_refusal_train} val)"
              f" = {stats['refusal_share_of_train']:.1%} of train: {refusal_counts}")
    print(f"train {len(train)} pairs over {stats['train_pages']} pages")
    print(f"val   {len(val)} pairs over {len(val_pages)} pages: {sorted(val_pages)}")
    print(f"-> {rel(train_path)}, {rel(val_path)}, {rel(stats_path)}")


if __name__ == "__main__":
    main()
