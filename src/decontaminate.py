"""Filter training pairs that are too close to the 30-question eval set, and measure what is left.

    python src/decontaminate.py --threshold 0.85

Why this exists: the training pairs and the eval questions are drawn from the same 96-page
handbook, so the fine-tuned arm has necessarily seen the source pages. That is the point of
the experiment (can a fine-tune hold the corpus as well as retrieval can look it up?) and is
not itself leakage. What *would* invalidate the comparison is a training pair that restates an
eval question, which turns the eval into a memorisation check on the question rather than the fact.

So: drop near-duplicate QUESTIONS, keep same-page facts, and report both numbers rather than
quietly assuming the distinction is clean. The report is meant to be read by a sceptic.

Writes data/qa_clean.jsonl and results/contamination_report.json.
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Input is the QUALITY-FILTERED set, not qa_raw.jsonl. Reading the raw file here silently
# discards filter_quality.py's work: the stub, circular and near-duplicate pairs it found are
# still written to qa_clean.jsonl and go on to train the adapter, while quality_report.json
# reports cuts that never happened. Keep these two stages chained.
RAW = ROOT / "data" / "qa_filtered.jsonl"
EVAL = ROOT / "data" / "eval_questions.jsonl"
OUT = ROOT / "data" / "qa_clean.jsonl"
REPORT = ROOT / "results" / "contamination_report.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # same encoder the RAG arm retrieves with


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    vecs = SentenceTransformer(MODEL).encode(texts, normalize_embeddings=True, batch_size=64,
                                             show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def rel(path: pathlib.Path) -> str:
    """Display path. A --out given as a relative path is not under ROOT, so relative_to()
    raises - which crashed the run AFTER both files were already written."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    # v2 runs the same stages over its own files; defaults keep the v1 invocation unchanged.
    ap.add_argument("--in", dest="inp", default=str(RAW), help="QUALITY-FILTERED pairs, not qa_raw - keep the stages chained")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="drop a training question whose cosine similarity to any eval question is above this")
    args = ap.parse_args()

    raw_path = pathlib.Path(args.inp)
    train = [json.loads(l) for l in raw_path.open() if l.strip()]
    evals = [json.loads(l) for l in EVAL.open() if l.strip()]
    if not train:
        raise SystemExit(f"{raw_path} is empty - run generate_qa.py first")

    tv, ev = embed([t["question"] for t in train]), embed([e["question"] for e in evals])
    sim = tv @ ev.T                       # both normalised, so this is cosine similarity
    best = sim.max(axis=1)
    nearest = sim.argmax(axis=1)

    gold_pages = {p for e in evals for p in e.get("gold_pages", [])}
    kept, dropped = [], []
    for row, score, j in zip(train, best, nearest):
        row = {**row, "max_eval_similarity": round(float(score), 4), "nearest_eval_id": evals[j]["id"]}
        (dropped if score > args.threshold else kept).append(row)

    out_path, report_path = pathlib.Path(args.out), pathlib.Path(args.report)
    with out_path.open("w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    on_gold = sum(1 for r in kept if r["page"] in gold_pages)
    report = {
        "threshold": args.threshold,
        "encoder": MODEL,
        "pairs_generated": len(train),
        "pairs_dropped_as_near_duplicate": len(dropped),
        "pairs_kept": len(kept),
        "similarity_percentiles_kept": {
            f"p{p}": round(float(np.percentile([r["max_eval_similarity"] for r in kept], p)), 4)
            for p in (50, 90, 99)
        } if kept else {},
        "max_similarity_kept": round(float(max((r["max_eval_similarity"] for r in kept), default=0)), 4),
        "kept_pairs_on_an_eval_gold_page": on_gold,
        "kept_pairs_on_an_eval_gold_page_note": (
            "Kept deliberately. The eval asks about facts on these pages, and a fine-tune that never "
            "saw them could not answer closed-book at all, which would make arm B meaningless. "
            "Question-level duplicates are what was removed."
        ),
        "eval_gold_pages": sorted(gold_pages),
        "dropped_examples": [
            {"question": r["question"], "nearest_eval_id": r["nearest_eval_id"],
             "similarity": r["max_eval_similarity"]}
            for r in sorted(dropped, key=lambda r: -r["max_eval_similarity"])[:15]
        ],
    }
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))

    print(f"generated {len(train)}  dropped {len(dropped)}  kept {len(kept)}")
    print(f"max similarity among kept pairs: {report['max_similarity_kept']}")
    print(f"kept pairs sitting on an eval gold page: {on_gold} (kept on purpose, see report)")
    print(f"-> {rel(out_path)} and {rel(report_path)}")


if __name__ == "__main__":
    main()
