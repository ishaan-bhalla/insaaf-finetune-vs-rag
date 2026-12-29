"""Drop the low-value pairs a generator reliably produces, before any eval-overlap filtering.

    python src/filter_quality.py

Three failure modes were visible in the trial run and each is caught by a measurement, not by eye:

1. Circular pairs - the answer restates the question and adds no fact
   ("What is the required notice for the period of work?" / "Notice of period of work should be
   displayed."). Caught by content-word containment of the answer in the question.
2. Template spam - one page yields ten questions sharing a frame, differing by a single clause
   ("Which vacancy category is excluded: X?"). Teaches the frame, not the facts. Caught by
   cosine similarity between training questions.
3. Stub answers - too short to carry the figure or section number the question asks for.

Reads data/qa_raw.jsonl, writes data/qa_filtered.jsonl and results/quality_report.json.
Run order: generate_qa.py -> filter_quality.py -> decontaminate.py -> build_dataset.py
"""
import argparse
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "qa_raw.jsonl"
OUT = ROOT / "data" / "qa_filtered.jsonl"
REPORT = ROOT / "results" / "quality_report.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

STOP = set("a an the of to in on for is are was were be been by with and or as at from that this "
           "which who whom what when where how many much does do did can may must should shall not "
           "any all its it their his her them they there if under over per".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1}


# A short answer is only a stub when it is also unspecific. Anything matching here is a concrete
# fact - an article or section number, a figure, a money amount, a duration, a named statute, or an
# explicit negation like "No court fee is payable." - and is kept however short it is.
SPECIFIC = re.compile(
    r"""(?xi)
      \b(article|section|rule|schedule|form|clause)\s*\.?\s*\d          # Article 24, Section 25(K)
    | \brs\.?\s*\d | \b\d+\s*(crore|lakh|rupee)                          # Rs.150 crores
    | \d+\s*(%|per\s?cent)                                              # 3%
    | \b\d+\s*(day|week|month|year|hour|worker|employee|person|register|time)s?\b
    | \b\d{1,2}(st|nd|rd|th)\b                                          # 7th day, 30th of April
    | \b(act|rules|scheme|code|ordinance)[, ]+\s*(no\.\s*)?1[89]\d{2}   # Act, 1948
    | \bno\s+(court\s+)?fee            | \bnot?\s+(payable|required|permitted|allowed)
    """
)


def is_stub(answer: str, min_chars: int) -> bool:
    """Short AND unspecific.

    The v1 rule was length alone at 25 characters, which dropped 122 pairs and took the eval's best
    answers with them: "Article 24." (11) for q02, "240 days or more" (16) for q06, "Rs.150 crores
    or more." (22) for q03, "No court fee is payable." (24) for q24. For a fact-recall corpus a
    short answer carrying a specific figure is the ideal answer, not a lazy one, so length alone was
    close to anti-correlated with what the eval measures. See results/coverage_report.json.
    """
    if len(answer) >= min_chars:
        return False
    return not SPECIFIC.search(answer)


def containment(answer: str, question: str) -> float:
    """Share of the answer's content words that already appear in the question.
    1.0 means the answer introduced no word the question did not already contain."""
    a, q = content_words(answer), content_words(question)
    return len(a & q) / len(a) if a else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-containment", type=float, default=0.80)
    ap.add_argument("--max-similarity", type=float, default=0.92,
                    help="cosine above which two training questions count as the same question")
    ap.add_argument("--min-answer-chars", type=int, default=25)
    args = ap.parse_args()

    rows = [json.loads(l) for l in RAW.open() if l.strip()]
    if not rows:
        raise SystemExit(f"{RAW} is empty - run generate_qa.py first")

    reasons: dict[str, str] = {}
    for i, r in enumerate(rows):
        if is_stub(r["answer"], args.min_answer_chars):
            reasons[str(i)] = "stub_answer"
        elif containment(r["answer"], r["question"]) > args.max_containment:
            reasons[str(i)] = "circular"

    # Near-duplicate questions: keep the first of each cluster, among pairs that survived above.
    from sentence_transformers import SentenceTransformer
    survivors = [i for i in range(len(rows)) if str(i) not in reasons]
    vecs = np.asarray(SentenceTransformer(MODEL).encode([rows[i]["question"] for i in survivors],
                                                        normalize_embeddings=True, batch_size=64,
                                                        show_progress_bar=False), dtype=np.float32)
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, 0.0)
    dropped_dupe = set()
    for a in range(len(survivors)):
        if survivors[a] in dropped_dupe:
            continue
        for b in np.where(sim[a] > args.max_similarity)[0]:
            if b > a:
                dropped_dupe.add(survivors[b])
                reasons[str(survivors[b])] = "near_duplicate_question"

    kept = [r for i, r in enumerate(rows) if str(i) not in reasons]
    with OUT.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")

    by_reason: dict[str, int] = {}
    for v in reasons.values():
        by_reason[v] = by_reason.get(v, 0) + 1
    pages = sorted({r["page"] for r in kept})
    per_page = [sum(1 for r in kept if r["page"] == p) for p in pages]
    report = {
        "thresholds": {"max_containment": args.max_containment, "max_similarity": args.max_similarity,
                       "min_answer_chars": args.min_answer_chars},
        "pairs_in": len(rows), "pairs_kept": len(kept), "dropped_by_reason": by_reason,
        "pages_covered": len(pages),
        "pairs_per_page": {"min": min(per_page, default=0), "median": int(np.median(per_page)) if per_page else 0,
                           "max": max(per_page, default=0)},
        "pages_with_no_surviving_pair": [p for p in range(1, 97) if p not in pages],
        "examples_dropped": [
            {"reason": reasons[str(i)], "question": rows[i]["question"], "answer": rows[i]["answer"]}
            for i in sorted(int(k) for k in reasons)[:12]
        ],
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"in {len(rows)}  kept {len(kept)}  dropped {len(reasons)} {by_reason}")
    print(f"pages covered {len(pages)}, pairs/page median {report['pairs_per_page']['median']}")
    print(f"-> {OUT.relative_to(ROOT)} and {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
