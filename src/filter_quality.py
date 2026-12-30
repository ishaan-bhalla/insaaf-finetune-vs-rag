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
      \b(article|section|rule|schedule|form|clause|entry|item|para|paragraph)\s*(no\.?\s*)?\d          # Article 24, Section 25(K)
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


# A question that points at the document instead of asking a fact. Three kinds, all useless as
# training data and all present in v1's set (47 pairs, 5.7%, which did reach the adapter):
#   "Which acts are listed under Part 2 of the table of contents?"  - asks about layout
#   "How is labour welfare work described on this page?"            - no antecedent at inference
#   "Name the statutes in scope mentioned in the context."          - asks about the GENERATOR's
#     own injected CONTEXT heading, which does not exist when the model is actually queried.
# The last kind only appears once --context is on, so this rule and that flag ship together.
META_QUESTION = re.compile(
    r"""(?xi)
      \b(?:the|this)\s+(?:context|page|passage|text|list|table|document|handbook|chapter)\b
    | \blisted\s+(?:as\s+number|under)\b
    | \bnumber\s+\d+\s+in\s+the\b
    | \btable\s+of\s+contents\b
    | \bmentioned\s+(?:above|in\s+the\s+context)\b
    | \bin\s+scope\s+(?:on|in)\b
    """
)


def rel(path: pathlib.Path) -> str:
    """Display path. A --out given as a relative path is not under ROOT, so relative_to()
    raises - which crashed the run AFTER both files were already written."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def containment(answer: str, question: str) -> float:
    """Share of the answer's content words that already appear in the question.
    1.0 means the answer introduced no word the question did not already contain."""
    a, q = content_words(answer), content_words(question)
    return len(a & q) / len(a) if a else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    # v2 runs the same stages over its own files; defaults keep the v1 invocation unchanged.
    ap.add_argument("--in", dest="inp", default=str(RAW), help="generated pairs to filter")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--max-containment", type=float, default=0.80)
    ap.add_argument("--max-similarity", type=float, default=0.92,
                    help="cosine above which two training questions count as the same question")
    ap.add_argument("--min-answer-chars", type=int, default=25)
    args = ap.parse_args()

    raw_path = pathlib.Path(args.inp)
    rows = [json.loads(l) for l in raw_path.open() if l.strip()]
    if not rows:
        raise SystemExit(f"{raw_path} is empty - run generate_qa.py first")

    reasons: dict[str, str] = {}
    for i, r in enumerate(rows):
        if is_stub(r["answer"], args.min_answer_chars):
            reasons[str(i)] = "stub_answer"
        elif META_QUESTION.search(r["question"]):
            reasons[str(i)] = "meta_question"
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
    # First-wins clustering drops whichever near-duplicate happens to come second, and that lost
    # the ONLY pair carrying the ESI employer rate in v2: "What is the employer contribution rate
    # to the ESIC fund?" -> "4.75% of total wage bill" was discarded in favour of an earlier
    # sibling that never states the figure. Keep the most specific member instead: a pair whose
    # answer names a number or a statute beats one that paraphrases around it.
    dropped_dupe = set()
    for a in range(len(survivors)):
        if survivors[a] in dropped_dupe:
            continue
        cluster = [survivors[a]] + [survivors[b] for b in np.where(sim[a] > args.max_similarity)[0]
                                    if b > a and survivors[b] not in dropped_dupe]
        if len(cluster) == 1:
            continue
        keep = max(cluster, key=lambda i: (bool(SPECIFIC.search(rows[i]["answer"])),
                                           len(rows[i]["answer"])))
        for i in cluster:
            if i != keep:
                dropped_dupe.add(i)
                reasons[str(i)] = "near_duplicate_question"

    kept = [r for i, r in enumerate(rows) if str(i) not in reasons]
    out_path, report_path = pathlib.Path(args.out), pathlib.Path(args.report)
    with out_path.open("w") as f:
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
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"in {len(rows)}  kept {len(kept)}  dropped {len(reasons)} {by_reason}")
    print(f"pages covered {len(pages)}, pairs/page median {report['pairs_per_page']['median']}")
    print(f"-> {rel(out_path)} and {rel(report_path)}")


if __name__ == "__main__":
    main()
