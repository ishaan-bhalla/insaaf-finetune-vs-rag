"""How many eval facts could the fine-tune possibly know? Arm B's ceiling, before it answers anything.

Arm B is the tuned model answering closed-book. It can only recall a fact that is in the training
set, so the share of eval facts present there is a hard upper bound on its score. Measuring it
separates two very different stories that a low arm-B number would otherwise blur together:

    "fine-tuning is worse than retrieval here"      <- a finding about the method
    "the adapter was never taught these facts"      <- a finding about the dataset

Running this before reading the arms is the difference between reporting the first when the second
is true. It matters here because of a tension that is built into the design rather than a bug:

For an eval question whose fact appears on one page, the generated pair expressing that fact is
necessarily a near-paraphrase of the eval question - so decontaminate.py removes it. Keeping it
would be teaching to the test; removing it means the fine-tune never sees the fact. Of the 4 pairs
decontamination dropped in the v1 run, two were exactly the q20 (3% maximum fine) and q21 (3
registers) facts, at similarity 0.855 and 0.924. Both had passed the quality filter. So the two
questions flagged early on as arm B's best chance are the two it cannot answer.

The eval set is 24 in-scope questions plus 6 out-of-scope refusal tests (o01-o06: UK redundancy
pay, US federal minimum wage, Indian tax slabs and so on). Those have no answer_keys because the
correct behaviour is refusal, not recall. They are reported separately and never counted as
coverage misses - scoring them as missing facts would understate the ceiling by six.

Writes results/coverage_report.json.
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval_questions.jsonl"
TRAIN = ROOT / "data" / "qa_clean.jsonl"
RAW = ROOT / "data" / "qa_raw.jsonl"
REPORT = ROOT / "results" / "coverage_report.json"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9%]+", " ", s.lower()).strip()


def contains_key(haystack: str, key: str) -> bool:
    """Whole-token match, not a bare substring.

    Plain `in` reports the key "3%" as found inside "13%", and "240" inside "1240", which inflates
    the ceiling with facts the training set does not actually carry. Anchoring both ends to a
    non-alphanumeric boundary is what stops a near-miss number counting as coverage.

    A trailing plural is allowed, because anchoring both ends strictly swings the error the other
    way: the key "3 register" then fails against an answer reading "3 registers", and q21's fact
    gets reported as never generated when it was generated and later filtered out. Both forms of
    mismatch distort the ceiling, in opposite directions.

    This is deliberately stricter than the eval scorer, which matches by substring. The ceiling is
    meant to be a number arm B cannot beat, so it should err towards under-counting coverage.
    """
    k = norm(key)
    if not k:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(k)}s?(?![a-z0-9])", haystack) is not None


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(TRAIN), help="decontaminated pairs the adapter will see")
    ap.add_argument("--raw", default=str(RAW), help="pre-filter pairs, to attribute each miss to the rule that caused it")
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()

    ev = load(EVAL)
    train = load(pathlib.Path(args.train))
    raw = load(pathlib.Path(args.raw))

    by_page: dict[int, list[str]] = {}
    for x in train:
        by_page.setdefault(x["page"], []).append(norm(f"{x['question']} {x['answer']}"))
    everywhere = [norm(f"{x['question']} {x['answer']}") for x in train]
    everywhere_raw = [norm(f"{x['question']} {x['answer']}") for x in raw]

    in_scope, refusal, rows = [], [], []
    for e in ev:
        keys = e.get("answer_keys") or []
        entry = {"id": e["id"], "question": e["question"], "gold_pages": e.get("gold_pages") or []}
        if not keys:
            refusal.append(e["id"])
            continue
        on_gold = any(contains_key(t, k) for p in entry["gold_pages"] for t in by_page.get(p, []) for k in keys)
        anywhere = any(contains_key(t, k) for t in everywhere for k in keys)
        # Present before filtering? Separates "never generated" from "generated then filtered out",
        # which have different fixes: more coverage vs a decontamination threshold to argue about.
        in_raw = any(contains_key(t, k) for t in everywhere_raw for k in keys)
        entry |= {"on_gold_page": on_gold, "anywhere": anywhere, "in_raw_before_filtering": in_raw,
                  "lost_to_filtering": in_raw and not anywhere}
        in_scope.append(entry)
        rows.append(entry)

    n = len(in_scope)
    cov_gold = sum(r["on_gold_page"] for r in in_scope)
    cov_any = sum(r["anywhere"] for r in in_scope)
    lost = [r["id"] for r in in_scope if r["lost_to_filtering"]]
    missing = [r["id"] for r in in_scope if not r["anywhere"]]

    report = {
        "in_scope_questions": n,
        "refusal_questions": refusal,
        "refusal_note": "No answer_keys: the correct behaviour is refusal, so these are not coverage misses.",
        "fact_in_training_on_gold_page": cov_gold,
        "fact_in_training_anywhere": cov_any,
        "arm_b_ceiling": cov_any,
        "arm_b_ceiling_note": (
            f"Arm B answers closed-book, so it cannot exceed {cov_any}/{n} regardless of how well it "
            "trains. Read any arm B vs arm C gap against this number, not against 24."
        ),
        "no_training_coverage": missing,
        "generated_then_removed_by_filtering": lost,
        "filtering_note": (
            "These facts were generated and then dropped - mostly by decontaminate.py, as "
            "near-paraphrases of the eval question. That is correct behaviour, not a bug: keeping "
            "them would be training on the test. It does mean the fine-tune is deprived of exactly "
            "the facts under test."
        ),
        "per_question": rows,
    }
    pathlib.Path(args.report).write_text(json.dumps(report, indent=2))

    print(f"in-scope eval questions         : {n}  (+{len(refusal)} refusal tests, not counted)")
    print(f"fact in training, on gold page  : {cov_gold}/{n}")
    print(f"fact in training, anywhere      : {cov_any}/{n}   <- arm B ceiling")
    print(f"no coverage at all              : {len(missing)}  {missing}")
    print(f"generated then filtered out     : {len(lost)}  {lost}")
    print(f"-> {args.report}")


if __name__ == "__main__":
    main()
