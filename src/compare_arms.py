"""Read the four arms together: per-question, and against the ceiling that actually applies.

Three things a single accuracy column hides.

1. Arm B's ceiling is not the training-coverage number on its own. The tuned model keeps whatever
   it learned in pretraining, which arm A measures directly, so its reachable set is the union of
   "facts in the training data" and "facts arm A already knew". Quoting the coverage figure alone
   understates the bound and makes the fine-tune look worse than the evidence supports.

2. B - A is the fine-tune's actual contribution. Arm B's raw score includes everything the base
   model could already do, so reporting it on its own credits the adapter with arm A's knowledge.

3. Wins and losses cancel in a total. An arm that gains three facts and loses two shows +1, which
   reads as a small improvement rather than as five questions changing answer. Regressions are
   where fine-tuning damages what the base model already had, and they are the interesting cases.

Usage: python src/compare_arms.py [--tag _v1]
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def correct_ids(arm: dict) -> set[str]:
    """In-scope questions this arm got right. eval_arms.py stores them under "rows"."""
    rows = arm.get("rows")
    if rows is None:
        raise KeyError(f"no 'rows' in arm result; keys are {sorted(arm)}")
    return {r["id"] for r in rows if r.get("correct") and not str(r["id"]).startswith("o")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_v1")
    ap.add_argument("--coverage", default=None,
                    help="coverage report to read the ceiling from; defaults to the one matching --tag. "
                         "Reading v1's report while scoring v2 silently prints the wrong ceiling.")
    args = ap.parse_args()

    path = ROOT / "results" / f"arms_A-B-C-D{args.tag}.json"
    arms = json.loads(path.read_text())
    cov_path = pathlib.Path(args.coverage) if args.coverage else None
    if cov_path is None:
        tagged = ROOT / "results" / f"coverage_report{args.tag}.json"
        cov_path = tagged if tagged.exists() else ROOT / "results" / "coverage_report.json"
    print(f"(ceiling from {cov_path.name})")
    cov = json.loads(cov_path.read_text())

    ok = {a: correct_ids(arms[a]) for a in ("A", "B", "C", "D") if a in arms}
    n = cov["in_scope_questions"]
    trained = {r["id"] for r in cov["per_question"] if r["anywhere"]}

    print(f"{'arm':4} {'what':34} {'score':>7}")
    labels = {"A": "base, closed book (control)", "B": "tuned, closed book",
              "C": "base + RAG", "D": "tuned + RAG"}
    for a in ("A", "B", "C", "D"):
        if a in ok:
            print(f"{a:4} {labels[a]:34} {len(ok[a]):>4}/{n}")

    if "A" in ok and "B" in ok:
        reachable = trained | ok["A"]
        print(f"\narm B reachable set        : {len(reachable)}/{n}"
              f"  (training coverage {len(trained)} union pretrained {len(ok['A'])})")
        print(f"arm B achieved             : {len(ok['B'])}/{n}"
              f"  = {100*len(ok['B'])/len(reachable):.0f}% of what it could reach")
        print(f"fine-tune contribution B-A : {len(ok['B'])-len(ok['A']):+d}")
        print(f"  gained : {sorted(ok['B']-ok['A'])}")
        print(f"  LOST   : {sorted(ok['A']-ok['B'])}   <- base knew these, the adapter broke them")
        out_of_reach = ok["B"] - reachable
        if out_of_reach:
            print(f"  correct but not in the reachable set: {sorted(out_of_reach)}"
                  "  <- coverage matcher is conservative, or a lucky guess")

    if "C" in ok and "D" in ok:
        print(f"\nRAG: fine-tune contribution D-C : {len(ok['D'])-len(ok['C']):+d}")
        print(f"  gained : {sorted(ok['D']-ok['C'])}")
        print(f"  LOST   : {sorted(ok['C']-ok['D'])}")

    if "B" in ok and "C" in ok:
        print(f"\nretrieval vs fine-tune (C-B)    : {len(ok['C'])-len(ok['B']):+d}")
        print(f"  only RAG solves      : {sorted(ok['C']-ok['B'])}")
        print(f"  only fine-tune solves: {sorted(ok['B']-ok['C'])}")
        print(f"  neither solves       : {sorted({r['id'] for r in cov['per_question']} - ok['B'] - ok['C'])}")

    # The headline number cannot see this. The 6 out-of-scope questions are scored on refusing,
    # and they are where the adapter does its real damage.
    print("\nout-of-scope refusals (correct = declined to answer):")
    for a in ("A", "B", "C", "D"):
        if a not in arms:
            continue
        rows = [r for r in arms[a]["rows"] if r["id"].startswith("o")]
        good = sum(bool(r["correct"]) for r in rows)
        note = "  <- answers every out-of-scope question" if good == 0 else ""
        print(f"  arm {a}: {good}/{len(rows)}{note}")
    # This paragraph was hardcoded to v1's conclusion. Once refusal pairs exist in the training
    # set it is simply untrue, and a stale explanation next to fresh numbers is worse than none.
    a_oos = sum(bool(r["correct"]) for r in arms.get("A", {}).get("rows", []) if r["id"].startswith("o"))
    b_oos = sum(bool(r["correct"]) for r in arms.get("B", {}).get("rows", []) if r["id"].startswith("o"))
    if b_oos < a_oos:
        print("  The adapter declines LESS than the base model it started from. No training pair")
        print("  teaches declining, so it learned an unconditional answer reflex. For a legal")
        print("  assistant that is worse than the few facts it gains.")
    elif b_oos > a_oos:
        print(f"  The adapter declines MORE than the base model ({a_oos}/6 -> {b_oos}/6). Refusal pairs")
        print("  in the training set restored the behaviour v1 destroyed; check false_refusals in the")
        print("  arm summaries to confirm it did not simply become reluctant to answer anything.")

    for q in ("q20", "q21"):
        where = [a for a in ("A", "B", "C", "D") if a in ok and q in ok[a]]
        print(f"{q}: correct in {where or 'no arm'}"
              f"   (fact removed from training by decontamination)")


if __name__ == "__main__":
    main()
