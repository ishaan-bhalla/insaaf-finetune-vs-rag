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

4. Most of these differences are too small to be real. Every arm answers the same 24 questions, so
   each pair is a paired binary comparison and exact McNemar applies: only the flips carry
   information, and a two-sided p for an all-one-direction result is 2 / 2**n. Six flips is
   therefore the minimum that can reach p<0.05 here. A -2 printed above is three gained and five
   lost, p=0.73, and reporting it as "the adapter is net negative" is reporting noise. Every
   difference this script prints now comes with its p attached.

Usage: python src/compare_arms.py [--tag _v1] [--vs-tag _v2]
"""
from __future__ import annotations

import argparse
import json
import pathlib
from math import comb

ROOT = pathlib.Path(__file__).resolve().parent.parent


def correct_ids(arm: dict) -> set[str]:
    """In-scope questions this arm got right. eval_arms.py stores them under "rows"."""
    rows = arm.get("rows")
    if rows is None:
        raise KeyError(f"no 'rows' in arm result; keys are {sorted(arm)}")
    return {r["id"] for r in rows if r.get("correct") and not str(r["id"]).startswith("o")}


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar on the discordant pairs only.

    The concordant pairs (both arms right, or both wrong) carry no information about which arm is
    better, so they are not in n. With all n flips in one direction this reduces to 2 / 2**n, which
    is why 5 flips can only reach 0.0625 and 6 are needed for 0.05.
    """
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(label: str, a: set[str], b: set[str], ids: set[str]) -> None:
    """Print one paired comparison with its exact p and an explicit verdict."""
    gained, lost = sorted(b - a), sorted(a - b)
    p = mcnemar_exact(len(gained), len(lost))
    verdict = "REAL (p<0.05)" if p < 0.05 else "NOISE -- do not report as a finding"
    print(f"  {label:34} {len(a & ids):>2}/{len(ids)} -> {len(b & ids):>2}/{len(ids)}"
          f"  delta {len(b & ids) - len(a & ids):+3d}  gained {len(gained)}  lost {len(lost)}"
          f"  p={p:.4f}  {verdict}")
    if gained:
        print(f"      gained: {gained}")
    if lost:
        print(f"      lost  : {lost}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_v1")
    ap.add_argument("--vs-tag", default=None,
                    help="second run to compare the SAME arm against, e.g. --tag _v1 --vs-tag _v2 "
                         "answers 'did the v2 dataset change arm B?'. Arms A and C load no adapter, "
                         "so their cross-run rows are the reproducibility control.")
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

    # Everything above this point is a raw delta. None of it means anything until it is tested:
    # on 24 questions a +3 and a -2 are both consistent with the two arms being identical.
    ids = {r["id"] for r in cov["per_question"]}
    print("\nwhich of these differences are real (exact McNemar, paired on the same questions):")
    print("  6 flips in one direction is the minimum that reaches p<0.05 on a 24-question set.")
    if "A" in ok and "B" in ok:
        paired("B vs A  tuned vs base, closed book", ok["A"], ok["B"], ids)
    if "B" in ok and "C" in ok:
        paired("C vs B  retrieval vs fine-tune", ok["B"], ok["C"], ids)
    if "A" in ok and "C" in ok:
        paired("C vs A  retrieval vs base", ok["A"], ok["C"], ids)
    if "C" in ok and "D" in ok:
        paired("D vs C  adapter stacked on RAG", ok["C"], ok["D"], ids)

    if args.vs_tag:
        other_path = ROOT / "results" / f"arms_A-B-C-D{args.vs_tag}.json"
        other = json.loads(other_path.read_text())
        ok2 = {a: correct_ids(other[a]) for a in ("A", "B", "C", "D") if a in other}
        print(f"\nsame arm across runs ({args.tag} -> {args.vs_tag}):")
        print("  arms A and C load no adapter, so their rows are the reproducibility control.")
        for a in ("A", "B", "C", "D"):
            if a in ok and a in ok2:
                paired(f"arm {a}", ok[a], ok2[a], ids)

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
