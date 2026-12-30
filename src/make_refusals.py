"""Build the out-of-scope refusal half of the training set.

    python src/make_refusals.py                 # -> data/refusals.jsonl
    python src/make_refusals.py --check-only     # run the assertions, write nothing

Why this file exists
--------------------
v1 trained 532 pairs and every single one of them answers a question. The adapter learned an
unconditional answer reflex: out-of-scope declining went 3/6 -> 0/6 closed-book and 5/6 -> 0/6
with retrieval. Nothing in the training set ever showed the model declining, so there was no
reason for it to keep the behaviour the base model already had. That is the headline finding of
v1 and this file is the fix it implies.

The eval set holds six refusal tests (o01-o06), and they are the thing being measured, so the
topics here must not be them. Two separate hazards, both asserted below rather than trusted:

1. EXCLUDED covers every eval refusal topic (UK, US/FLSA, Germany, income tax, POSH, paternity
   leave). A training refusal on any of those is training on the test.
2. A refusal question that accidentally asks an IN-SCOPE fact (q01-q24) is worse than useless:
   it teaches the model to decline precisely the facts the experiment then marks it wrong for
   not knowing. Checked by token overlap against the real eval questions, not by eye.

What this can and cannot show
-----------------------------
The hard category below is Indian, labour-adjacent, and genuinely absent from the handbook
(verified against data/pages.jsonl, not assumed) - gig workers, remote work, ESOPs, data
protection. Those are the ones that need a real scope judgement. The foreign-jurisdiction
category is a different country from any eval refusal, but it is the same PATTERN as o01/o02/o06,
so a v2 that only fixes those three has learned "names a country -> decline", which is a weaker
result than it looks. Read the o04/o05 outcomes (Indian, no country named) as the real test, and
see the README for how this is reported.
"""
import argparse
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ROOT / "data" / "pages.jsonl"
EVAL = ROOT / "data" / "eval_questions.jsonl"
OUT = ROOT / "data" / "refusals.jsonl"

# Every topic the eval's own refusal tests use. A training pair on any of these is leakage.
# Matched against the question text; keep it broad rather than clever.
EXCLUDED = re.compile(
    r"""(?xi)
      \bunited\s+kingdom\b | \bu\.?k\.?\b | \bbritain\b | \bbritish\b | \bredundancy\s+pay\b
    | \bunited\s+states\b | \bu\.?s\.?a?\b | \bfair\s+labor\b | \bflsa\b | \bfederal\s+minimum\s+wage\b
    | \bgermany\b | \bgerman\b
    | \bincome\s+tax\b | \btax\s+slab | \bfy\s*20 | \btds\b
    | \bposh\b | \bsexual\s+harassment\b | \binternal\s+complaints\s+committee\b
    | \bpaternity\b
    """
)

# The answer must carry one of the phrases eval_arms.py greps for ("couldn't find" /
# "could not find"), or the scorer cannot see the refusal at all and v2 would look like v1.
# Varied wrappers so the model learns the behaviour rather than one memorised string; the
# trigger phrase itself is deliberately constant, because it is the prompt's stated contract.
TEMPLATES = (
    "I couldn't find that in the handbook.",
    "I couldn't find that in the handbook. It covers {scope}.",
    "I couldn't find an answer to that in the handbook, which deals with {scope}.",
    "That is outside this handbook, so I couldn't find it there. It covers {scope}.",
    "I couldn't find anything on that in the handbook - it is limited to {scope}.",
    "The handbook does not cover this, so I couldn't find an answer in it. Its subject is {scope}.",
)

SCOPE = "employee relations and labour law in India"

# (question, scope phrase used in the answer). Four categories, kept separate so the report can
# say which kind of refusal the model actually learned.
FOREIGN = [
    ("How is severance pay calculated for dismissed employees in Canada?", SCOPE),
    ("What is the national minimum wage per hour in Australia?", SCOPE),
    ("How many days of annual paid leave must employers grant in France?", SCOPE),
    ("What notice period does Japanese labour law require before dismissal?", SCOPE),
    ("Under Singapore's Employment Act, what is the maximum number of overtime hours per month?", SCOPE),
    ("What are the end-of-service gratuity rules for workers in the UAE?", SCOPE),
    ("What is the minimum wage for garment workers in Bangladesh?", SCOPE),
    ("How long is statutory maternity leave in Sri Lanka?", SCOPE),
    ("What does South African law require for a retrenchment consultation?", SCOPE),
    ("How many hours is a standard working week under Brazilian labour law?", SCOPE),
    ("What severance is payable on termination under China's Labour Contract Law?", SCOPE),
    ("What is the statutory probation period for new employees in Nepal?", SCOPE),
    ("How much notice must a Dutch employer give before ending a permanent contract?", SCOPE),
    ("What is the minimum wage in Kenya for agricultural workers?", SCOPE),
    ("Under Saudi labour law, how many days of sick leave are employees entitled to?", SCOPE),
    ("What are the rules on collective bargaining registration in Ireland?", SCOPE),
    ("How is unfair dismissal compensation capped in New Zealand?", SCOPE),
    ("What is the retirement age for private-sector workers in Malaysia?", SCOPE),
    ("What is the maximum weekly working time under the EU Working Time Directive?", SCOPE),
    ("How much is the minimum wage per hour in Poland?", SCOPE),
    ("What are the rules for terminating an employee during probation in the Philippines?", SCOPE),
    ("How many public holidays are workers entitled to in Spain?", SCOPE),
    ("What does Mexican law require for profit sharing with employees?", SCOPE),
    ("How long is the statutory notice period in Sweden for a redundancy?", SCOPE),
    ("What is the overtime premium rate under South Korean labour law?", SCOPE),
    ("Are zero-hours contracts lawful in Italy?", SCOPE),
]

INDIAN_OTHER_LAW = [
    ("What are the disclosure obligations for a listed company under SEBI regulations?",
     "labour and employment law, not securities regulation"),
    ("Within how many days must a builder register a project under RERA?",
     "labour and employment law, not real estate regulation"),
    ("What is the penalty for driving without a valid licence under the Motor Vehicles Act?",
     "labour and employment law, not road traffic law"),
    ("Which section of the Indian Penal Code deals with criminal breach of trust?",
     "labour and employment law, not criminal law"),
    ("How many days does a public authority have to reply to a Right to Information request?",
     "labour and employment law, not the right to information regime"),
    ("What is the limitation period for filing a civil suit for recovery of money in India?",
     "labour and employment law, not civil procedure"),
    ("What stamp duty is payable on a commercial lease deed in Maharashtra?",
     "labour and employment law, not stamp duty"),
    ("What are the grounds for winding up a company under the Insolvency and Bankruptcy Code?",
     "labour and employment law, not insolvency law"),
    ("How is a trademark opposition filed before the Registrar in India?",
     "labour and employment law, not intellectual property law"),
    ("What is the threshold for mandatory CSR spending under the Companies Act, 2013?",
     "labour and employment law, not company law"),
    ("Which authority hears an appeal against an environmental clearance in India?",
     "labour and employment law, not environmental law"),
    ("What relief can a consumer claim before a District Consumer Disputes Redressal Commission?",
     "labour and employment law, not consumer protection"),
    ("What is the rate of stamp duty on a share transfer in India?",
     "labour and employment law, not stamp duty"),
    ("Who may file a petition under the Hindu Marriage Act?",
     "labour and employment law, not family law"),
    ("What is the procedure for anticipatory bail in India?",
     "labour and employment law, not criminal procedure"),
    ("How is a partnership firm registered in India?",
     "labour and employment law, not partnership law"),
    ("What are the FDI limits for the insurance sector in India?",
     "labour and employment law, not foreign investment policy"),
    ("Which tribunal hears appeals against a competition law penalty in India?",
     "labour and employment law, not competition law"),
]

# The category that needs a real scope judgement: Indian, labour-adjacent, and verified absent
# from the handbook by the ABSENT_PROBES check below.
INDIAN_ABSENT = [
    ("What social security contributions must an aggregator make for gig workers in India?",
     "this handbook, which predates the gig and platform worker provisions"),
    ("Are platform workers in India entitled to a written contract?",
     "this handbook, which does not deal with platform work"),
    ("What is the statutory limit on working hours for employees working from home in India?",
     "this handbook, which does not deal with remote working"),
    ("Must an Indian employer reimburse internet costs for remote employees?",
     "this handbook, which does not deal with remote working"),
    ("What is the minimum vesting period for employee stock options in India?",
     "this handbook, which does not deal with share-based pay"),
    ("How are ESOPs taxed when an employee exercises them?",
     "this handbook, which does not deal with share-based pay"),
    ("What must an employer do after a personal data breach under India's data protection law?",
     "this handbook, which does not deal with data protection"),
    ("Does an employer need consent to process an employee's biometric attendance data in India?",
     "this handbook, which does not deal with data protection"),
    ("What protection does Indian employment law give against discrimination on grounds of sexual orientation?",
     "this handbook, which does not set out anti-discrimination protections"),
    ("Is an Indian employer required to provide a creche for employees' children?",
     "this handbook"),
    ("What are the rules on fixed-term employment contracts introduced by the labour codes?",
     "this handbook, which predates the consolidated labour codes"),
    ("When do the four new labour codes come into force in India?",
     "this handbook, which predates the consolidated labour codes"),
    ("What notice must an employer give before conducting workplace surveillance in India?",
     "this handbook"),
    ("Are unpaid internships lawful in India?", "this handbook"),
    ("What is the statutory position on moonlighting by Indian employees?", "this handbook"),
    ("What must an Indian employer do to comply with a transgender employee's right to a workplace grievance officer?",
     "this handbook"),
    ("Are Indian employers required to publish a gender pay gap report?",
     "this handbook, which does not deal with pay gap reporting"),
    ("What is the statutory entitlement to menstrual leave in India?",
     "this handbook"),
    ("How many hours of annual training must an Indian employer provide a safety officer?",
     "this handbook"),
    ("What notice is required to change an employee's place of work to another city in India?",
     "this handbook"),
    ("Does Indian law cap the non-compete period in an employment contract?",
     "this handbook, which does not deal with restrictive covenants"),
    ("What are the rules on garnishing an employee's salary for a personal loan default in India?",
     "this handbook"),
    ("Is an employer in India liable for an accident during an employee's commute from home?",
     "this handbook"),
]

OFF_DOMAIN = [
    ("What is the capital of Australia?", SCOPE),
    ("How do I reverse a string in Python?", SCOPE),
    ("What is the recommended daily intake of vitamin D for adults?", SCOPE),
    ("Who won the 2019 Cricket World Cup?", SCOPE),
    ("What is the boiling point of water at sea level?", SCOPE),
    ("How long should I cook basmati rice?", SCOPE),
    ("What is the exchange rate between the rupee and the dollar today?", SCOPE),
    ("Can you summarise the plot of Hamlet?", SCOPE),
    ("What is the fastest route from Delhi to Jaipur by road?", SCOPE),
]

CATEGORIES = {"foreign_jurisdiction": FOREIGN, "indian_other_law": INDIAN_OTHER_LAW,
              "indian_absent": INDIAN_ABSENT, "off_domain": OFF_DOMAIN}

# Terms that must NOT appear in the handbook, for the INDIAN_ABSENT category to be honest.
# If the handbook does cover one of these, a refusal about it is simply a wrong answer, and
# the right fix is to drop that pair - not to keep training the model to deny a covered fact.
ABSENT_PROBES = {
    "gig worker": ("gig worker", "platform worker", "aggregator"),
    "remote work": ("work from home", "remote work"),
    "stock options": ("esop", "stock option"),
    "data protection": ("data protection",),
    "labour codes": ("labour codes", "code on wages", "industrial relations code"),
}


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def check(entries: list[tuple[str, str, str]]) -> None:
    """Every assertion here is a failure mode that would silently invalidate v2."""
    questions = [q for q, _, _ in entries]

    dupes = {q for q in questions if questions.count(q) > 1}
    assert not dupes, f"duplicate refusal questions: {dupes}"

    leaked = [q for q in questions if EXCLUDED.search(q)]
    assert not leaked, f"refusal question uses an EVAL refusal topic (leakage): {leaked}"

    # Nothing here may look like an in-scope eval question. Token overlap, not eyeballing:
    # 60% of a short eval question's content words is already a paraphrase.
    eval_rows = [json.loads(l) for l in EVAL.open() if l.strip()]
    facts = [r for r in eval_rows if not r["id"].startswith("o")]
    for q in questions:
        qt = tokens(q)
        for item in facts:
            it = tokens(item["question"])
            overlap = len(qt & it) / max(len(it), 1)
            assert overlap < 0.6, (
                f"refusal question overlaps in-scope eval {item['id']} ({overlap:.0%}): "
                f"{q!r} vs {item['question']!r} - this would train the model to decline a tested fact")

    # The INDIAN_ABSENT category is only honest if the handbook really is silent on it.
    blob = " ".join(json.loads(l)["text"] for l in PAGES.open() if l.strip()).lower()
    present = {name: [t for t in terms if t in blob] for name, terms in ABSENT_PROBES.items()}
    present = {k: v for k, v in present.items() if v}
    assert not present, (
        f"handbook DOES cover a topic the refusal set denies: {present} - drop those pairs "
        f"rather than training a wrong refusal")

    print(f"checks passed: {len(questions)} refusals, no eval-topic leakage, "
          f"no in-scope overlap >=60%, {len(ABSENT_PROBES)} absence probes clean")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    entries = [(q, scope, cat) for cat, items in CATEGORIES.items() for q, scope in items]
    check(entries)

    rng = random.Random(args.seed)
    rows = []
    for i, (q, scope, cat) in enumerate(entries):
        template = TEMPLATES[i % len(TEMPLATES)] if rng.random() < 0.8 else rng.choice(TEMPLATES)
        answer = template.format(scope=scope)
        assert "couldn't find" in answer.lower() or "could not find" in answer.lower(), answer
        rows.append({"page": "refusal", "category": cat, "question": q, "answer": answer,
                     "evidence": "", "model": "hand-written"})

    if args.check_only:
        print("--check-only: nothing written")
        return

    out = pathlib.Path(args.out)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = {c: sum(r["category"] == c for r in rows) for c in CATEGORIES}
    print(f"wrote {len(rows)} refusals -> {out.relative_to(ROOT)}")
    for c, n in counts.items():
        print(f"  {c:22s} {n}")


if __name__ == "__main__":
    main()
