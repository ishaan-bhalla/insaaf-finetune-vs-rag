"""Recover the context a page-by-page generator cannot see.

Pages 75-86 of the handbook are a state-by-state labour-reform table: the left column holds the
state and the notification, the right column holds the provisions. On a continuation page the left
column is blank, because the table row began on an earlier page. Generating from page text alone
therefore produces pairs like

    Q: What should be done with the number of schedules under the Act?
    A: The number of schedules under the Act should be reduced.

where "the Act" has no antecedent and the provision is one state's *recommendation*, not general
law. In the v1 dataset 89 of 626 pairs (14.2%) carry an unattributed reference like this.

The fix is carry-forward: a page inherits the last state caption and the statutes named at or
before it. "Last mentioned wins" is the correct rule rather than "first", because a caption for the
NEXT table sits at the foot of the previous page - page 80 names Assam (its own table) and then
Maharashtra (the caption below it), and pages 81-82 do belong to Maharashtra, with page 83 handing
over to Uttar Pradesh. That is checkable against the PDF and is the case this module is tested on.

Used by generate_qa.py (v2) to put the context in the prompt, and by filter_context.py to flag
pairs that stayed unattributed anyway.
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ROOT / "data" / "pages.jsonl"

# "The Factories Act, 1948", "Trade Unions Act, 1926", "U.P. Factories Rules, 1950"
STATUTE = re.compile(
    r"([A-Z][A-Za-z&().,\-/ ]{3,60}?(?:Act|Rules|Scheme|Code|Ordinance))[, ]+\s*(1[89]\d{2}|20\d{2})"
)

# The state-reform table, verified page by page against the PDF: it opens with the
# ORDER/NOTIFICATION header on page 76 and ends on page 86, because page 87 switches to SEZ prose
# and page 88 opens "Part 4 - Judicial System in India".
#
# Carry-forward is confined to this range, and that bound is the whole point rather than tidiness.
# Unbounded, page 75 inherits "Maharashtra" from the case citation "J.K Chemicals v. Maharashtra,
# 1996 III CLA Bom 12" on page 72 - a state inside a case name, not a caption - and page 75 is the
# gold page for eval questions q20 and q21. Pages 93-95 are a separate labour-commissioner office
# directory whose own state captions must not leak into the table either.
TABLE_FIRST, TABLE_LAST = 76, 86
TABLE_HEADER = re.compile(r"ORDER\s*/\s*NOTIFICATION", re.I)

# Captions used in the state-reform table. Spelling variants kept separate on purpose: the handbook
# predates several renamings, so both forms genuinely appear.
STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Delhi", "Goa",
    "Gujarat", "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
    "Orissa", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Tripura", "Uttar Pradesh",
    "Uttaranchal", "Uttarakhand", "West Bengal",
]
# A caption is a line holding the state name and nothing else. Matching the name anywhere in the
# prose instead is what pulled "Maharashtra" out of a case citation; it also mis-attributed page 85
# to Andhra Pradesh (a passing mention) when its caption reads West Bengal.
STATE_CAPTION = re.compile(r"^[ \t]*(" + "|".join(STATES) + r")[ \t]*$", re.M)

# An unattributed reference: a bare "the Act" with no statute named anywhere in the question.
UNATTRIBUTED = re.compile(
    r"\b(?:this|the)\s+(Act|Section|Scheme|Rules|Code|Ordinance|Bill|Board|Committee|Authority"
    r"|Commission|State Government|State Govt)\b",
    re.I,
)


def statutes_on(text: str) -> list[str]:
    """Statute names named on one page, in order of appearance, de-duplicated."""
    out: list[str] = []
    for m in STATUTE.finditer(text):
        name = f"{m.group(1).strip()}, {m.group(2)}"
        if name not in out:
            out.append(name)
    return out


def build(pages_path: pathlib.Path = PAGES) -> dict[int, dict]:
    """Map page number -> {state, statutes, inherited}.

    `state` is the last caption at or before the page, so a continuation page inherits it.
    `inherited` records whether the page named it itself, which keeps the provenance honest: a
    carried-forward attribution is a reasonable inference, not something the page states.
    """
    rows = {}
    for line in pages_path.open():
        d = json.loads(line)
        rows[d["page"]] = d["text"]

    # Fail loudly rather than silently mis-attribute if the PDF is ever swapped for another edition.
    headers = [p for p, t in rows.items() if TABLE_HEADER.search(t)]
    if headers and min(headers) != TABLE_FIRST:
        raise AssertionError(
            f"state-reform table starts at page {min(headers)}, not the verified {TABLE_FIRST}; "
            "re-check TABLE_FIRST/TABLE_LAST against the PDF before trusting carry-forward"
        )

    ctx: dict[int, dict] = {}
    last_state: str | None = None
    last_statutes: list[str] = []
    for page in sorted(rows):
        text = rows[page]
        in_table = TABLE_FIRST <= page <= TABLE_LAST
        caps = STATE_CAPTION.findall(text)
        own_state = caps[-1].strip() if caps else None   # last caption wins: see module docstring
        own_statutes = statutes_on(text)

        if not in_table:
            # Outside the table a page stands alone. Carry nothing in, and carry nothing out.
            last_state, last_statutes = None, []
            ctx[page] = {"state": None, "state_inherited": False,
                         "statutes": own_statutes, "statutes_inherited": False}
            continue

        if own_state:
            last_state = own_state
        if own_statutes:
            last_statutes = own_statutes

        ctx[page] = {
            "state": last_state,
            "state_inherited": own_state is None and last_state is not None,
            "statutes": own_statutes or last_statutes,
            "statutes_inherited": not own_statutes and bool(last_statutes),
        }
    return ctx


def prompt_hint(c: dict) -> str:
    """One line to prepend to the generator prompt, or '' when there is nothing to add."""
    bits = []
    if c.get("state"):
        qual = " (carried over from an earlier page of the same table)" if c["state_inherited"] else ""
        bits.append(f"These provisions are specific to the state of {c['state']}{qual}.")
    if c.get("statutes"):
        named = "; ".join(c["statutes"][:4])
        qual = " (named on an earlier page)" if c["statutes_inherited"] else ""
        bits.append(f"Statutes in scope here{qual}: {named}.")
    return " ".join(bits)


def is_unattributed(question: str) -> bool:
    """True when the question leans on 'the Act' and never names one."""
    if not UNATTRIBUTED.search(question):
        return False
    return not STATUTE.search(question)


if __name__ == "__main__":
    ctx = build()
    for p in range(75, 88):
        c = ctx[p]
        flag = "inherited" if c["state_inherited"] else "on page"
        print(f"p{p:3} state={str(c['state']):16} ({flag:9}) statutes={c['statutes'][:2]}")
