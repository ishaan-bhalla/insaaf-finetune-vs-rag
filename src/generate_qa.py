"""Generate grounded Q&A pairs from each handbook page, using a local Ollama model.

    python src/generate_qa.py --model gpt-oss:20b --per-page 10
    python src/generate_qa.py --pages 14,15,16        # a slice, for checking output quality

Appends to data/qa_raw.jsonl and skips pages already present, so it is resumable:
re-running after a crash costs only the pages that are missing.

Every pair records the page it came from. Nothing here filters for contamination against
the eval set - that is decontaminate.py's job, deliberately kept separate so the raw
generation and the filtering decision can be audited independently.
"""
import argparse
import json
import pathlib
import re
import sys
import time

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGES = ROOT / "data" / "pages.jsonl"
OUT = ROOT / "data" / "qa_raw.jsonl"
OLLAMA = "http://localhost:11434/api/chat"

PROMPT = """You are building a question-answering training set from one page of "A Handbook on \
Employee Relations and Labour Laws in India".

Write {n} question-and-answer pairs that are answerable from the PAGE TEXT below and from nothing else.

Rules:
- The answer must be stated on this page. Never add outside legal knowledge, even if you know it.
- Quote the specific figure, section number, article number or name where the page gives one.
- Questions must stand alone. Never write "this page", "the above", "the passage", "according to the text",
  or refer to a list position such as "listed as number 12" - a reader of the question alone has no list.
{context_rule}
- Vary the form: what/which/how many/how much/who/when, and a few that ask to explain a provision.
- Answers are one or two sentences, in plain words. No preamble.
- If the page is a table of contents, a header page or has fewer than two real facts, return fewer pairs, or none.

Return ONLY a JSON object of this exact shape, with no commentary:
{{"pairs": [{{"question": "...", "answer": "...", "evidence": "the sentence on the page that supports it"}}]}}

PAGE TEXT (page {page}):
\"\"\"
{text}
\"\"\"
"""


# Without this, the CONTEXT line is worse than useless. The rules above tell the model to use the
# page text "and nothing else" and to "never add outside legal knowledge", so an injected heading
# reads as precisely the outside knowledge it was just forbidden to touch - and the first v2 run
# confirmed it: state naming on pages 76-86 was 21% with context and 21% without, unattributed
# "this Act" questions moved 13.4% -> 12.3%. The hint has to be declared part of the page.
CONTEXT_RULE = """- The CONTEXT line above the page text is part of this page's own heading, carried over from an
  earlier page of the same table. Treat it as page text, not as outside knowledge, and USE it:
  name the state the provision belongs to, and name the statute in full instead of writing
  "this Act", "the Act", "this Section" or "the Scheme"."""


def ask(model: str, prompt: str, timeout: float) -> dict:
    r = httpx.post(OLLAMA, timeout=timeout, json={
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.3, "num_ctx": 8192},
    })
    r.raise_for_status()
    content = r.json()["message"]["content"]
    # Some models wrap JSON in a fenced block or emit a reasoning preamble; take the outermost object.
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in reply: {content[:200]!r}")
    return json.loads(match.group(0))


def valid(pair, page_text: str) -> bool:
    """Keep only well-formed pairs. Length bounds catch the two common generator failures:
    a one-word 'question', and an 'answer' that restates the whole page.

    The isinstance guard is not defensive padding: gpt-oss:20b returned
    {"pairs": ["...", "..."]} - a list of bare strings - on page 27, which is schema-valid
    JSON and still the wrong shape."""
    if not isinstance(pair, dict):
        return False
    q, a = pair.get("question", ""), pair.get("answer", "")
    if not isinstance(q, str) or not isinstance(a, str):
        return False
    if not (15 <= len(q) <= 300 and 10 <= len(a) <= 700):
        return False
    if q.strip().lower().startswith(("this page", "the above", "according to")):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-oss:20b")
    ap.add_argument("--per-page", type=int, default=10)
    ap.add_argument("--pages", help="comma-separated page numbers, for a trial slice")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--max-numeric-share", type=float, default=0.30,
                    help="skip pages whose text is mostly numbers (the handbook's chemical table, pp. 19-24)")
    ap.add_argument("--out", default=str(OUT),
                    help="output file; point v2 somewhere else to keep the v1 set intact")
    ap.add_argument("--context", action="store_true",
                    help="prepend the state and statutes recovered by page_context.py. Pages 76-86 are "
                         "a state-by-state table whose state sits in a left column that is blank on "
                         "continuation pages, so without this a page yields pairs about 'the Act' with "
                         "no antecedent, stating one state's recommendation as general law.")
    ap.add_argument("--scale-by-length", action="store_true",
                    help="ask for more pairs on denser pages instead of a flat --per-page. A flat 10 "
                         "makes the model choose which facts to cover on a dense page and it silently "
                         "drops some; page 75 carries both the q20 and q21 facts and yielded 7 pairs.")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)

    ctx = {}
    if args.context:
        from page_context import build, prompt_hint
        ctx = {p: prompt_hint(c) for p, c in build().items()}

    pages = [json.loads(l) for l in PAGES.open()]
    tabular = [p for p in pages if p.get("numeric_share", 0) > args.max_numeric_share]
    if tabular:
        print(f"skipping {len(tabular)} table pages: {', '.join(str(p['page']) for p in tabular)}")
        pages = [p for p in pages if p not in tabular]
    if args.pages:
        wanted = {int(p) for p in args.pages.split(",")}
        pages = [p for p in pages if p["page"] in wanted]

    done = set()
    if out_path.exists():
        done = {json.loads(l)["page"] for l in out_path.open() if l.strip()}
    todo = [p for p in pages if p["page"] not in done]
    print(f"{len(todo)} pages to do ({len(done)} already in {out_path.name}), model={args.model}"
          f"{', with page context' if args.context else ''}", flush=True)

    kept = failed = 0
    with out_path.open("a") as f:
        for p in todo:
            # ~1 pair per 180 characters, between the flat default and 20. A dense page otherwise
            # has to choose which facts to keep, and the choice is invisible downstream.
            n = args.per_page
            if args.scale_by_length:
                n = max(args.per_page, min(20, len(p["text"]) // 180))
            text = p["text"]
            hint = ctx.get(p["page"], "")
            if hint:
                text = f"[CONTEXT: {hint}]\n\n{text}"
            prompt = PROMPT.format(n=n, page=p["page"], text=text,
                                   context_rule=CONTEXT_RULE if hint else "")
            started = time.perf_counter()
            try:
                data = ask(args.model, prompt, args.timeout)
            except Exception as e:
                print(f"p{p['page']:>3}: FAILED {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                failed += 1
                continue
            # One malformed page must never end the run: 89 pages is too long a job to lose
            # to a single bad reply, and the whole point of the resume logic is continuity.
            try:
                raw_pairs = data.get("pairs", []) if isinstance(data, dict) else []
                pairs = [q for q in raw_pairs if valid(q, p["text"])]
                for q in pairs:
                    f.write(json.dumps({"page": p["page"], "question": q["question"].strip(),
                                        "answer": q["answer"].strip(),
                                        "evidence": str(q.get("evidence", "")).strip(),
                                        "model": args.model}) + "\n")
            except Exception as e:
                print(f"p{p['page']:>3}: MALFORMED {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                failed += 1
                continue
            f.flush()
            kept += len(pairs)
            raw = len(raw_pairs)
            print(f"p{p['page']:>3}: {len(pairs):>2}/{raw:<2} pairs  {time.perf_counter()-started:5.1f}s", flush=True)

    print(f"\nkept {kept} pairs, {failed} pages failed -> {out_path}")


if __name__ == "__main__":
    main()
