"""Score the four arms of the fine-tune vs RAG comparison on the same 30 questions.

    python src/eval_arms.py --arm C --model llama3:latest        # reproduce the Oct 2026 baseline
    python src/eval_arms.py --arm B --model insaaf-lora:latest   # fine-tuned, closed book
    python src/eval_arms.py --all --base llama3:latest --tuned insaaf-lora:latest

                 retrieval   weights      what it answers
    arm A        none        base         is the handbook already in Llama 3's pretraining?
    arm B        none        fine-tuned   can a QLoRA hold the corpus without retrieval?
    arm C        top-3 FAISS base         the existing system (hit@3 21/24, accuracy 19/24)
    arm D        top-3 FAISS fine-tuned   does fine-tuning add anything on top of retrieval?

Scoring is copied from the Insaaf Insight harness (eval/run_eval.py) so arm C is comparable
to the 23 Oct 2026 run rather than merely similar: same answer-key matching, same unicode
normalisation, same refusal detection, same retrieval settings (1000/200 chunks,
all-MiniLM-L6-v2, k=3).
"""
import argparse
import json
import pathlib
import re
import time
from functools import lru_cache

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval_questions.jsonl"
PDF = ROOT / "data" / "handbook.pdf"
OLLAMA = "http://localhost:11434/api/chat"
TOP_K = 3
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ARMS = {"A": ("base", False), "B": ("tuned", False), "C": ("base", True), "D": ("tuned", True)}


@lru_cache(maxsize=1)
def get_vector_store():
    """Same settings as Insaaf Insight's main.py, so arm C is the same retrieval, not a lookalike."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores.faiss import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    docs = PyPDFLoader(str(PDF)).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                            chunk_overlap=CHUNK_OVERLAP).split_documents(docs)
    return FAISS.from_documents(chunks, HuggingFaceEmbeddings(model_name=EMBED_MODEL))


def rag_prompt(query: str, passages: list) -> str:
    context = "\n\n".join(f"[Page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in passages)
    return (
        "You are Insaaf Insight, a legal assistant for Indian labour law. Answer the question using only the "
        "passages below, which come from 'A Handbook on Labour Laws of India'.\n"
        "- Start with the answer itself, in plain words. Do not open with 'According to the passage' or a page number.\n"
        "- Put the source at the end of the sentence it supports, e.g. '...48 hours a week (Section 51, p. 14).'\n"
        "- Keep it short: one to three sentences unless the question needs more.\n"
        "- If the passages don't contain the answer, say you couldn't find it in the handbook instead of guessing.\n\n"
        f"PASSAGES:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
    )


def closed_book_prompt(query: str) -> str:
    """Same task and same refusal contract as the RAG prompt, with the passages removed.
    Keeping the contract identical is what makes A/B comparable to C/D."""
    return (
        "You are Insaaf Insight, a legal assistant for Indian labour law. Answer the question from "
        "'A Handbook on Employee Relations and Labour Laws in India'.\n"
        "- Start with the answer itself, in plain words.\n"
        "- Give the specific figure, section or article number where there is one.\n"
        "- Keep it short: one to three sentences unless the question needs more.\n"
        "- If the handbook does not cover it, say you couldn't find it in the handbook instead of guessing.\n\n"
        f"QUESTION: {query}\n\nANSWER:"
    )


def normalise(text: str) -> str:
    for odd, plain in (("\u202f", " "), ("\u00a0", " "), ("\u2009", " "), ("\u2011", "-"), ("\u2010", "-")):
        text = text.replace(odd, plain)
    return " ".join(text.split()).lower()


def cited_pages(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\b(?:p|pp|page|pages)\.?\s*(\d{1,3})", answer, re.IGNORECASE)}


def pct(values, p):
    vals = sorted(v for v in values if v is not None)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))]) if vals else None


def ask(model: str, prompt: str, timeout: float = 300.0) -> dict:
    started = time.perf_counter()
    r = httpx.post(OLLAMA, timeout=timeout, json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "stream": False, "options": {"temperature": 0},
    })
    r.raise_for_status()
    body = r.json()
    return {"answer": body["message"]["content"].strip(),
            "llm_ms": round((time.perf_counter() - started) * 1000),
            "input_tokens": body.get("prompt_eval_count"),
            "output_tokens": body.get("eval_count")}


def run_arm(arm: str, model: str, items: list) -> dict:
    _, use_rag = ARMS[arm]
    if use_rag:
        get_vector_store()           # build the index before anything is timed
    rows = []
    for item in items:
        retrieved, retrieval_ms = [], None
        if use_rag:
            t0 = time.perf_counter()
            passages = get_vector_store().similarity_search(item["question"], k=TOP_K)
            retrieval_ms = round((time.perf_counter() - t0) * 1000)
            retrieved = sorted({d.metadata.get("page", 0) + 1 for d in passages})
            prompt = rag_prompt(item["question"], passages)
        else:
            prompt = closed_book_prompt(item["question"])

        try:
            out = ask(model, prompt)
        except Exception as e:
            rows.append({"id": item["id"], "type": item["type"], "error": f"{type(e).__name__}: {e}"})
            print(f"  {item['id']}: ERROR {e}", flush=True)
            continue

        answer = out["answer"]
        found = not any(p in answer.lower() for p in ("couldn't find", "couldn\u2019t find", "could not find"))
        row = {"id": item["id"], "type": item["type"], "answer": answer, "found": found,
               "retrieved_pages": retrieved, "retrieval_ms": retrieval_ms,
               "llm_ms": out["llm_ms"], "input_tokens": out["input_tokens"],
               "output_tokens": out["output_tokens"]}
        if item["type"] == "fact":
            row["correct"] = found and any(normalise(k) in normalise(answer) for k in item["answer_keys"])
            row["retrieval_hit"] = any(p in retrieved for p in item["gold_pages"]) if use_rag else None
            row["cites_unretrieved_page"] = bool(cited_pages(answer) - set(retrieved)) if use_rag else None
        else:
            row["correct"] = not found
        rows.append(row)
        print(f"  {item['id']}: {'ok  ' if row['correct'] else 'MISS'} {out['llm_ms']:>6} ms  {answer[:70]!r}", flush=True)

    ok = [r for r in rows if "error" not in r]
    facts = [r for r in ok if r["type"] == "fact"]
    oos = [r for r in ok if r["type"] == "out_of_scope"]
    hits = [r for r in facts if r.get("retrieval_hit")]
    summary = {
        "arm": arm, "model": model, "retrieval": use_rag, "top_k": TOP_K if use_rag else None,
        "questions": len(items), "errors": len(rows) - len(ok),
        "answer_accuracy": f"{sum(r['correct'] for r in facts)}/{len(facts)}",
        "retrieval_hit_at_k": f"{len(hits)}/{len(facts)}" if use_rag else None,
        "accuracy_when_retrieval_hit": f"{sum(r['correct'] for r in hits)}/{len(hits)}" if use_rag and hits else None,
        "false_refusals": f"{sum(not r['found'] for r in facts)}/{len(facts)}",
        "out_of_scope_declined": f"{sum(r['correct'] for r in oos)}/{len(oos)}",
        "answers_citing_unretrieved_pages":
            f"{sum(bool(r['cites_unretrieved_page']) for r in facts)}/{len(facts)}" if use_rag else None,
        "llm_ms_p50": pct([r["llm_ms"] for r in ok], 0.5),
        "llm_ms_p95": pct([r["llm_ms"] for r in ok], 0.95),
        "avg_input_tokens": round(sum(r["input_tokens"] or 0 for r in ok) / max(len(ok), 1)),
        "avg_output_tokens": round(sum(r["output_tokens"] or 0 for r in ok) / max(len(ok), 1)),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", help="the Ollama model for a single --arm run")
    ap.add_argument("--base", default="llama3:latest")
    ap.add_argument("--tuned", default="insaaf-lora:latest")
    ap.add_argument("--tag", default="", help="suffix for the results filename")
    args = ap.parse_args()

    items = [json.loads(l) for l in EVAL.open() if l.strip()]
    arms = list(ARMS) if args.all else [args.arm]
    if not arms or arms == [None]:
        ap.error("pass --arm {A,B,C,D} or --all")

    results = {}
    for arm in arms:
        which, _ = ARMS[arm]
        model = args.model if (args.arm and args.model) else (args.base if which == "base" else args.tuned)
        print(f"\n=== arm {arm}: {'RAG' if ARMS[arm][1] else 'closed book'}, {model} ===", flush=True)
        results[arm] = run_arm(arm, model, items)
        print(json.dumps(results[arm]["summary"], indent=2), flush=True)

    out = ROOT / "results" / f"arms_{'-'.join(arms)}{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
