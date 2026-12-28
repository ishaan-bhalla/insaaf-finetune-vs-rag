# Fine-tuning vs RAG on a 96-page legal handbook

When is fine-tuning worth it, and when should you just retrieve? This answers that on one
corpus, with one eval set, four arms and the same scoring for all of them.

The corpus and the 30-question eval set come from **Insaaf Insight**, a B.Tech group project
(three students: Ishaan Bhalla, Mukul, Priyanshu; supervised by Dr. Nitin Malik, NorthCap
University). This repo is a **solo follow-up experiment** built on that project's corpus and
evaluation harness, kept separate so the attribution stays clean.

## The question

A retrieval system looks a fact up at answer time. A fine-tune has to carry it in the weights.
For a small, fixed, authoritative corpus, which actually works better, and what does each cost?

## Design

Four arms, same 30 questions, same scoring, same base model:

| Arm | Retrieval | Weights | What it isolates |
|-----|-----------|---------|------------------|
| A | none | Llama 3 8B base | Is the handbook already in pretraining? The control. |
| B | none | QLoRA fine-tuned | Can a fine-tune hold the corpus with no retrieval? |
| C | top-3 FAISS | Llama 3 8B base | The existing system. Baseline: hit@3 21/24, accuracy 19/24. |
| D | top-3 FAISS | QLoRA fine-tuned | Does fine-tuning add anything *on top of* retrieval? |

Arm A is what makes the rest readable. If a base model already scores well closed-book, the
handbook leaked into pretraining and nothing else here means much.

**Either outcome is a result.** If RAG wins, that is the useful and probably more common
finding, and the cost comparison says by how much. The experiment is not built to make
fine-tuning look good.

## What makes the comparison fair

Four things, each one a decision that would otherwise quietly invalidate the result:

- **One prompt definition.** `build_dataset.py` imports `closed_book_prompt` from
  `eval_arms.py` instead of restating it. Train on one wrapper and score on another and arm B
  loses on formatting, not knowledge, while the write-up blames fine-tuning.
- **Split by page, not by pair.** Ten pairs off page 40 restate the same facts. Splitting at
  random puts near-copies of a validation fact in training.
- **Question-level decontamination, measured.** Training pairs and eval questions come from the
  same handbook, so the fine-tune has necessarily seen the source pages. That is the experiment,
  not leakage. A training pair that *restates an eval question* is leakage, so those are dropped
  by cosine similarity and the surviving distribution is reported in
  `results/contamination_report.json` for a sceptic to check.
- **Arm C must reproduce 19/24.** Same chunking (1000/200), same encoder (all-MiniLM-L6-v2),
  same k=3, same answer-key matching as the 23 Oct 2026 run. If arm C does not land on the
  known number, the harness is wrong and nothing else is trustworthy yet.

## Data quality

The generator's failure modes were measured on a 3-page trial and are filtered mechanically,
not by eye (`filter_quality.py`):

| Problem | Example | Caught by |
|---|---|---|
| Garbled tables | pp. 19-24 are a chemical exposure table whose columns the PDF text layer loses | numeric-token share per page (those six score 47-71%, every other page ≤25%) |
| Circular pairs | "What is the required notice for the period of work?" / "Notice of period of work should be displayed." | content-word containment of answer in question |
| Template spam | ten variants of "Which vacancy category is excluded: X?" from one page | cosine similarity between training questions |

## Pipeline

```bash
python src/extract.py           # handbook -> data/pages.jsonl, with numeric_share per page
python src/generate_qa.py       # -> data/qa_raw.jsonl    (local Ollama, free, resumable)
python src/filter_quality.py    # -> data/qa_filtered.jsonl + results/quality_report.json
python src/decontaminate.py     # -> data/qa_clean.jsonl   + results/contamination_report.json
python src/build_dataset.py     # -> data/train.jsonl, data/val.jsonl
# train on Colab T4 (bitsandbytes 4-bit is CUDA-only), bring back the ~80 MB adapter
python src/eval_arms.py --all --base llama3:latest --tuned insaaf-lora:latest
```

Generation runs on a local 20B model, so the corpus never leaves the machine and the data
costs nothing. Only the fine-tune needs a GPU.

## Results

Not yet run. Arm C's target is the published baseline below; the other three are open.

| Arm | Accuracy | Retrieval hit@3 | p50 latency | Status |
|-----|----------|-----------------|-------------|--------|
| A base, closed book | - | n/a | - | pending |
| B tuned, closed book | - | n/a | - | pending |
| C base + RAG | 19/24 (Oct 2026) | 21/24 | 6.7 s (Groq) | to reproduce locally |
| D tuned + RAG | - | - | - | pending |

Handbook: *A Handbook on Employee Relations and Labour Laws in India*, Rajkumar S. Adukia.
