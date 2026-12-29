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
| C | top-3 FAISS | Llama 3 8B base | The existing retrieval system, re-measured on local weights. |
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
- **Arm C is the anchor, but not a reproduction.** It uses the same chunking (1000/200),
  encoder (all-MiniLM-L6-v2), k=3 and answer-key matching as the 23 Oct 2026 run, so the
  retrieval half is identical. The generator is not: that run used gpt-oss-20b on Groq, and
  arm C uses 4-bit Llama 3 8B locally. So 19/24 is a **reference point, not a target** - arm C
  is expected to differ, and the comparison that matters is A vs B vs C vs D measured here,
  on one runtime, on one day. Quoting the Groq number as though this harness reproduced it
  would be the easiest way to make this whole repo untrustworthy.

## Reproducibility: the retrieval baseline moved on a library upgrade

Before involving any LLM, the retrieval half was scored on its own. Retrieval is deterministic,
so a difference here would silently contaminate every later number.

| Environment | pypdf | Chunks | Chunk text SHA | hit@3 |
|---|---|---|---|---|
| Insaaf Insight venv | 6.2.0 | 264 | `724eb557ed264bea` | 21/24 |
| This repo | 7.4.2 | 262 | `8156fc5845f256dc` | **22/24** |

Same code, same PDF, same chunk size, same encoder, same k. pypdf's text extraction changed
between those versions: 948 characters and two chunks across the handbook, three characters on
page 75 alone. Moved chunk boundaries change what each embedding covers, and one question flips.

So the dependency versions are pinned, this repo reports **22/24** as its own retrieval
baseline, and the October 21/24 is neither reproduced nor claimed to be.

**Both remaining misses were diagnosed rather than written off.** q20 and q21 both want page 75,
and both facts are genuinely there, inside chunks #210 and #211. Each chunk straddles a section
boundary: #210 opens on wage fines and closes on the title of the 1988 Exemption Act, #211 opens
on that Act and closes on a numbered list of statute names. Their embeddings are diluted across
two topics, so neither matches its question strongly. Fixed-size chunking meeting a topic change,
not a broken retriever.

That makes these two the most interesting questions in the set: **the fact is in the corpus and
retrieval still cannot reach it**, which is exactly where a fine-tune could win. They are the
pair to watch in arm B against arm C.

## Data quality

The generator's failure modes were measured on a 3-page trial and are filtered mechanically,
not by eye (`filter_quality.py`):

| Problem | Example | Caught by |
|---|---|---|
| Garbled tables | pp. 19-24 are a chemical exposure table whose columns the PDF text layer loses | numeric-token share per page (those six score 47-71%, every other page ≤25%) |
| Circular pairs | "What is the required notice for the period of work?" / "Notice of period of work should be displayed." | content-word containment of answer in question |
| Template spam | ten variants of "Which vacancy category is excluded: X?" from one page | cosine similarity between training questions |

## How many answers could the fine-tune possibly know

Arm B answers closed-book, so it can only recall a fact that reached the training set. That share
is a hard ceiling on its score, and `coverage_check.py` measures it *before* the arms are read,
because a low arm-B number has two very different explanations and they look identical in a table:

> "fine-tuning is worse than retrieval here" — a finding about the method
> "the adapter was never taught these facts" — a finding about the dataset

The eval is 24 in-scope questions plus 6 out-of-scope refusal tests (`o01`-`o06`: UK redundancy
pay, US federal minimum wage, Indian tax slabs). The refusal six have no answer keys because the
correct behaviour is to decline, so they are never counted as coverage misses.

**Ceiling for the v1 adapter: 15 of 24.** Of the 9 facts missing from training:

| Removed by | Count | Defensible? |
|---|---|---|
| `filter_quality.py` stub rule | 5 | **No — a bug** |
| another quality rule | 1 | partly |
| `decontaminate.py` | 2 | Yes |
| never generated | 1 | — |

**The stub rule was the costly mistake.** `min_answer_chars=25` dropped 122 pairs on the theory
that short answers are lazy. On a fact-recall corpus that proxy is close to inverted — the best
answers are short because the fact is short — so it deleted `"Article 24."` (11 chars) for q02,
`"240 days or more"` (16) for q06, `"Rs.150 crores or more."` (22) for q03 and `"No court fee is
payable."` (24) for q24. A filter meant to raise quality was removing the eval's own answers.
It now tests short **and** unspecific, which recovers 52 pairs and all six facts, lifting the
projected ceiling to 21/24.

**Decontamination removing q20 and q21 is different, and is kept.** A fact that appears on exactly
one page yields a training pair that is necessarily a near-paraphrase of the eval question asking
it (similarity 0.855 and 0.924 here). Keeping it would be training on the test; dropping it means
the fine-tune never learns the fact. That tension is inherent to any "generate QA from the corpus,
then decontaminate against the eval" design, not a defect in this one — and it falls hardest on
q20 and q21, the two questions retrieval already struggles with.

Read the arm B column against the ceiling, not against 24. Measured against 24 it would largely be
reporting the filter.

## Pipeline

```bash
./src/fetch_model.sh                 # resumable base-model download
python src/extract.py                # handbook -> data/pages.jsonl, with numeric_share per page
python src/generate_qa.py            # -> data/qa_raw.jsonl  (local Ollama, free, resumable)
python src/filter_quality.py         # -> data/qa_filtered.jsonl  + results/quality_report.json
python src/decontaminate.py          # -> data/qa_clean.jsonl     + results/contamination_report.json
python src/build_dataset.py          # -> data/mlx/{train,valid}.jsonl
python src/coverage_check.py         # -> results/coverage_report.json   (arm B's ceiling)
python src/train_lora.py             # -> adapter/                + results/train_summary.json
python src/eval_arms.py --all        # -> results/arms_A-B-C-D.json
```

**Everything runs on one laptop.** Generation uses a local 20B model through Ollama, so the
corpus never leaves the machine and the data costs nothing. Training is LoRA over a 4-bit base
on Metal via MLX: the usual peft/bitsandbytes QLoRA recipe needs CUDA kernels that do not exist
for Apple Silicon, and MLX does the same job natively. No Colab, and no Meta licence gate,
because `mlx-community` mirrors the weights ungated.

## Results

Not yet run.

| Arm | Accuracy | Retrieval hit@3 | p50 latency | Status |
|-----|----------|-----------------|-------------|--------|
| A base, closed book | - | n/a | - | pending |
| B tuned, closed book | - | n/a | - | pending |
| C base + RAG | - | - | - | pending (Oct 2026 Groq run: 19/24, hit@3 21/24, for reference only) |
| D tuned + RAG | - | - | - | pending |

Handbook: *A Handbook on Employee Relations and Labour Laws in India*, Rajkumar S. Adukia.
