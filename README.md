# Fine-tuning vs RAG on a 96-page legal handbook

When is fine-tuning worth it, and when should you just retrieve? This answers that on one
corpus, with one eval set, four arms and the same scoring for all of them.

The corpus and the 30-question eval set come from **Insaaf Insight**, a B.Tech group project
(three students: Ishaan Bhalla, Mukul, Priyanshu; supervised by Dr. Nitin Malik, NorthCap
University). This repo is a **solo follow-up experiment** built on that project's corpus and
evaluation harness, kept separate so the attribution stays clean.

[![Architecture diagram of ishaan-bhalla/insaaf-finetune-vs-rag](https://gitdiagram.com/ishaan-bhalla/insaaf-finetune-vs-rag/diagram.png)](https://gitdiagram.com/ishaan-bhalla/insaaf-finetune-vs-rag?utm_source=readme&utm_medium=picture)

*Architecture diagram (GitDiagram; click to explore it interactively).*

## The answer, up front

| Arm | Accuracy |
|---|---|
| **C — retrieval, no fine-tune** | **21/24** |
| B — fine-tune, no retrieval | 7/24 |

**Retrieval wins by 14 questions with no regressions, exact McNemar p=0.0001.** Across both
training runs there is not one question the fine-tune answers that retrieval cannot
(`only fine-tune solves: []`).

Every closed-book fine-tuning difference, in both directions and both runs, is
indistinguishable from noise on this eval set. Four claims in an earlier draft of this README
were noise; they are corrected with their p-values in
[Which of these differences are real](#which-of-these-differences-are-real).

The fine-tune did win two things, neither of them accuracy: **refusal behaviour**, once 76
refusal examples were added to training (out-of-scope questions declined went 0/6 to 5/6), and
**brevity** (12 median output tokens against 29).

## What it runs on

One Apple Silicon laptop. No cloud, no API keys, no paid inference, and the corpus never leaves
the machine.

| | |
|---|---|
| Question generation | `gpt-oss:20b` through local Ollama |
| Base model | Llama 3 8B Instruct, 4-bit, from `mlx-community` (no Meta licence gate) |
| Training | LoRA over the 4-bit base via `mlx_lm` — 683 pairs, 1 epoch, 170 iters, **23.5 min** |
| Retrieval | FAISS + all-MiniLM-L6-v2, 1000/200 chunking, k=3 |
| Disk | ~5 GB for the base model, 80 MB per adapter |

`bitsandbytes` 4-bit QLoRA needs CUDA kernels that do not exist for Apple Silicon; MLX does the
same job natively, which is why the recipe looks unusual.

```bash
pip install -r requirements.txt
ollama pull gpt-oss:20b
./src/fetch_model.sh
```

`pypdf` is pinned rather than floated, and that is not fussiness: 6.2.0 and 7.4.2 extract this
PDF differently (264 vs 262 chunks), which moves retrieval hit@3 between 21/24 and 22/24 with no
code change at all. See
[Reproducibility](#reproducibility-the-retrieval-baseline-moved-on-a-library-upgrade).

## Contents

| Section | |
|---|---|
| [The question](#the-question) | What is actually being asked |
| [Design](#design) | The four arms and what each one isolates |
| [What makes the comparison fair](#what-makes-the-comparison-fair) | Four decisions that would otherwise invalidate the result |
| [Reproducibility](#reproducibility-the-retrieval-baseline-moved-on-a-library-upgrade) | A dependency bump that moved the baseline |
| [Data quality](#data-quality) | How the generated training pairs were filtered |
| [The ceiling](#how-many-answers-could-the-fine-tune-possibly-know) | What arm B could possibly have known |
| [Pipeline](#pipeline) | Every command, v1 and v2 |
| [Results — v1](#results--v1) | First run: the refusal collapse |
| [Results — v2](#results--v2-fix-the-dataset-and-the-trade-becomes-visible) | Second run: refusals fixed, and what it cost |
| [Which of these differences are real](#which-of-these-differences-are-real) | Significance for all eleven comparisons |
| [What this does not show](#what-this-does-not-show) | The limits, stated plainly |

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

v2 runs the same stages over its own files, so both datasets and both adapters stay on disk and
independently re-evaluable. Every flag below defaults to the v1 behaviour when omitted:

```bash
python src/make_refusals.py                                     # -> data/refusals.jsonl (asserts first)
python src/generate_qa.py --out data/qa_raw_v2.jsonl --context --scale-by-length
python src/filter_quality.py --in data/qa_raw_v2.jsonl --out data/qa_filtered_v2.jsonl \
                             --report results/quality_report_v2.json
python src/decontaminate.py  --in data/qa_filtered_v2.jsonl --out data/qa_clean_v2.jsonl \
                             --report results/contamination_report_v2.json
python src/build_dataset.py  --clean data/qa_clean_v2.jsonl --refusals --out-dir data/mlx_v2 \
                             --stats results/dataset_stats_v2.json
python src/coverage_check.py --train data/qa_clean_v2.jsonl --raw data/qa_raw_v2.jsonl \
                             --report results/coverage_report_v2.json
python src/train_lora.py --data data/mlx_v2 --adapter-path adapter_v2 --epochs 1 \
                         --summary results/train_summary_v2.json --log results/train_v2.log
python src/eval_arms.py --all --adapter adapter_v2 --tag _v2
python src/compare_arms.py --tag _v2
```

**Everything runs on one laptop.** Generation uses a local 20B model through Ollama, so the
corpus never leaves the machine and the data costs nothing. Training is LoRA over a 4-bit base
on Metal via MLX: the usual peft/bitsandbytes QLoRA recipe needs CUDA kernels that do not exist
for Apple Silicon, and MLX does the same job natively. No Colab, and no Meta licence gate,
because `mlx-community` mirrors the weights ungated.

## Repo layout

```
src/
  fetch_model.sh      resumable download of the 4-bit base
  extract.py          handbook PDF -> data/pages.jsonl, with numeric_share per page
  page_context.py     the page-context hint the v2 generator uses
  generate_qa.py      pages -> question/answer pairs (local Ollama, resumable)
  make_refusals.py    out-of-scope refusal pairs, the v2 ingredient v1 proved was missing
  filter_quality.py   stub / meta-question / circularity filters, with a report
  decontaminate.py    drops training pairs that restate an eval question
  build_dataset.py    -> MLX train/valid, split by PAGE not by pair
  coverage_check.py   what arm B could possibly know: the ceiling
  train_lora.py       LoRA over the 4-bit base
  eval_arms.py        scores all four arms; owns the one prompt definition
  compare_arms.py     per-question deltas and exact McNemar with verdicts

data/     pages, QA pairs at each filter stage, refusals, MLX splits
results/  arm scores, quality/contamination/coverage reports, training summaries, logs
adapter*/ trained weights, gitignored and reproducible from src/
```

Adapters are deliberately not versioned. `train_lora.py` reproduces one in 23.5 minutes, and
five of them is 400 MB of history for something a command regenerates.

## Results — v1

Llama 3 8B Instruct (4-bit, MLX), 1-epoch LoRA on 532 pairs, greedy decoding. 24 in-scope
questions plus 6 out-of-scope refusal tests.

| Arm | Accuracy | Refused out-of-scope | hit@3 | Acc. given hit | p50 latency | Out tokens |
|-----|----------|---------------------|-------|----------------|-------------|-----------|
| A base, closed book | 9/24 | 3/6 | n/a | n/a | 2017 ms | 53 |
| B tuned, closed book | 12/24 | **0/6** | n/a | n/a | 974 ms | 13 |
| **C base + RAG** | **21/24** | **5/6** | 22/24 | 21/22 | 3101 ms | 29 |
| D tuned + RAG | 19/24 | **0/6** | 22/24 | 19/22 | 3006 ms | 15 |

**Retrieval wins, and it is not close.** C beats B by 9 questions — 9 gained, 0 lost, exact
McNemar p=0.0039. There is not one question the fine-tune answers that retrieval cannot —
`only fine-tune solves: []`. That the gain is entirely one-directional is what makes 9 flips
significant on a set this small.

**The fine-tune destroyed refusal behaviour.** This is the result that matters, and the accuracy
column cannot see it. The adapter answers *every* out-of-scope question: it states UK redundancy
pay, US federal minimum wage and German annual leave with the same confidence it states Indian
law, in both arms where it is loaded. The cause is in the training data rather than the method:
all 532 pairs map a question to a confident short answer and none teaches declining, so the model
learns an unconditional answer reflex and overwrites the base model's "I could not find that in
the handbook." Median output length collapses 53 → 13 tokens. For a legal assistant, inventing
foreign statute confidently is far worse than missing three facts.

**Stacked on RAG, the adapter costs refusal behaviour — not accuracy.** D vs C is −2 (q05 and q12
lost, nothing gained), which is p=0.50: noise, and not grounds for saying fine-tuning makes RAG
worse on facts. What is not noise is 5/6 → 0/6 on refusals. The accuracy-given-hit drop
(21/22 → 19/22) is those same two questions and carries no more weight than the −2 does.

**Closed-book, the fine-tune is not measurably better than the base model.** B−A is +3 net, but
that is 5 gained against 2 lost (q12 and q23, which the base model knew) — exact McNemar p=0.45,
indistinguishable from the two arms being identical. It reached 12 of a 17-question ceiling
(training coverage 15 ∪ 9 the base already knew), so 71% of what was available to it; read that as
descriptive of this run, not as a demonstrated gain.

**q20 and q21 are solved by no arm.** Retrieval cannot reach them because both facts sit in chunks
straddling a section boundary on page 75, and the fine-tune never saw them because decontamination
correctly removed those pairs as near-paraphrases of the eval questions. Two independent failures
landing on the same two questions.

Arm C's 21/24 is above the Oct 2026 Groq run's 19/24, but that used gpt-oss-20b as the generator;
the retrieval half is identical (hit@3 22/24 here, matching the standalone retrieval check).
Reference point, not a reproduction.


## Results — v2: fix the dataset, and the trade becomes visible

v2 changed the data, not the method: the generator gets page context and density-scaled pair
counts, four filter bugs are fixed, and **76 out-of-scope refusal pairs (9.5% of training)** teach
the model to decline — the ingredient v1 proved was missing. 683 training pairs, 1 epoch, lr 1e-5,
validation still falling at the last iteration (3.163 → 1.224).

| Arm | Accuracy | Refused out-of-scope | False refusals | hit@3 | Acc. given hit | p50 latency | Out tokens |
|-----|----------|---------------------|----------------|-------|----------------|-------------|-----------|
| A base, closed book | 9/24 | 3/6 | 0/24 | n/a | n/a | 2055 ms | 53 |
| B tuned, closed book | **7/24** | **5/6** | 0/24 | n/a | n/a | 982 ms | 14 |
| **C base + RAG** | **21/24** | 5/6 | 1/24 | 22/24 | 21/22 | 3064 ms | 29 |
| D tuned + RAG | 20/24 | **6/6** | 0/24 | 22/24 | 20/22 | 2939 ms | 12 |

**Arms A and C reproduced exactly** — 9/24 and 21/24, same refusals, same 22/24 hit@3. Neither
touches the adapter, so this is the control confirming nothing else moved between runs.

**The refusal collapse is fixed.** B went 0/6 → 5/6 and D 0/6 → 6/6, and false refusals stayed at
0/24, so the model did not simply become reluctant to answer. Teaching refusal cost nothing in
willingness to answer in-scope questions. D is now the only arm that declines all six.

**Closed-book accuracy reads 7/24 against v1's 12/24, but that drop is not established.** The
v1 → v2 comparison on arm B is 2 gained against 7 lost, p=0.18; and B−A within v2 is 3 gained
against 5 lost, p=0.73. Neither crosses significance on 24 questions, so the honest statement is
that **the adapter is not measurably better or worse than the base model closed-book, in either
run** — not that v2's data made it worse. The ceiling did rise 15 → 20, which is a property of the
training set and not an eval result.

What *is* directly observable is the shape of the failures. The adapter is not refusing: it
answers all 24 and returns confident, plausible, incorrect figures — Article 43 for Article 24,
60 hours for 48, 30 days for 240, Rs 10,000 for Rs 20,000. Those specific wrong answers trace to a
specific defect in the training set, worth recording whether or not the aggregate moved:

| Fact | Correct figure | In training answers | Competing figure | In training answers | v2 answered |
|---|---|---|---|---|---|
| Weekly hours (q05) | 48 hours | 2 | 60 hours | **7** | 60 |
| Maximum fine (q07) | Rs 20,000 | 2 | Rs 10,000 | **3** | 10,000 |

The handbook states both 48 (the weekly cap) and 60 (the cap including overtime) in different
places, and both are correct in context. Asking for up to 20 pairs per page instead of a flat 10
pulled in the secondary figures, and on these two questions the adapter returned whichever number
appeared more often in training. **The dataset defect is real and fixable** — competing figures
for the same fact, unweighted, with no de-duplication step — and it is a concrete thing to fix in
a v3. It is *not* evidence that raising coverage lowered accuracy overall: that is the p=0.18
comparison above, and it does not hold. Two questions are an illustration, not a trend.

One of the seven losses is a scoring artifact: q13 answered "33%" against keys `33.33`/`one-third`,
substantively right and literally unmatched. Call it 8/24 on substance.

**Retrieval's lead is the one result that clears significance comfortably: C−B is +14, 14 gained
and 0 lost, p=0.0001.** Read it as the size of the gap in v2, not as a gap that grew — "widened
from +9" would lean on the unestablished arm B drop. `only fine-tune solves: []` again, in both
runs — there is still not one question the adapter answers that retrieval cannot. Arm C is byte-identical across
v1 and v2 because better training data cannot help an arm that has no adapter, which is the point:
every gain available here came from retrieval, and the fine-tune's two honest wins (refusal
behaviour, and 12 output tokens vs 29) are not accuracy wins.

**What v2 settles and what it does not.** It settles that v1's refusal collapse was a dataset
artifact, not a property of fine-tuning: 76 pairs reversed it completely, and a 0/6 → 5/6
behaviour flip is not a claim a 24-question accuracy set has to carry. It does **not** show that
fine-tuning made fact recall worse — no closed-book comparison in either run reaches p<0.05 in
either direction. What it shows on fact recall is an absence rather than a loss: across two runs
and four arms, no arm that loads the adapter beats its no-adapter control by a margin this eval
can detect. And the refusal result needs reading per question rather than as one fraction: 26 of the 76 training refusals are
foreign-jurisdiction questions, the same *pattern* as three of the six tests.

| Test | Category | Base (A) | B v1 | B v2 | D v2 |
|---|---|---|---|---|---|
| o01 / o02 / o06 | foreign (UK, US, Germany) | declined | answered | declined | declined |
| o03 | Indian, non-labour (tax) | answered | answered | **declined** | **declined** |
| o05 | Indian, absent (paternity) | answered | answered | **declined** | **declined** |
| o04 | Indian, absent (POSH) | answered | answered | answered | **declined** |

The base model already declined all three foreign questions and none of the Indian ones, so it was
running "names a country, decline" by itself. What v2 adds on top is o03 and o05: Indian, no
country named, and neither topic present in the training refusals, since tax and POSH/paternity
are excluded by assertion as eval topics. That part is not pattern-matching on a place name. o04
is still answered closed-book and only declined with retrieval, so the scope judgement is real but
not reliable.

A wording bug to fix before any v3: one refusal template renders as "Its subject is this handbook."
when an entry's scope phrase is itself "this handbook" — tautological, and 23 of the 76 pairs use
that phrase.

### Which of these differences are real

Every arm answers the same 24 questions, so each pair is a paired binary comparison and the right
test is exact McNemar on the discordant pairs. Only flips carry information: a question both arms
get right says nothing about which is better. With all n flips in one direction the two-sided p is
2 / 2**n, so **6 flips is the minimum that can reach p<0.05 here** — however large the gap in the
accuracy column looks.

| Comparison | Accuracy | Delta | Gained | Lost | p | Verdict |
|---|---|---|---|---|---|---|
| v1 B vs A — tuned vs base, closed book | 9 → 12/24 | +3 | 5 | 2 | 0.45 | noise |
| v1 C vs B — retrieval vs fine-tune | 12 → 21/24 | +9 | 9 | 0 | **0.0039** | **real** |
| v1 C vs A — retrieval vs base | 9 → 21/24 | +12 | 12 | 0 | **0.0005** | **real** |
| v1 D vs C — adapter stacked on RAG | 21 → 19/24 | −2 | 0 | 2 | 0.50 | noise |
| v2 B vs A | 9 → 7/24 | −2 | 3 | 5 | 0.73 | noise |
| v2 C vs B | 7 → 21/24 | +14 | 14 | 0 | **0.0001** | **real** |
| v2 C vs A | 9 → 21/24 | +12 | 12 | 0 | **0.0005** | **real** |
| v2 D vs C | 21 → 20/24 | −1 | 0 | 1 | 1.00 | noise |
| arm B, v1 → v2 — did the new dataset help? | 12 → 7/24 | −5 | 2 | 7 | 0.18 | not established |
| arm A, v1 → v2 — control, no adapter | 9 → 9/24 | 0 | 0 | 0 | 1.00 | reproduced |
| arm C, v1 → v2 — control, no adapter | 21 → 21/24 | 0 | 0 | 0 | 1.00 | reproduced |

**Four comparisons survive, and all four say the same thing: retrieval beats the closed-book arms
by a margin this eval can actually see.** Every fine-tuning comparison — both directions, both runs
— sits in the noise. That includes the ones that read as decisive in the accuracy column, which is
why each is now reported with its p attached instead of as a finding. An earlier draft of this
README called B−A = −2 "net negative on facts" and D−C = −1 a cost of stacking; both are noise and
both have been corrected.

The out-of-scope refusal results are deliberately not in this table. Six questions cannot support
a significance test, but 0/6 → 5/6 is a categorical change in behaviour rather than a shift in a
rate, and its mechanism (76 refusal pairs added to training) is known rather than inferred. The
same goes for median output length, 53 → 13 tokens, which is a distributional fact about every
answer rather than a win on 24 scored ones.

**This set is too small to settle the fine-tuning question, and that is the main limitation of the
whole experiment.** With 15 questions the base model already fails, a retrieval gain has plenty of
room to show; but to establish that a *fine-tune* helps or hurts closed-book, the discordant pairs
have to reach 6 in one direction, and nothing here does. A larger eval would be the first thing to
build before running a v3, not after.

Reproduce every row:

```bash
python src/compare_arms.py --tag _v1 --vs-tag _v2
python src/compare_arms.py --tag _v2 --vs-tag _v1
```

### What this does not show

Nine of the 24 facts never reached the training set, and **six were destroyed by a stub filter of
mine** rather than by anything methodological (see the ceiling section). So this run measures
*"retrieval beats a 1-epoch LoRA on this dataset"*, not *"fine-tuning does not work for legal QA"*.
The v2 pipeline fixes the filter and adds refusal examples; its ceiling is 21/24.

Handbook: *A Handbook on Employee Relations and Labour Laws in India*, Rajkumar S. Adukia.
