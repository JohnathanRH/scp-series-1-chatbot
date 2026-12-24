# RAGAS evaluation

How the pipeline was measured, and what the numbers mean.

The design is in [`DESIGN.md`](DESIGN.md); §9 there is the short version of
this document. This is the long version: the question set, the method, the
cost, the results, and an honest reading of them.

---

## 1. Why there is a second evaluation at all

The first evaluation (`scripts/run_eval.py`) measures **retrieval**: given a
question, did the right SCP come back, and did the right *section* of it come
back? That is the part of the pipeline that can be measured without a
generator in the loop, and it is worth measuring separately - retrieval quality
and generation quality fail for completely different reasons, and fixing the
wrong one wastes days.

But retrieval recall says nothing about the answer. An answer can be perfect,
or it can be fluent and wrong, or it can be a confident citation of something
the context never said. Those are different failures and they need different
tools. **RAGAS** scores the answer against the context that was retrieved:

- is every claim in the answer supported by that context (**faithfulness**)?
- does the answer actually address the question (**answer relevancy**)?
- was the context we retrieved the context the answer needed
  (**context precision**, **context recall**)?
- does the answer say the same thing as the reference answer
  (**semantic similarity**)?

The pipeline's own numbers are better than the judge's - retrieval recall is
1.000 - so RAGAS is not there to improve the score. It is there to see the
answer from the other side, which the retrieval metrics cannot see at all.

---

## 2. The question set

`data/eval/eval_questions.jsonl` - 53 questions, one JSON object per line:

```json
{"q": "What is the object class of SCP-002?", "expect_scp": "SCP-002",
 "expect_sections": ["object class"], "type": "object_class",
 "expect_keywords": ["euclid"]}
```

| Field | Meaning |
|---|---|
| `q` | the question, as a user would type it |
| `expect_scp` | the entry the answer must come from (null for the out-of-corpus / out-of-series questions) |
| `also_expect` | a second acceptable entry - used by the `cross_entry` comparison questions |
| `expect_sections` | the section(s) the question is about |
| `expect_keywords` | words the answer must contain - used by the keyword scorer and to trim the reference answer |
| `type` | the bucket the question belongs to; it drives both evaluation phases |

| `type` | n | What it tests |
|---|---|---|
| `id_lookup` | 10 | "What is SCP-173?" - the exact-id fast path |
| `containment` | 10 | "How is SCP-002 contained?" - section-aware chunking |
| `object_class` | 10 | the class lives in the header, not in a section |
| `description` | 6 | "Describe SCP-122." - narrative sections |
| `out_of_series` | 6 | SCP-3008, SCP-1048, SCP-1499, SCP-2317, SCP-3999, SCP-400-J - outside a Series-1 corpus, so abstention is the right answer |
| `addendum` | 5 | "What was added in the addendum to SCP-100?" - numbered addenda |
| `cross_entry` | 3 | "Which of these two SCPs infects humans?" - comparison across entries |
| `out_of_corpus` | 3 | "Who won the 2022 FIFA World Cup?" - nothing to retrieve at all |

**44 of the 53 questions are retrieval questions** - the ones with an
`expect_scp`. The other nine carry a null `expect_scp`, deliberately: the
entry they name is not in the corpus, so the only correct behaviour is to
decline, and they are scored on abstention instead.

Two properties of the set have to be stated, because they limit what the
numbers can mean (§9 below):

- it is **stratified, not random** - 10 `id_lookup` and 10 `containment`
  against 3 `cross_entry`, so the per-type numbers are small-sample averages;
- every retrieval question **names an SCP id**, so the hybrid vector + BM25
  path is barely exercised. The paraphrase questions it exists for are not
  covered well. That is the obvious next step, and it is the reason the
  retrieval numbers in §7 look so good.

---

## 3. The method: two phases, because they cost very different amounts

```
python scripts/run_ragas.py                 # everything
python scripts/run_ragas.py --per-type 2     # a stratified subset
python scripts/run_ragas.py --reuse-samples  # re-score the cached answers
python scripts/run_ragas.py --build-only     # generate the answers, stop
```

**Phase 1 - collect.** For each question: retrieve, prompt the local
Qwen3.5-2B, and keep the answer *together with the context blocks that were
actually in the prompt*. This is the expensive half - one generation per
question, 42-111 s each on this CPU - and it is cached in
`data/eval/ragas_samples.json`, written after every question and renamed into
place atomically, so an interrupted run loses only the answer in flight.

**Phase 2 - score.** Hand the samples to RAGAS, which asks the judge several
questions about each one. Several judge calls per sample, but each is seconds
rather than minutes, because the judge is an API model rather than the local
one.

Both phases are resumable, and the run is cheap to repeat: the verdicts are
cached in `data/eval/ragas_cache/gemini/` (the local judge gets its own
directory, so the two never mix).

### The two things the collector has to get right

- **The contexts must be the labelled blocks the model saw.** The prompt
  hands the model `[header]\ntext` and asks it to cite the label, so the
  section a block came from is part of what the model saw. Scoring the bare
  text instead makes the judge unable to tell an Addendum from a Description,
  and it punishes the model for asserting which section it read.
- **The references must be rebuilt, not trusted from the cache.** The
  reference answer is derived from the corpus by `build_reference()`, so it is
  cheap to recompute - and it has to be, because a cached reference goes stale
  the moment that function changes.

Both of those were bugs first; see §6.

---

## 4. The judge

**The judge is Gemini, not the local Qwen3.5-2B that wrote the answers.** That
is the single most important decision in this document, and it is not about
cost: a model grading its own output flatters itself. Gemini is a different
model family from the one being graded, it sees the same corpus, the same
retrieved contexts and the same answers, and it never sees the pipeline - only
its output.

The local model is still selectable (`JUDGE_PROVIDER=local`), but only to
measure how much the self-judging flattered it. That is a comparison, not a
result.

| Setting | Where | Default | What it does |
|---|---|---|---|
| `JUDGE_PROVIDER` | `.env` | `gemini` (or `local` if no API key) | which judge runs |
| `JUDGE_MODEL` | `.env` | `gemini-3.1-flash-lite` | which Gemini model |
| `GEMINI_API_KEY` | `.env` | - | the key; without it the eval falls back to the local model |
| `JUDGE_THINKING_BUDGET` | `.env` | `0` | the judge's own thinking trace is switched off - the judge's tasks do not need one, and thinking makes every call slower |
| `JUDGE_MIN_INTERVAL` | `.env` | `2` | floor on the gap between two judge requests, applied globally |

Two implementation notes that make the Gemini path simple:

- **`generateContent` enforces the output shape.** Gemini takes a
  `responseSchema` and returns conforming JSON, so `app/ragas_eval.py` talks
  to the REST API directly - no instructor adapter, no repair parser, no retry
  loop to fix malformed JSON. The schema has to be translated first: Gemini
  takes an OpenAPI 3.0 subset, does not follow `$ref`, and rejects pydantic's
  `additionalProperties`, `title`, `default` and `$schema`, so
  `_gemini_schema()` inlines the definitions and marks every property
  required.
- **The judge's embeddings come from Gemini too.** Two of the metrics need
  `embed_query` / `embed_documents` / `embed_text`. The local Nomic model sits
  behind the same one-thread LM Studio server that generates the answers, so
  `GeminiEmbeddings` calls the Gemini embedding API instead - a fraction of a
  second against minutes on the local server.

### The quota is the binding constraint

The free tier's daily allowance is small, and it varies wildly by model:

| Model | Free-tier allowance |
|---|---|
| `gemini-3-flash-preview` | 20 generateContent requests **per day** |
| `gemini-3.5-flash`, `gemini-3.6-flash` | 20 **per day** |
| `gemini-4-hydrogen` | 5 **per minute** |
| `gemini-3.1-flash-lite` | the outlier - it served **~500 calls** before its daily window closed |

A full eval needs a few hundred requests, so the default model in
`app/config.py` (`gemini-3-flash-preview`) is too small for one; the shipped
`.env.example` sets `JUDGE_MODEL=gemini-3.1-flash-lite`, which is the one
that got through.

The two caps are told apart, because they need opposite responses:

- a **per-minute** limit says "retry in 29.2s" - wait exactly as long as the
  API asks, and pace globally with `JUDGE_MIN_INTERVAL`;
- a **daily** limit says "retry in 14h56m" - no run can wait that out, so
  `app/ragas_eval.py` fails fast and says so, rather than grinding through the
  retry budget and recording a NaN.

---

## 5. The metric set

| Metric | Needs a reference? | Question it answers |
|---|---|---|
| `faithfulness` | no | Is every claim in the answer supported by the retrieved context? |
| `answer_relevancy` | no | Does the answer actually address the question? |
| `context_precision` | yes | Was the context we retrieved the context the answer needed? |
| `context_recall` | yes | Did the retrieved context contain the reference answer? |
| `semantic_similarity` | yes | How close is the answer to the reference answer? |

The two passes are separate because the reference metrics are meaningless
without a reference answer, and the abstention questions ("Who won the 2022
World Cup?") have none:

- **Pass 1** - `faithfulness`, `answer_relevancy` over every sample.
- **Pass 2** - `context_precision`, `context_recall`, `semantic_similarity`
  over the samples that have a reference answer.

RAGAS's stock prompts carry long worked examples - the context-precision
prompt alone spends ~1200 tokens on Einstein paragraphs, and the NLI prompt
made the local model write 435 tokens of "reason" for one answer, 19 minutes
for a single faithfulness call. `app/ragas_eval.py` replaces the wording with
terse versions that ask for a reason of a few words. **The scoring maths is
still RAGAS's; only the wording changes**, and the JSON schema still comes
from the metric, so the output shape is unchanged. Measured on the same
request: 205 prompt tokens + 29 output tokens instead of 405 + 435, and 4
minutes instead of 19.

### The reference answers

A reference answer is what a perfect system would have said. It is **built
from the corpus, not from the model's output**: it is the text of the section
the question is *about* (`build_reference` in `app/ragas_eval.py`), trimmed to
the sentences carrying the expected keywords.

Taking it from the expected section rather than from whatever the retriever
happened to return is what makes context recall worth measuring - a retriever
that answers a containment question with the Description section scores
badly, which is exactly the failure the fast path used to have.

Two special cases:

- **Object class** lives in the entry header (`SCP-002 | Object Class: Euclid`),
  not in any section, so the reference is `The object class of SCP-002 is
  Euclid.` The question is recognised by what it asks for - by its type, or by
  the section it expects - rather than by its type alone, so a cross-entry
  comparison of two object classes gets a real reference instead of a bare
  word.
- **An explicit `reference` in the eval set always wins.**

---

## 6. Two harness bugs that changed the numbers

Both were found by reading the judge's *reasons* rather than its scores, and
both had to be fixed before the numbers meant anything.

**The judge was not seeing what the model saw.** The samples recorded the
bare `text` of each context block, without the `[header]` label the model was
given. The judge therefore could not tell an Addendum from a Description, and
it punished the model for saying which section it had read. The clearest
symptom was the addendum questions scoring 0.400 on context precision, with
the judge explaining "the context does not contain an addendum section" -
about a context that *was* the addendum. After the fix, the addendum type
went to **0.600** on context precision, with three of its five questions at
1.000, and the one that had been broken outright (SCP-100) went from 0.000 to
1.000.

**Three reference answers were nonsense.** `build_reference` matched section
names *exactly*, so a question expecting "addendum" never found "Addendum A"
or "Addendum 100-A" and fell back to the entry's object class - the reference
for "What was added in the addendum to SCP-100?" was the word "Euclid".
Separately, a cross-entry comparison of two object classes was not type
`object_class`, so it fell through to the same bare-word fallback. After the
fix (prefix matching, and recognising the question by what it asks for),
context recall for the addendum questions went from 0.767 to 0.967.

The general lesson: a cached sample carries derived fields, and a derived
field that is rebuilt by code has to be rebuilt when that code changes. Both
the contexts and the references are now recomputed from the corpus on every
run, and the cheap cached verdicts in `data/eval/ragas_cache/` make that
affordable.

---

## 7. The results

Full eval set, **53 questions**, judged by `gemini-3.1-flash-lite`. 41
produced an answer, 12 abstained.

| Metric | All 53 | The 41 answered | What it says |
|---|---|---|---|
| `context_recall` | **0.996** | **0.996** | The retrieved context contained the reference answer, essentially always |
| `context_precision` | **0.890** | **0.904** | The retrieved context was the context the answer needed |
| `faithfulness` | **0.837** | **0.873** | The answer's claims were supported by the retrieved context |
| `semantic_similarity` | **0.830** | **0.844** | The answer said the same thing as the reference |
| `answer_relevancy` | 0.746 | **0.944** | The answer addressed the question |

The `answer_relevancy` split is the interesting one: 0.746 across all 53 but
**0.944 across the 41 that answered**. The gap is entirely the abstentions,
and it is the metric working as intended rather than a failure - "I don't
know" does not answer the question, so a correct refusal scores badly on
"does the answer address the question" and well on faithfulness.

### By question type

| Type | n | relevancy | faithfulness | precision | recall | similarity |
|---|---|---|---|---|---|---|
| `id_lookup` | 10 | 0.928 | 0.879 | 0.983 | 1.000 | 0.826 |
| `containment` | 10 | 0.948 | 0.906 | 0.850 | 1.000 | 0.839 |
| `object_class` | 10 | 0.981 | 0.760 | 1.000 | 1.000 | 0.907 |
| `description` | 6 | 0.794 | 0.917 | 0.972 | 1.000 | 0.840 |
| `out_of_series` | 6 | 0.000 | 0.667 | - | - | - |
| `addendum` | 5 | 0.718 | 0.727 | 0.600 | 0.967 | 0.701 |
| `cross_entry` | 3 | 0.595 | 1.000 | 0.667 | 1.000 | 0.757 |
| `out_of_corpus` | 3 | 0.271 | 0.933 | - | - | - |

### The retrieval side, for comparison

`data/eval/retrieval_report.json`, same 53 questions, no generator in the
loop:

| Metric | Value |
|---|---|
| recall@parents | **1.000** (44/44 retrieval questions) |
| MRR | **1.000** |
| section recall | **1.000** |
| by type | 1.000 for id_lookup, containment, description, object_class, addendum, cross_entry |

---

## 8. Reading the numbers

**Retrieval is not the problem.** `context_recall` is 0.996 and the retrieval
recall is 1.000 - two different measurements agreeing from opposite sides. The
weak numbers are all *generation* numbers.

**The model is weakest where it has to reason, not where it has to copy.**
`object_class` has the *highest* answer relevancy (0.981) and the *lowest*
faithfulness of the answering types (0.760). It gets the answer right - it is
Keter, it is Euclid - and then adds a sentence the context does not support.
The clearest case is SCP-682, which the pipeline answers as:

> Based on the provided context, SCP-682 is classified as a Keter object.
> This classification is explicitly stated in both the main description
> section and the special containment procedures section of the record.

The first sentence is right. The second asserts that *two* sections say it,
when only one was retrieved - and the judge, which sees the retrieved
context, correctly marks the claim as unsupported. Faithfulness 0.33 for an
answer that got the answer right. This is a 2B model with a citation habit:
it has learned to say where information came from, and it says so even when it
only read one place.

**The one real factual failure is a containment inversion.** "How is SCP-999
contained?" scores faithfulness 0.20, and this one is not a meta-claim. The
source says SCP-999 *is allowed to roam the facility* and must stay in its
pen only between 8PM and 9PM, or during emergency lockdowns. The pipeline
answers that it "must be kept within its designated pen at all times and is
not permitted to leave the facility grounds" - the opposite of the rule.
Everything else at the top of the table is retrieval-independent; this one is
the retrieval or the reading, not the phrasing.

**Abstention is good but not perfect.** The 12 abstentions split as **8
out-of-corpus / out-of-series** (6 of the 6 `out_of_series` questions, and 2 of
the 3 `out_of_corpus` ones) and **4 in-corpus** questions the model declined on
its own:

| Declined in-corpus | Why it is a miss |
|---|---|
| "Describe the McConkey case, SCP-426." | The entry is in the corpus; the model should have described it |
| "Is SCP-999 Safe, Euclid or Keter?" | The class is in the header |
| "What happened during the incident involving SCP-096 in 2019?" | The addendum is in the corpus |
| "Between SCP-049 and SCP-682, which one infects humans with a disease?" | Both entries are in the corpus |

The one out-of-corpus question it *did* answer is the opposite failure - "How
do I bake sourdough bread?" came back with a recipe for sourdough.

---

## 9. What the numbers do and do not say

The judge is a different model family from the one that wrote the answers,
which removes the worst bias in the setup - but it does not remove the
judgement itself, and that cuts both ways:

- A judge that is too lenient inflates faithfulness and context precision.
  The numbers here are the *upper* bound of what the pipeline achieves.
- A judge that cannot parse the corpus is equally capable of misunderstanding
  it. Context recall in particular asks the judge to attribute sentences of the
  reference answer to the retrieved context - a reading comprehension task,
  and the SCP corpus is full of clinical, deliberately confusing prose that a
  small model reads worse than a large one does.

What the switch to Gemini bought, concretely:

- **Self-grading is gone.** The old numbers were produced by the same 2B model
  that generated the answers, so they measured the model's opinion of itself.
- **The ceiling moved up.** A stronger judge scores the same pipeline
  differently - usually lower on the metrics that require actually
  understanding the text, because it is less easily fooled.
- **The run became cheap.** One judge call is seconds rather than minutes, so
  the whole eval is minutes instead of hours. The cost moved from CPU time to
  API quota, which is the right trade: the free tier's daily cap is the new
  binding constraint.

Three caveats specific to this setup:

1. **The reference answers are derived from the corpus, not written by a
   human.** That makes them fair to grade, but it also means "context recall"
   partly measures whether the retriever returned the section the question was
   written against - which §7 shows it always does. Context recall is the
   *highest* number here, and the one that says least: it is close to
   tautological given how the reference is built.
2. **The question set is stratified, not random.** The per-type numbers are
   small-sample averages, and `cross_entry` is three questions wide.
3. **Every retrieval question names an SCP id**, so the hybrid vector + BM25
   path is barely exercised. The paraphrase questions it exists for are the
   obvious gap in this evaluation.

---

## 10. Reproducing it

```bash
# the full run (needs GEMINI_API_KEY in .env, and a judge model with quota)
python scripts/run_ragas.py

# a stratified subset - 2 questions of each type
python scripts/run_ragas.py --per-type 2

# generate the answers and stop (no judge calls)
python scripts/run_ragas.py --build-only

# re-score the cached answers - free, the verdicts are cached too
python scripts/run_ragas.py --reuse-samples

# does the judge path work at all?
python scripts/spike_ragas.py
```

Artefacts:

| File | What it holds |
|---|---|
| `data/eval/eval_questions.jsonl` | the 53 labelled questions |
| `data/eval/ragas_samples.json` | every answer, with the context blocks it was given |
| `data/eval/ragas_report.json` | the scores, overall and per type, plus the per-question records |
| `data/eval/ragas_cache/gemini/` | the judge's verdicts, keyed by prompt hash |
| `data/eval/retrieval_report.json` | the retrieval-only metrics (§7) |

Cost, from the last logged run (16 questions): 5 answers generated in 413 s
(42-111 s each), scoring in 1846 s with the free tier pushing back on several
requests. A full 53-question run is roughly an hour of generation and an hour
of judging, and it fits in the free tier only if `JUDGE_MODEL` is a model with
a daily allowance big enough for it.

If a run dies with "daily quota exhausted", point `JUDGE_MODEL` at another
model or wait for the reset - the run is resumable and the verdicts are
cached, so a re-score after the quota returns only pays for what is missing.

---

## 11. What would come next

- **Paraphrase questions with no SCP id** ("the thing that eats memories").
  They are the case the hybrid path exists for, and this eval set does not
  cover them.
- **A bigger question set.** 53 questions written by the person who wrote the
  pipeline is the biggest single limit on every number here.
- **A stronger generator.** The two failures that survive the pipeline are
  both generation failures - the citation habit (SCP-682) and the containment
  inversion (SCP-999) - and both are 2B-model failures rather than pipeline
  failures. A larger local model, or a second pass that checks the answer
  against the context, is the obvious remedy.
- **A judge on a second model family**, so the ceiling can be estimated rather
  than assumed.
