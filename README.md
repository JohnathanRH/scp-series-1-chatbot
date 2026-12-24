# Local RAG demo - SCP Foundation (Series 1)

A naive RAG pipeline over the SCP Foundation Wiki's original series (`SCP-001`..`SCP-999`),
running entirely locally: **Qwen3.5-2B (GGUF)** for generation and **Nomic Embed
Text v1.5** for embeddings, both served by LM Studio.

The design is written up in [`docs/DESIGN.md`](docs/DESIGN.md); this file is how to run
it.

## Setup

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
cp .env.example .env          # optional, the defaults already match LM Studio
```

Start the LM Studio server at `http://127.0.0.1:1234` with **both** models loaded:
`qwen3.5-2b` for chat and `text-embedding-nomic-embed-text-v1.5` for embeddings.

The RAGAS evaluation additionally needs a **Gemini API key**, because the judge
is Gemini rather than the model that wrote the answers (a model grading its
own output flatters itself). Put it in `.env` as `GEMINI_API_KEY=...`; without
one, the eval falls back to the local model as judge. The pipeline itself
never calls out - only the eval does.

## Build the index

```bash
.venv/Scripts/python scripts/build_index.py
```

That runs the whole offline pipeline: scrape the wiki (997 entries, ~30 min at one
request per second), parse each page into named sections, chunk them, embed every
chunk and write the index to `data/index/`.

**The embedding stage takes ~3.5 hours** on a CPU-only machine (~140 tokens/second). It
checkpoints every batch, so if it dies you can just run the same command again and it
resumes. The checkpoint carries a fingerprint of the embedded text, so if the corpus
changed in the meantime the build starts over rather than resuming onto stale vectors.
To work on the pieces separately:

```bash
python scripts/build_index.py --scrape-only   # fetch the pages only
python scripts/build_index.py --parse-only    # parse the cached pages
python scripts/build_index.py --limit 20      # small run for testing
python scripts/build_index.py --no-scrape     # reuse the raw cache
python scripts/build_index.py --no-parse      # reuse the parsed .txt files
python scripts/build_index.py --ids 002,173   # only these entries
python scripts/build_index.py --index-dir d   # write the index somewhere else
```

## Use it

```bash
python main.py --chat                          # interactive chat
python main.py --ask "What is SCP-002?"        # one question
python main.py --retrieve-only "how is it contained?"   # show retrieval only
python scripts/run_eval.py                     # retrieval metrics on the eval set
python scripts/run_eval.py --generate          # + answers (slow)
python scripts/check_generation.py             # eyeball a few answers and their citations
python scripts/run_ragas.py --per-type 2       # RAGAS: judge the answers
python scripts/spike_ragas.py                  # does the RAGAS judge path work?
```

A question takes roughly **90 seconds** on this hardware, and the answer streams in
as it is produced, with the source sections listed underneath.

`run_ragas.py` scores the answers with [RAGAS](https://docs.ragas.io): is the
answer grounded in the retrieved context (faithfulness), does it address the
question (answer relevancy), and was the retrieved context the right context
(context precision / recall). The judge is Gemini, not the model that wrote
the answers - a model grading its own output flatters itself - so it needs
`GEMINI_API_KEY` in `.env`. The generated answers are cached in
`data/eval/ragas_samples.json`, so a re-score is cheap:

```bash
python scripts/run_ragas.py --reuse-samples    # re-score without regenerating
python scripts/run_ragas.py --per-type 1       # one question of each type
python scripts/run_ragas.py --build-only       # generate the answers, stop
```

The last full run - all 53 questions, judged by `gemini-3.1-flash-lite`:

| Metric | All 53 | The 41 answered |
|---|---|---|
| context recall | 0.996 | 0.996 |
| context precision | 0.890 | 0.904 |
| faithfulness | 0.837 | 0.873 |
| semantic similarity | 0.830 | 0.844 |
| answer relevancy | 0.746 | 0.944 |

Retrieval is not the problem: the retrieved context contained the reference
answer for essentially every question. The weakness is generation - the model
answers correctly and then adds claims the context does not support ("stated
in both the description and the containment procedures", when only one was
retrieved). See `docs/DESIGN.md` §9 for the numbers, the per-type breakdown
and what they do and do not say. The full write-up of the evaluation - the
question set, the judge, the method, the results and the failure analysis - is
in [`docs/EVAL.md`](docs/EVAL.md).

**One caveat about the free tier.** The Gemini API key in `.env` is a free
one, and the daily allowance is small: some models allow 20 requests a day,
and a full eval needs a few hundred. `JUDGE_MODEL` selects which model
judges, and `JUDGE_MIN_INTERVAL` paces the requests. If a run dies with
"daily quota exhausted", point it at another model or wait for the reset -
the run is resumable and the verdicts are cached, so a re-score after the
quota returns only pays for what is missing.

See `docs/DESIGN.md` §9 for what each metric means and what it cost to measure.

## Tests

```bash
python -m pytest tests/
```

The unit tests cover the parser, the chunker, the tokenizer, the retrieval fusion and
the index checkpointing. They need no models and no index, so they run in a second.

## Results

Retrieval over the full Series 1 index (6 765 chunks, 4 826 parents, 997 entries),
53 labelled questions:

| Metric | Value |
|---|---|
| recall@parents | **1.000** (44/44 retrieval questions) |
| MRR | **1.000** |
| section recall | **1.000** |
| by question type | 1.000 for id_lookup, containment, description, object_class, addendum, cross_entry |

The remaining nine questions are out-of-corpus or out-of-Series-1; they are scored
on abstention instead, and the model declines **eight of the nine** - the ninth,
"How do I bake sourdough bread?", comes back with a recipe.

Read that with the caveat it deserves: the eval set is small and was written by the
same person who wrote the pipeline, so 1.000 means "no known failures on 53
questions". Also, every retrieval question names an SCP id, so the hybrid vector +
BM25 path is barely exercised - the paraphrase questions it exists for are not yet
covered well. See `docs/DESIGN.md` §8d.

## Pipeline

![RAG pipeline](docs/d2/pipeline.svg)

Source: [`docs/d2/pipeline.d2`](docs/d2/pipeline.d2) - render with
`d2 docs/d2/pipeline.d2 docs/d2/pipeline.svg`.

Ingest (offline, ~3.5h on CPU): scrape `scp-series` -> cache raw HTML -> parse into
named sections -> small-to-big chunk (~250-word children, section parents) -> embed
with Nomic -> two indexes (FAISS cosine + BM25).

Query (online, ~90s on CPU): embed the question -> retrieve from both indexes ->
fuse with RRF -> map child chunks back to parent sections -> prompt Qwen3.5-2B ->
stream the answer with citations.

## Chunk data model

![Chunk data model](docs/d2/chunk-schema.svg)

Source: [`docs/d2/chunk-schema.d2`](docs/d2/chunk-schema.d2).

## Hardware notes (measured on this machine)

AMD Ryzen 3 3250U, 6 GB RAM, **no GPU** (Vulkan offload crashes the LM Studio
server). Consequences baked into the design:

- Embeddings run at ~140 tok/s, so the Series 1 index takes ~3.5 hours to build. Run it
  in the background, with checkpointing.
- The chat model emits thinking tokens before answering. **`reasoning_effort="none"`
  switches that off** - it is the difference between a ~90 second answer and a ~9
  minute one. Set `REASONING_EFFORT` in `.env` to change it.
- LM Studio does **not** apply Nomic's `search_document:` / `search_query:` task
  prefixes - the client has to add them (`app/embeddings.py`).
- Nomic's output vectors are already L2-normalised, so FAISS `IndexFlatIP` is cosine.

See `docs/DESIGN.md` §0 for the full measurement table and §8b for the wiki parsing
quirks the scraper has to handle.
