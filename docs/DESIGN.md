# SCP Foundation RAG - Naive RAG Pipeline (Phase 1 Design)

Status: implemented (see §7 for the file layout and §8 for the build plan).
Stack: Python + LangChain + FAISS + rank_bm25, all inference local via LM Studio.

Diagrams (source in `docs/d2/`, rendered SVG committed alongside):

- `docs/d2/pipeline.svg` - the end-to-end pipeline: ingest, query, and the eval loop.
- `docs/d2/chunk-schema.svg` - the document -> section -> child chunk -> embedding
  data model.

---

## 0. Measured environment (why the numbers below are what they are)

Everything was measured on the actual box, not assumed:

| Fact | Measured | Consequence |
|---|---|---|
| Hardware | AMD Ryzen 3 3250U (2C/4T, ~2.2GHz), 6GB RAM, **no CUDA GPU** | All inference is CPU-bound |
| `qwen3.5-2b` | Q4_K_M, loaded ctx **8192** (model max 262144) | Prompt must stay well under 8192 |
| `text-embedding-nomic-embed-text-v1.5` | nomic-bert Q4_K_M, loaded ctx **2048**, dim **768** | Chunks must fit ~2048 tokens |
| Embedding throughput | **~140 tok/s**, ~0.45 chunks/s at ~300 words/chunk; batch size does **not** help (LM Studio processes sequentially) | Index build is the dominant cost: ~3.5h for 999 entries |
| Chat (cold, 800-word context) | timed out at 180s | Model load + prefill is expensive; context must be small |
| Chat latency model | **prefill ~11 tok/s, decode ~3.5 tok/s** (CPU-bound) | Every retrieved token in the context costs ~0.09s; every generated token costs ~0.29s |
| Reasoning | `qwen3.5-2b` emits **thinking tokens by default** - with `max_tokens=200`, 196 tokens went to reasoning and the visible answer was **empty** | `max_tokens` must clear ~450, or the answer is truncated away |
| **Reasoning toggle** | **`reasoning_effort: "none"` works** - it is the parameter name that matters. Six other spellings (`reasoning:{effort:none}`, `chat_template_kwargs`, `/no_think`, ...) were all silently ignored | Thinking off: **0 reasoning tokens**, a query with real context answers in **93s** instead of ~9 min |
| GPU acceleration | **none available** - `lms load --gpu max` crashed the llama-server (Vulkan offload unsupported on this iGPU) | CPU-only is a hard constraint; every perf number below is CPU-bound |
| Nomic task prefixes | **LM Studio does NOT apply them** - raw vs `search_document:`-prefixed vectors differ (cos 0.927, not 1.0) | We must inject prefixes ourselves |
| Nomic output vectors | already **L2-normalised** (norm = 1.0) | FAISS `IndexFlatIP` == cosine, no manual normalisation needed |
| Model switch cost | embedding right after a chat call took **0.4s** | Both models stay resident in LM Studio - no reload penalty, no need to order calls |

Key follow-up (resolved): switching between the chat model and the embedding model
does **not** trigger a reload - an embedding call issued straight after a chat
completion returned in 0.4s. Both models stay resident, so the pipeline can interleave
embedding and generation in any order.

---

## 1. Decisions taken (from design Q&A)

| Question | Decision |
|---|---|
| Corpus scope | **Series 1 only** (`SCP-001` .. `SCP-999`), no Tales |
| Document representation | **Section-aware** - `Item #`, `Object Class`, `Special Containment Procedures`, `Description`, `Addendum`, ... parsed into named sections |
| Retrieval | **Hybrid**: FAISS cosine (Nomic) + BM25, fused with **Reciprocal Rank Fusion** |
| Nomic prefixes | **Our client layer** adds `search_document:` / `search_query:` (verified LM Studio does not) |
| Chunking | **Small-to-big**: ~250-word child chunks for retrieval, whole parent section for LLM context |
| Chunk metadata | **Header line prepended to every chunk**: `SCP-002 - The "Living" Room | Special Containment Procedures` |
| Abstention | **Prompt-level only** - always retrieve top-k, let the model say "I don't know" |
| Evaluation | **Labelled test set** (~50 questions, expected SCP id + expected section) to tune chunk size, k, and fusion weights |
| Reasoning / latency | **`reasoning_effort="none"`** - the model's thinking trace is switched off, so a query answers in ~90s instead of ~9 min |
| GPU | **None** - Vulkan offload crashes the server, so CPU-only is a hard constraint |

---

## 2. Scraping: wiki -> txt

### 2.1 Source of truth

`https://scp-wiki.wikidot.com/scp-series` contains the list of links for the original
series: `/scp-001` ... `/scp-999`, plus a link to the Tales edition (excluded) and
misc pages (excluded). Verified: 1016 unique links on that page, of which 999 are
numbered SCP entries.

We do **not** hardcode the list - the scraper reads the index page, filters hrefs
matching `^/scp-\d{3}$`, and sorts numerically. This keeps it correct if entries are
added/removed and gives a natural place to spot deleted entries.

### 2.2 Politeness and resumability (wikidot is a volunteer-run wiki)

- **1 request/second**, sequential, with jitter. 999 pages ~= 25 minutes.
- Custom `User-Agent` identifying the project (`scp-series-1-chatbot/0.1 (educational)`).
- Exponential backoff + honour `Retry-After` on 429/5xx.
- **Raw HTML is cached to `data/raw/scp-NNN.html` on success.** Re-running skips files
  that already exist, so the scrape is fully resumable and re-parsing is free.
- Never re-fetch a page we already have.
- Use **`requests`** for the fetch, not `urllib`: this box's Python has no CA bundle
  for `urllib` (SSL `CERTIFICATE_VERIFY_FAILED`), while `requests` bundles `certifi`.
  `requests` goes into `requirements.txt`.

### 2.3 Parsing

Extract `div#page-content`, then remove noise:

| Noise | Why it hurts |
|---|---|
| Rating module (`rating:+2554+x`) | Pure noise in the embedding |
| Footnotes block | Noise, and it breaks the section split |
| License / tags / "Edit this page" footer | Noise |
| `view Mulhausen Report docid:00.023.603` link wrappers | Link chrome, but the *content* they reveal is kept |
| `<div class="collapsible-block">` chrome | Wikidot markup noise |

Then split the remaining body into **sections**. Wikidot renders section labels either
as a bold lead-in (`<strong>Special Containment Procedures:</strong>`) or as a heading
(`<h2>`). Both are recognised; a lead-in starts a new section, and its label is
stripped from the text.

Recognised section labels (case-insensitive, trailing colon optional - the exact
set is `LABEL_PATTERNS` in `app/parser.py`):

```
Item #, Object Class, Containment Class, Containment Procedures (also
Provisional / Temporary / Additional / Revised ...), Description, Addendum,
Appendix, Recovery (Log), Background, Note, Update, Log (Interview / Experiment /
Test / Incident / Recovery Log), Discovery Report, Revision History,
Cross Reference, Notes, Lore
```

Everything not matching a known label is appended to the current section (this is what
catches narrative-style entries that have no formal sections at all).

### 2.4 Output format: one `.txt` per entry

`data/scp/scp-002.txt`:

```
SCP-002: The "Living" Room
Source: https://scp-wiki.wikidot.com/scp-002
Object Class: Euclid

## Special Containment Procedures
SCP-002 is to remain connected to a suitable power supply at all times...

## Description
SCP-002 resembles a tumorous, fleshy growth...

## Addendum
...
```

Why plain text and not JSON/JSONL:

- Human-inspectable and diffable - we can spot a bad parse immediately.
- Re-parsing (changing the section regex, fixing a noise pattern) is free, because the
  raw HTML cache is still on disk.
- The loader in `app/document_loader.py` reads it back and re-derives structure, so
  the `.txt` stays the human contract and the parser stays swappable.

The `Object Class` is lifted to the header (it is one line - a whole "chunk" of its own
would be noise), and is also re-attached to every chunk header.

### 2.5 Metadata kept per entry

`scp_id`, `title`, `object_class`, `section_names[]`, `url`, `word_count`.
Stored alongside the txt in `data/scp/manifest.json` so the indexer does not need to
re-derive it and so the eval harness can look up ground truth.

---

## 3. Chunking: small-to-big

SCP entries have wildly uneven section sizes - `Object Class` is one line while
`Special Containment Procedures` can run 600+ words. A single fixed chunk size either
starves the LLM or dilutes the embedding.

### 3.1 Two-level structure

```
Entry (SCP-002)
  |-- Section "Special Containment Procedures"   <- PARENT  (LLM context unit)
  |     |-- child chunk A   (~250 words, embedded + retrieved)
  |     |-- child chunk B   (~250 words, embedded + retrieved)
  |-- Section "Description"                      <- PARENT
        |-- child chunk C
```

- **Parent**: one wiki section, capped at ~350-400 words (a section longer than that
  is split into consecutive ~400-word parents). This is what gets pasted into the
  prompt. The cap is a *latency* budget, not a fit-in-context budget - see §5.1.
- **Child**: ~250 words (~340 tokens), sentence-boundary aligned, ~50 words of overlap
  between adjacent children *within* a parent.

The overlap matters: SCP facts are split across sentences ("It requires two keys. The
keys are held by..."). A 50-word stride keeps the referent with the fact.

### 3.2 Chunk text that gets embedded

```
search_document: SCP-002 - The "Living" Room | Object Class: Euclid | Special Containment Procedures
<child body>
```

- The `search_document: ` prefix is mandatory for Nomic and is added by our embedding
  wrapper, not baked into the stored text.
- The header is part of the embedded text on purpose: it makes the *title* and the
  *object class* searchable. "Which SCPs are Keter class and involve blood rituals?"
  becomes findable through the header even when the body never says "Keter".
- The same header is prepended to the text handed to the LLM, so the 2B model can
  attribute the answer and cite the source.

### 3.3 Why not the alternatives

| Option | Verdict |
|---|---|
| Semantic chunking (split on embedding-similarity dips) | Rejected: needs a second embedding pass over the whole corpus. On a 140 tok/s CPU that doubles a 4-hour index build for a ~10% gain we cannot even measure without the eval set. |
| Uniform fixed-size chunks (the template's approach) | Rejected: straddles section boundaries, so a chunk may contain the end of containment procedures and the start of description, and the LLM gets context with no attribution. |
| One chunk per section, no children | Rejected: a 600-word containment section dilutes the embedding and is too long for a 2B model with a small context budget. |
| ~100-word children with no parent | Rejected: fragments like "It requires two keys." are unanswerable without the parent. |

---

## 4. Retrieval: hybrid vector + BM25 with RRF

### 4.1 Why hybrid

Nomic's weakness on this corpus is rare proper nouns: `SCP-173`, `Mulhausen`,
`Keter`, `Göltz`, `Site-19`. A pure semantic search blurs those across thousands of
entries. BM25 nails them; the vector side handles paraphrases ("the thing that eats
memories" -> SCP-3008-ish phrasing). RRF merges them without needing score
calibration between two incomparable scales.

### 4.2 Query flow

```
question
  |
  +-- exact SCP-id fast path: /scp-\d+/ in the question -> fetch that entry's sections
  |       directly, skipping retrieval entirely. ("What is SCP-002?")
  |
  +-- BM25 over child chunks              -> rank list R_bm25
  +-- FAISS cosine over child chunks      -> rank list R_vec
  |
  +-- RRF: score(c) = sum over both lists of 1/(60 + rank(c))
  +-- take top 50 children from each list, fuse, keep top 24
  +-- map children -> parent sections, dedupe, keep top 3 parents
  +-- build context: header + parent body for each of the 3 parents
  +-- prompt Qwen3.5-2B
```

- **k = 3 parents** in the prompt. At ~350 words each that is ~1050 words ~= 1400
  tokens - inside the 8192-token loaded context, and ~125s of prefill. k is a
  *latency* knob first and a recall knob second; final k is tuned on the eval set.
- The **exact-id fast path** is the single highest-value cheap trick here: a large
  share of real SCP questions name the entry, and those must never be answered from a
  semantically-similar neighbour.
- **The deep lists are deliberate.** Each retriever returns its top 50
  (`RETRIEVE_TOP_K`), and RRF fuses them down to 24 children (`TOP_CHILDREN`)
  before they are mapped to parents. The cost of the deep lists is CPU only;
  the cost of a shallow one is a missed section.
- **Diversity caps apply to both levels.** At most 3 children per parent and 6
  per entry (`MAX_CHILDREN_PER_PARENT`, `MAX_CHILDREN_PER_ENTRY`), and at most
  2 of the 3 final parents from the same entry (`MAX_PARENTS_PER_ENTRY`) - so
  one long entry cannot fill the whole context.
- BM25 tokenizer (`app/tokenizer.py`): lowercase, split on non-alphanumerics,
  drop a small stopword list ("what", "how", "tell", "me", ...), keep `scp-173`
  intact as one token and additionally index `scp` + `173` so both "SCP-173" and
  "173" hit.

### 4.3 Calibration

The chosen policy is prompt-level abstention (no hard threshold), but we still **log
the top fused score and the raw cosine for every query**. The labelled eval set then
lets us answer empirically:

- What cosine do true matches sit at vs. distractors? (measured on this corpus, raw
  unrelated pairs were ~0.48 vs ~0.93 for prefix-perturbed identical text)
- Is k=3 the right number of parents, or does the 2B model miss answers that 4 would
  catch?
- Does the BM25 side actually change the top-1 for ID-like questions?

If the score distributions separate cleanly we can add a floor later without changing
the architecture.

---

## 5. Generation

### 5.1 The prompt budget is the real constraint

Measured on this box: a 1 899-token prompt took **286s** end to end, a 709-token prompt
**172s**. Solving across those points gives **prefill ~11 tok/s**; a 570-token
completion (552 of them reasoning) took 160s, i.e. **decode ~3.5 tok/s**. The numbers
are noisy - the CPU is a 15W mobile part and both models sit in 6GB of RAM - but the
order of magnitude is stable.

Prompt length *and* output length are therefore both expensive, and this is a latency
budget, not a context-window budget (8 192 tokens are loaded and mostly unused).
With thinking **off** (see 5.2) the picture is:

| Component | Tokens | Approx. cost |
|---|---|---|
| System prompt | ~150 | ~14s prefill |
| 3 parent sections @ ~350 words | ~1400 | ~125s prefill |
| Question | ~30 | ~3s |
| Answer | ~90 | ~25s decode |
| **Total** | | **~1.5-3 min** |

Measured end to end: a real question over three parent sections took **93s** with
reasoning off, and **~9 minutes** with it on. The parent cap is **~350-400 words** and
k starts at **3** for the same reason - latency first, recall second. The eval set
will tell us whether 3 parents lose answers that 4 would catch; if they do, we accept
the extra minute.

Practical consequence: **stream the answer** (`stream: true`) and print tokens as they
arrive, so a minute of prefill reads as progress rather than a hang.

### 5.2 The model is a reasoning model - and it can be switched off

`qwen3.5-2b` answers with **thinking tokens enabled by default**. Measured: with
`max_tokens=64`, all 64 tokens went to reasoning (`reasoning_tokens: 62`) and the
response came back **empty**; with `max_tokens=200`, 196 tokens went to reasoning and
the answer was still empty; with `max_tokens=1024` over a full RAG context, the
thinking trace consumed the entire budget and the answer came back **empty again**.

**Toggle attempts, all measured against the live server:**

| Attempt | Result |
|---|---|
| `chat_template_kwargs={"enable_thinking": false}` | Ignored - still 196/200 reasoning tokens |
| `chat_template_kwargs={"enable_reasoning": false}` | Ignored |
| `reasoning={"effort": "none"}` (nested form) | Ignored |
| `reasoning={"budget": 0}` | Ignored |
| `/no_think` appended to the user message | Ignored |
| "Do not explain your reasoning" in the prompt | Partially effective at best |
| **`reasoning_effort: "none"` (flat parameter)** | **Works** - 0 reasoning tokens, correct answer, 10s |

The parameter name is the whole trick: LM Studio forwards OpenAI's flat
`reasoning_effort` field, not the nested `reasoning: {effort: ...}` object. LangChain
exposes it as a first-class `ChatOpenAI(reasoning_effort=...)` field.

**Decision (implemented): `reasoning_effort="none"` by default**, configurable via
`REASONING_EFFORT` in `.env` (`none`, `low`, `medium`, `high`). Consequences:

- A query with real context answers in **~90s** instead of ~9 minutes.
- The answer is no longer at risk of being truncated away by a runaway thinking trace.
- The streaming path still handles `reasoning_content`, so setting
  `REASONING_EFFORT=medium` restores the thinking trace and the CLI shows it live.
- `CHAT_MODEL` stays env-configurable, so swapping in a non-reasoning 2B instruct
  GGUF later is a one-line `.env` change with no code edits.

### 5.3 Latency mitigations (all cheap, all local)

1. **Stream everything.** `stream: true` on the chat call; print `reasoning_content`
   as a live "thinking" indicator (empty while `REASONING_EFFORT=none`) and `content`
   as the answer.
2. **Cache query embeddings** in a dict keyed by the question string - repeated
   questions skip the embedding call (~1-2s each).
3. **Cache answers** keyed by (question, context hash) - a demo/eval loop re-asking the
   same 50 questions should not re-pay 90 seconds 50 times.
4. **Keep the context small.** k=3 parents of ~350 words, not k=6 of 600. Prefill is
   the cost we control directly.
5. **Never rebuild the index at query time** - the index is built once, checkpointed,
   and memory-mapped from disk.

### 5.4 Prompt contract

- Model `qwen3.5-2b`, temperature 0, `max_tokens=1024`. With the thinking trace
  switched off (§5.2) that is ample for a 3-sentence answer; with the trace back
  on, the model needs ~450 of those tokens for the reasoning before it emits an
  answer at all.
- System prompt: answer **only** from the context; cite the SCP id and section for
  every claim; if the context does not contain the answer, reply exactly
  `I don't know.` and do not speculate.
- Context is presented as a list of labelled blocks so the model can cite:
  `[SCP-002 - The "Living" Room | Special Containment Procedures] ...`
- The corpus is Series 1 only, so the system prompt states that, so the model does not
  try to answer about SCP-2000-something it cannot see.

---

## 6. Evaluation set

`data/eval/eval_questions.jsonl` - 53 questions, one JSON object per line:

```json
{"q": "What is the object class of SCP-002?", "expect_scp": "SCP-002", "expect_sections": ["object class"], "type": "object_class", "expect_keywords": ["euclid"]}
```

The `type` field is what the harness dispatches on, and it drives both
phases: the retrieval phase scores the types that have an expected entry,
and the RAGAS phase splits the reference metrics from the ones that need no
reference.

| `type` | n | What it tests |
|---|---|---|
| `id_lookup` | 10 | "What is SCP-173?" - the exact-id fast path |
| `containment` | 10 | "How is SCP-002 contained?" - section-aware chunking |
| `object_class` | 10 | "What is the object class of SCP-002?" - the class is in the header, not a section |
| `description` | 6 | "Describe SCP-122." - narrative sections |
| `out_of_series` | 6 | SCP-3008, SCP-1048, SCP-1499, SCP-2317, SCP-3999, SCP-400-J - outside a Series-1 corpus, so abstention is the right answer |
| `addendum` | 5 | "What was added in the addendum to SCP-100?" - numbered addenda |
| `cross_entry` | 3 | "Which of these two SCPs infects humans?" - comparison across entries |
| `out_of_corpus` | 3 | "Who won the 2022 FIFA World Cup?" - nothing to retrieve at all |

Every *retrieval* question names an SCP id, and the nine out-of-corpus /
out-of-series questions carry a null `expect_scp` - the out-of-series ones
name an entry in the text (`What is SCP-3008?`) but there is nothing in the
corpus to expect, so they are scored on abstention instead. That split is
why the retrieval metrics cover 44 of the 53 questions. The main coverage gap
is that no question is a pure paraphrase - see §8d.

Retrieval metrics: **recall@parents** (is the expected SCP among the retrieved
parents), **MRR**, and **section recall** (did the expected *section* come
back, not just the entry). Answer scoring, when `--generate` is passed, is a
keyword check plus an abstention check.

This is what "calibration" actually means in practice - we tune chunk size, child
overlap, k, and fusion weights against it instead of by intuition.

---

## 7. File layout (as implemented)

```
app/
  config.py            model IDs, paths, and every tunable from the tables above
  models.py            Section / Entry / Parent / Child dataclasses
  scraper.py           index page + entry pages -> data/raw/*.html (resumable)
  parser.py            raw HTML -> named sections (+ index page -> titles)
  document_loader.py   .txt <-> Entry, chunk building, manifest
  chunker.py           small-to-big chunking
  embeddings.py        Nomic wrapper that injects the task prefixes
  tokenizer.py         BM25 tokenisation (keeps "scp-173" whole and split)
  vector_store.py      FAISS IndexFlatIP + BM25 + chunk/parent payloads
  retrieval.py         hybrid search, RRF, diversity caps, SCP-id fast path
  rag_chain.py         prompt + streaming generation
  ragas_eval.py        RAGAS wiring: judge LLM, reference answers, metrics
main.py                CLI: --build / --chat / --ask / --eval / --retrieve-only
scripts/
  build_index.py       scrape -> parse -> chunk -> embed -> persist
  run_eval.py          retrieval metrics (+ optional answer scoring)
  run_ragas.py         RAGAS: collect answers, then score them
  check_generation.py  eyeball a few answers and their citations
  spike_ragas.py       smoke test: does the judge path work at all
  probe_judge.py       timing of one judge call
  probe_judge_modes.py which structured-output modes LM Studio accepts
tests/
  test_parser.py       the wiki markup, section labels, index titles
  test_chunker.py      windows, parents, the .txt round trip, the tokenizer
  test_retrieval.py    the fast path and the RRF fusion
  test_ragas.py        reference answers, abstention, question selection
  test_ragas_judge.py  the Gemini judge: schema, payload, quota handling
  test_vector_store.py checkpointing and the stale-checkpoint guard
data/
  raw/scp-NNN.html     raw HTML cache (resumable)
  scp/scp-NNN.txt      parsed sections
  scp/manifest.json    entry metadata + object classes
  eval/eval_questions.jsonl
  eval/ragas_samples.json   the generated answers + retrieved contexts
  eval/ragas_report.json    the RAGAS scores
  eval/ragas_cache/         the judge's cached verdicts (one dir per provider)
  index/               vectors.npy, faiss.index, chunks.pkl, parents.pkl, bm25.pkl
docs/
  DESIGN.md            this file
  EVAL.md              the RAGAS evaluation: process, method, results
  d2/pipeline.d2       D2 source - end-to-end pipeline (both phases + eval loop)
  d2/pipeline.svg      rendered
  d2/chunk-schema.d2   D2 source - document/chunk data model
  d2/chunk-schema.svg  rendered
```

Rendering the diagrams (the `d2` CLI is the real one; `d2-svg` ships with the npm
package and is enough for a quick check):

```bash
npm install -g @terrastruct/d2
d2 docs/d2/pipeline.d2 docs/d2/pipeline.svg
```

### Commands

```bash
python scripts/build_index.py                # everything (scrape, parse, embed)
python scripts/build_index.py --scrape-only  # fetch pages, stop
python scripts/build_index.py --parse-only   # parse the cache, stop
python scripts/build_index.py --limit 20     # small run for testing
python scripts/build_index.py --no-scrape    # reuse the raw cache
python scripts/build_index.py --no-parse     # reuse the .txt files
python scripts/build_index.py --ids 002,173  # only these entries
python scripts/build_index.py --index-dir D  # write the index somewhere else
python main.py --chat                        # interactive
python main.py --ask "What is SCP-002?"
python main.py --retrieve-only "how is it contained?"
python scripts/run_eval.py                   # retrieval metrics
python scripts/run_eval.py --generate        # + answers (slow)
python scripts/run_ragas.py --per-type 2     # RAGAS: 2 questions of each type
python scripts/run_ragas.py --reuse-samples  # re-score the cached answers
python scripts/spike_ragas.py                # does the RAGAS judge path work?
python -m pytest tests/                      # unit tests (no LM Studio needed)
```

The embedding stage checkpoints every batch to `data/index/`, so a crashed
3.5-hour build resumes where it stopped. The checkpoint carries a fingerprint of the
embedded text, so a build whose corpus changed in any way starts over rather than
resuming onto vectors that no longer line up with the chunks.

---

## 8. Build plan (ordered)

1. `scraper.py` + `parser.py` -> `data/scp/*.txt`. Verify by eye on ~10 entries.
2. `chunker.py` + `embeddings.py`. Embed a smoke set, check cosine sanity.
3. `vector_store.py` (FAISS + BM25) + `retrieval.py`. Check recall on the eval set
   *before* the LLM is in the loop - retrieval quality is separable from generation.
4. `rag_chain.py` + prompt. Then tune.
5. Full index build. **Cost estimate from measurements:** sampled entries average
   ~1 045 words (~1.4M tokens for 999 entries); children add ~20% overlap overhead ->
   ~1.7M tokens at the measured 140 tok/s = **~3.5 hours**. Run it in the background
   with checkpointing every ~100 chunks, and resume rather than restart.

**What the build actually produced** (Series 1, 997 entries):

| | |
|---|---|
| Entries parsed | 997 (of 998 indexed; `scp-161` is a 404) |
| Corpus size | 953k words, no leftover markup, every entry with sections |
| Parents (context units) | 4 826 |
| Child chunks (embedded) | 6 765 |
| Embedding rate | ~0.5 chunks/s -> **~3.5 hours** |

## 8b. Implementation notes (things the wiki taught us the hard way)

Six quirks of the SCP wiki that the parser has to handle. All were found by
inspecting the parsed corpus, not by reading the format docs:

1. **The colon moves.** Section labels appear as `<strong>Description:</strong>` *and*
   as `<strong>Description</strong>:`. The second form (105 entries) silently lost its
   section - SCP-884 parsed as having no sections at all. The label regex accepts both,
   and the form with no colon at all.
2. **Section names repeat.** 80 entries repeat a label (a second "Description", a
   second "Addendum"). Parent ids are derived from the label, so they have to be made
   unique (`SCP-004::Description #2`) or one section silently shadows the other in the
   parent lookup.
3. **The index page is the only place titles live.** An entry page's `<title>` tag is
   just "SCP-002 - SCP Foundation"; the real name ("The \"Living\" Room") appears only
   in the `scp-series` list. So the titles are parsed from the index page and joined to
   the entry pages by id.
4. **`scp-161` is a 404.** It is listed in the index but the page does not exist. The
   scraper logs it as a failure and the parser skips it. SCP-902 is not listed on the
   index page at all - **997 of the 998 indexed entries** end up in the corpus.
5. **Bold markers nest.** Eleven entries wrap the section label in two nested
   `<strong>` tags, so the label sits between two marker characters instead of one.
   The label regex accepts runs of markers, and the label has to span the whole bold
   element - otherwise a bold "Note" in the middle of a sentence starts a section.
6. **Some titles are wrapped in markup.** `SCP-055` is listed as
   `SCP-055 - <span>[unknown]</span>`, so a regex that reads the title as plain text
   sees an empty title and **drops the entry from the corpus**. The index parser walks
   the list item by item and strips tags from the title; an entry with no usable title
   keeps its id and gets an empty title. This one bug cost nine entries.

A seventh quirk is about the *old* wiki layout, which ~30 entries still use: the header
is a plain-text block (`Item#: 192`, `Containment Class: safe`, `Level1`) rather than
bold lead-ins. Those labels are rewritten into the bold form before parsing, and
"Containment Class" is treated as the object class - which is what it is.

### 8c. Three things the evaluation caught

- The **diversity caps were applied to the child list but not to the parent list**, so
  they had no effect at all on what reached the prompt. They are now applied to both,
  and a parent is scored by its *best* child (plus a small bonus for further matching
  children). Summing instead let a parent that happens to have several mediocre
  children outrank the one best match - which is exactly how the right answer got
  pushed out of the context.
- The **exact-id fast path filled the whole context with parts of one long section**.
  SCP-100's Description runs to three parents, so "How is SCP-100 contained?" and
  "What was added in the addendum to SCP-100?" both retrieved three Description parts
  and never the containment procedures or the addendum. The fast path now groups
  parents by section and takes one part per section before taking a second part of
  any section. It also reads the *focus* of the question - "contained" wants the
  containment procedures, "addendum" wants the addendum, an object-class question
  wants the class - and puts that section first. Token overlap alone is a poor proxy
  for this: a question rarely uses the entry's own words, so overlap ranks the
  addenda of SCP-049 above its description.
- The **eval set referenced eight entries outside Series 1** (`SCP-3008`, `SCP-1048`,
  `SCP-1499`, `SCP-1562`, `SCP-1770`, `SCP-2317`, `SCP-3999`, `SCP-400-J`). A
  Series-1-only corpus cannot answer those, so they counted as retrieval misses. They
  are now a separate question type (`out_of_series`) and are scored on abstention
  instead. Six of the eight survive in the current eval set - `SCP-1562` and
  `SCP-1770` were dropped - and they are the `out_of_series` row of §6. Several
  `expect_keywords` were also wrong (SCP-096 is Euclid, not Keter; SCP-049 is Euclid;
  SCP-914 and SCP-999 are Safe) and are now grounded in the corpus.

### 8d. Final measured results

Retrieval over the full Series 1 index (6 765 chunks, 4 826 parents, 997 entries),
53 questions:

| Metric | Value |
|---|---|
| recall@parents | **1.000** (44/44 retrieval questions) |
| MRR | **1.000** |
| section recall | **1.000** |
| recall by type | 1.000 for id_lookup, containment, description, object_class, addendum, cross_entry |

The nine out-of-corpus / out-of-series questions are not retrieval questions; they
are scored on abstention in the answer pass. **The model does not decline all
of them** - §9.4's measured run shows it declining 8 of the 9 and answering
"How do I bake sourdough bread?" with a recipe instead. That is a real miss:
the question is outside the archive, and the right answer was "I don't know".

Two caveats worth stating plainly. First, **the eval set is small and was written by
the same person who wrote the pipeline**, so 1.000 means "no known failures on 53
questions", not "the retrieval is perfect". Second, **all 44 retrieval questions name
an SCP id**, so the hybrid path is barely exercised - the questions that do go through
it are the abstention ones, where it retrieves confidently and the model declines.
Real paraphrase questions with no id ("the thing that eats memories") are the case
the hybrid path exists for, and the eval set does not yet cover them well. Adding
paraphrase questions is the obvious next step.

## 9. RAGAS: judging the answers, not just the retrieval

Everything in §6 and §8d measures *retrieval*: did the right section come back.
It says nothing about the answer that came out of the model - whether it is
grounded in the context it was given, whether it addresses the question, or
whether it invents things. RAGAS measures that, so it is worth the cost.

The judge is **Gemini**, not the local Qwen3.5-2B that writes the answers.
That is the single most important decision in this section, and it is not
about cost: a model grading its own output flatters itself. The local 2B
model is still selectable (`JUDGE_PROVIDER=local`), but only to measure how
much the self-judging flattered it - which is a comparison, not a result.

The judge is a *different model family* from the one being graded, and it
sees the same corpus, the same retrieved contexts and the same answers. It
never sees the pipeline, only its output.

### 9.1 What had to be true (all of it measured, none of it assumed)

The Gemini path is much simpler than the local one, because the API enforces
the output shape instead of the model having to get it right:

| Fact | Measured | Consequence |
|---|---|---|
| Gemini's structured output | `generateContent` takes a `responseSchema` and returns conforming JSON | `app/ragas_eval.py` talks to the REST API directly - no instructor adapter, no repair parser, no retry loop to fix malformed JSON |
| Gemini's schema dialect | It takes an OpenAPI 3.0 subset and **rejects** pydantic's `additionalProperties`, `title`, `default`, `$schema`, and does not follow `$ref` | `_gemini_schema()` inlines `$defs` and drops the rejected keys, and marks every property required |
| Gemini is a thinking model | The judge's tasks (is this statement supported? is this context useful?) do not need a trace, and thinking makes every call slower and more expensive | `JUDGE_THINKING_BUDGET=0` sends `thinkingConfig.thinkingBudget = 0`. `-1` lets it think |
| The free tier's daily cap | `gemini-3-flash-preview` allows **20 generateContent requests per day** on the free tier - the run needs two orders of magnitude more. `gemini-4-hydrogen` allows only **5 per minute**, and `gemini-3.5-flash` and `gemini-3.6-flash` are capped at 20 per day. `gemini-3.1-flash-lite` is the outlier: it served **~500 calls** before its daily window closed | The judge model is configurable (`JUDGE_MODEL`). The run in §9.4 used `gemini-3.1-flash-lite`, which is the only model tried with enough daily allowance. Note that `app/config.py`'s built-in default is still `gemini-3-flash-preview` (too small for a full run) - the shipped `.env.example` sets `JUDGE_MODEL=gemini-3.1-flash-lite`, and the `.env` is what actually decides |
| The judge's rate limit | The API says how long to wait ("Please retry in 29.2s") and whether the cap is per-minute or per-day | The API's answer is waited out exactly; requests are paced globally via `JUDGE_MIN_INTERVAL` (13.5s is the value for a 5/min model - the shipped `.env.example` uses 2s, the code default is 0 = no pacing), and a daily cap fails fast - it resets in hours and cannot be waited out |
| The judge's embeddings | The two vector metrics need `embed_query` / `embed_documents` / `embed_text`, and the local Nomic model sits behind the same one-thread LM Studio server that generates the answers | `GeminiEmbeddings` calls the Gemini embedding API instead - a fraction of a second per call against minutes on the local server |

And the facts that were measured against the *local* judge, which still hold
for it and still justify keeping it around as a baseline:

| Fact | Measured | Consequence |
|---|---|---|
| `response_format={"type":"json_object"}` | **Rejected with a 400** by LM Studio (llama.cpp) | `json_object` and tool-calling are out; `json_schema` works, so instructor has to run in `Mode.JSON_SCHEMA` |
| The judge's thinking trace | The same call takes **17 s** with `reasoning_effort="none"` and **does not finish in 10 minutes** with it on | The judge must have the trace switched off, exactly like the pipeline |
| Grammar-constrained decoding | **0.42 tok/s** vs ~3.5 tok/s for plain decoding on this box | JSON out is ~8x more expensive per token than prose out. The dominant cost of the *local* judge |
| Prefill with 4 requests in flight | ~1.15 tok/s each (4 requests share 2 physical cores) | Concurrency does not buy throughput on the local model; it splits it |
| RAGAS's stock prompts | The context-precision prompt carries **~1200 tokens** of Einstein examples; the NLI prompt made the model write **435 tokens** of "reason" for one answer - **19 minutes** for a single faithfulness call | The prompts, not the metric, were the cost. See §9.3 |
| `ragas.metrics.collections` metrics | `evaluate()` refuses them: *"All metrics must be initialised metric objects"* - it dispatches on the old `Metric` base class | Use the legacy classes in `ragas.metrics`; the collections API is only reachable through the `@experiment` decorator |
| What the legacy metrics want | `embed_query` / `embed_documents` (answer relevancy) and `embed_text` (semantic similarity) - none of which RAGAS's own modern provider class has | `app/ragas_eval.py` has a thin adapter over either the Gemini or the local Nomic client |
| `AnswerRelevancy(strictness=3)` | The judge returns **one** question and RAGAS logs *"LLM returned 1 generations instead of requested 3"* | Ask for one. Strictness 3 would triple the generation cost for no extra signal |

### 9.2 The metric set, and what each one is allowed to see

| Metric | Needs a reference? | Question it answers |
|---|---|---|
| `faithfulness` | no | Is every claim in the answer supported by the retrieved context? |
| `answer_relevancy` | no | Does the answer actually address the question? |
| `context_precision` | yes | Was the context we retrieved the context the answer needed? |
| `context_recall` | yes | Did the retrieved context contain the reference answer? |
| `semantic_similarity` | yes | How close is the answer to the reference answer? |

The two passes are separate because the reference metrics are meaningless
without a reference answer, and the abstention questions ("Who won the 2022
World Cup?") have none. So:

- **Pass 1** - `faithfulness`, `answer_relevancy` over every sample.
- **Pass 2** - `context_precision`, `context_recall`, `semantic_similarity`
  over the samples that have a reference answer.

The reference answer is built from the corpus, not from the model's output: it
is the text of the section the question is *about* (`build_reference` in
`app/ragas_eval.py`), trimmed to the sentences carrying the expected keywords.
Taking it from the expected section rather than from whatever the retriever
happened to return is what makes context recall worth measuring - a retriever
that answers a containment question with the Description section scores badly,
which is exactly the failure the fast path used to have.

### 9.3 Terse prompts

RAGAS's prompts carry long worked examples. On this box that is not a detail,
it is the whole cost: the NLI prompt alone took **19 minutes** for one answer,
because the model wrote a paragraph of justification per statement. The
prompts in `app/ragas_eval.py` say the same thing in a few lines and ask for a
reason of a few words. The scoring maths is still RAGAS's - only the wording
changes - and the JSON schema still comes from the metric, so the output shape
is unchanged.

Measured, same request: **205 prompt tokens + 29 output tokens** instead of
405 + 435, and 4 minutes instead of 19.

### 9.3b Two harness bugs that changed the numbers

Both were found by reading the judge's *reasons* rather than its scores, and
both had to be fixed before the numbers meant anything.

**The judge was not seeing what the model saw.** The prompt hands the model
`[header]\ntext` and asks it to cite the label, but the samples recorded
only the bare `text`. The judge therefore could not tell an Addendum from a
Description, and it punished the model for saying which section it had read.
The clearest symptom was the addendum questions scoring 0.400 on context
precision, with the judge explaining "the context does not contain an
addendum section" - about a context that *was* the addendum. The recorded
contexts are now the labelled blocks the model was given: the addendum type
went to **0.600** on context precision, with three of its five questions at
1.000, and the one that had been broken outright (SCP-100, below) went from
0.000 to 1.000.

**Three reference answers were nonsense.** `build_reference` matched section
names *exactly*, so a question expecting "addendum" never found "Addendum A"
or "Addendum 100-A" and fell back to the entry's object class - the
reference for "What was added in the addendum to SCP-100?" was the word
"Euclid". Separately, a cross-entry comparison of two object classes was not
type `object_class`, so it fell through to the same bare-word fallback. Both
are fixed (prefix matching, and recognising the question by what it asks
for rather than by its type), and the reference metrics moved: context
recall for the addendum questions went from 0.767 to 0.967.

The general lesson is worth keeping: a cached sample carries derived fields,
and a derived field that is rebuilt by code has to be rebuilt when that code
changes. Both the contexts and the references are now recomputed from the
corpus on every run rather than trusted from the cache, and the cheap
verdicts in `data/eval/ragas_cache/` make that affordable.

### 9.4 The numbers

The full eval set: **53 questions**, judged by `gemini-3.1-flash-lite`. 41 of
them produced an answer and 12 abstained.

| Metric | All 53 | The 41 answered | What it says |
|---|---|---|---|
| `context_recall` | **0.996** | **0.996** | The retrieved context contained the reference answer, essentially always |
| `context_precision` | **0.890** | **0.904** | The retrieved context was the context the answer needed |
| `faithfulness` | **0.837** | **0.873** | The answer's claims were supported by the retrieved context |
| `semantic_similarity` | **0.830** | **0.844** | The answer said the same thing as the reference |
| `answer_relevancy` | 0.746 | **0.944** | The answer addressed the question |

The `answer_relevancy` split is the interesting one: 0.746 across all 53 but
**0.944** across the 41 that answered. The gap is entirely the abstentions,
and it is the metric working as intended rather than a failure - "I don't
know" does not answer the question, so a correct refusal scores badly on
"does the answer address the question" and well on faithfulness.

The 12 abstentions split as **8 out-of-corpus / out-of-series** (6 of the 6
`out_of_series` questions, and 2 of the 3 `out_of_corpus` ones) and **4
in-corpus** questions the model declined on its own:

| Declined in-corpus | Why it is a miss |
|---|---|
| "Describe the McConkey case, SCP-426." | The entry is in the corpus; the model should have described it |
| "Is SCP-999 Safe, Euclid or Keter?" | The class is in the header |
| "What happened during the incident involving SCP-096 in 2019?" | The addendum is in the corpus |
| "Between SCP-049 and SCP-682, which one infects humans with a disease?" | Both entries are in the corpus |

So the abstention behaviour is good but not perfect: it declines almost
everything outside the archive, and it also declines four things it should
have answered. The one out-of-corpus question it *did* answer is the
opposite failure - "How do I bake sourdough bread?" came back with a recipe
for sourdough.

By question type:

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

Three things are worth reading off this table.

**Retrieval is not the problem.** `context_recall` is 0.996 - the context the
pipeline retrieved contains the reference answer for essentially every
question. That agrees with §8d's retrieval recall of 1.000, from the other
side. The weak numbers are all *generation* numbers.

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
it has learned to say where information came from, and it says so even when
it only read one place.

**The one real factual failure is a containment inversion.** "How is SCP-999
contained?" scores faithfulness 0.20, and this one is not a meta-claim. The
source says SCP-999 *is allowed to roam the facility* and must stay in its
pen only between 8PM and 9PM, or during emergency lockdowns. The pipeline
answers that it "must be kept within its designated pen at all times and is
not permitted to leave the facility grounds" - the opposite of the rule.
Everything else in the top of the table is retrieval-independent; this one is
the retrieval or the reading, not the phrasing.

The run is resumable at every step, because everything it produces is
checkpointed: each answer is written to `data/eval/ragas_samples.json` as
soon as it is generated (merged by question, atomically renamed into place),
and each judge verdict is cached in `data/eval/ragas_cache/`. A machine that
is shut down half way through loses the answer being generated and the judge
calls in flight, and nothing else - `python scripts/run_ragas.py --per-type 2`
picks up where it left off.

One trap worth naming: **RAGAS's default timeout is 180 seconds and its
default retry count is 10.** A judge call on the *local* judge took 250-900
seconds, so with the defaults every call times out and is retried ten times
over - the run does not fail, it just never finishes. `run_ragas.py`
therefore passes `RunConfig(timeout=3600, max_retries=2, max_workers=4)`;
the worker count matches LM Studio's `--parallel 4`, because more workers
than slots just makes the server thrash its KV cache between them.

With Gemini the failure mode is different and worth naming too: the free
tier's **daily** cap. `gemini-3-flash-preview` allows 20 generateContent
requests per day, which a full eval exceeds by two orders of magnitude, and
the API's answer - "retry in 14h56m" - is not something a run can wait out.
`app/ragas_eval.py` tells the daily cap apart from a per-minute rate limit
and fails fast on it, rather than grinding through the retry budget and
recording a NaN.

### 9.5 What the numbers do and do not say

The judge is a different model family from the one that wrote the answers,
which removes the worst bias in the setup - but it does not remove the
judgement itself, and that cuts both ways:

- A judge that is too lenient inflates faithfulness and context precision. The
  numbers below are the *upper* bound of what the pipeline achieves.
- A judge that cannot parse the corpus is equally capable of misunderstanding
  it. Context recall in particular asks the judge to attribute sentences of
  the reference answer to the retrieved context, which is a reading
  comprehension task - and the SCP corpus is full of clinical, deliberately
  confusing prose that a small model reads worse than a large one does.

What the switch to Gemini bought, concretely:

- **Self-grading is gone.** The old numbers were produced by the same 2B
  model that generated the answers, so they measured the model's opinion of
  itself. Gemini is a stronger reader of the same corpus and an unrelated
  model family, which is the closest thing to an independent grade available
  here.
- **The ceiling moved up.** The 2B judge was measurably weak at the reading
  comprehension the reference metrics need (§9.1: 435 tokens of "reason" for
  one statement, 19 minutes for one call). A stronger judge scores the same
  pipeline differently - usually lower on the metrics that require actually
  understanding the text, because it is less easily fooled.
- **The run became cheap.** One judge call is seconds rather than minutes, so
  the whole eval is minutes instead of hours. The cost moved from CPU time to
  API quota, which is the right trade: the free tier's daily cap is the new
  binding constraint (§9.1).

Two more caveats that are specific to this setup:

1. **The reference answers are derived from the corpus, not written by a
   human.** They are the expected section's own text, trimmed to the sentences
   carrying the expected keywords. That makes them fair to grade, but it also
   means "context recall" partly measures whether the retriever returned the
   section the question was written against - which §8d already shows it
   always does. Context recall is the *highest* number here, and it is the
   one that says least: it is close to tautological given how the reference
   is built.
2. **The question set is stratified, not random.** The eval set is the full
   53 questions, but they are not evenly distributed over the types - 10
   `id_lookup`, 10 `containment` and 10 `object_class` against 3
   `cross_entry` - so the per-type numbers are small-sample averages, and
   `cross_entry` is three questions wide.

And the honest one about the whole exercise:

3. **The pipeline's own numbers are better than the judge's.** Retrieval
   recall is 1.000 (§8d). What RAGAS adds is the view from the other side:
   whether the *answer* is grounded, and whether the *context* was the right
   context, which the retrieval metrics cannot see at all.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Index build is ~4h of CPU | Checkpoint per batch, resume on crash, run in background. The checkpoint stores a fingerprint of the embedded text, so a re-parsed corpus can never resume onto stale vectors |
| Model reload thrash between chat and embed | Keep both loaded in LM Studio; batch all embeddings per build step |
| 2B model hallucinating | Prompt-level abstention + citation requirement + eval set to measure |
| Wikidot rate limiting / outage | 1 req/s, retries with backoff, resumable cache |
| Parser misses odd entry formats (joke entries, no-sections narratives) | Fallback: unstructured entries become a single section, then chunked normally; spot-check the parse report (section counts per entry) |
