# SCP Foundation RAG - Naive RAG Pipeline (Phase 1 Design)

Status: design agreed, not yet implemented.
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
| Reasoning | `qwen3.5-2b` emits **thinking tokens by default** - with `max_tokens=200`, 196 tokens went to reasoning and the visible answer was **empty**; no API flag disables it | `max_tokens` must clear ~450, and the trace is streamed as a "thinking" indicator |
| GPU acceleration | **none available** - `lms load --gpu max` crashed the llama-server (Vulkan offload unsupported on this iGPU) | CPU-only is a hard constraint; every perf number below is CPU-bound |
| Working call shape | `max_tokens=1024` -> 442 completion tokens (409 reasoning + 33 answer), correct answer, **110s** | `max_tokens` must clear ~450 for the model to finish thinking *and* answer |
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
| Reasoning / latency | **Keep the model's thinking on, stream it**, accept ~4-5 min per query on this CPU |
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

Recognised section labels (case-insensitive, trailing colon optional):

```
Item #, Object Class, Special Containment Procedures, Description, Addendum,
Appendix, Recovery, Note, Update, Log, Interview Log, Experiment Log,
Containment Procedures, Background, Addendum 1, Revision History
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
  +-- take top 12 children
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
- BM25 tokenizer: lowercase, split on non-alphanumerics, but keep `scp-173` intact as
  one token and additionally index `scp` + `173` so both "SCP-173" and "173" hit.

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
budget, not a context-window budget (8 192 tokens are loaded and mostly unused):

| Component | Tokens | Approx. cost |
|---|---|---|
| System prompt | ~150 | ~14s prefill |
| 3 parent sections @ ~350 words | ~1400 | ~125s prefill |
| Question | ~30 | ~3s |
| Reasoning (fixed cost) | ~410 | ~120s decode |
| Answer | ~35 | ~10s decode |
| **Total** | | **~4-5 min** |

Target: **~3-5 minutes per question** on this hardware, streaming so the user sees
progress. This is why the parent cap is **~350-400 words, not 600**, and why k starts
at **3**. The eval set will tell us whether 3 parents lose answers that 4 would
catch; if they do, we accept the extra minute.

Practical consequence: **stream the answer** (`stream: true`) and print tokens as they
arrive. A 4-minute silent wait reads as a hang; a streaming one reads as thinking.

### 5.2 The model is a reasoning model - this must be handled explicitly

`qwen3.5-2b` answers with **thinking tokens enabled by default**. Measured: with
`max_tokens=64`, all 64 tokens went to reasoning (`reasoning_tokens: 62`) and the
response came back **empty**. Two consequences:

1. `max_tokens` must leave room for reasoning *and* the answer, or the answer is
   literally truncated away.
2. For a RAG bot, thinking costs a lot and buys little: at ~3.5 tok/s decode, a
   400-token think trace is ~120s of dead time before the user sees a word.

**Toggle attempts (all measured against the live server):**

| Attempt | Result |
|---|---|
| `chat_template_kwargs={"enable_thinking": false}` | Ignored - still 196/200 reasoning tokens |
| `chat_template_kwargs={"enable_reasoning": false}` | Ignored |
| `reasoning={"effort": "none"}` (OpenAI-style) | Ignored |
| `reasoning={"budget": 0}` | Ignored |
| `/no_think` appended to the user message | Ignored |
| "Do not explain your reasoning" instruction in the prompt | Partially effective at best |

So the OpenAI-compatible endpoint in LM Studio does not forward the switch for this
model. Measured working call shape: **`max_tokens=1024`**, which produced 409
reasoning tokens + a 33-token correct answer in **110s**. The thinking trace is
returned in `reasoning_content`, separately from `content`.

**Decision (agreed): keep Qwen3.5-2B with thinking on, stream the response, and
accept ~4-5 minutes per query on this hardware.** Concretely:

- `max_tokens=1024`, `stream=True`.
- `reasoning_content` is rendered live as a `thinking...` indicator (it is the honest
  signal that something is happening); `content` is the answer.
- The system prompt still demands brevity ("at most 3 sentences, no preamble") to
  keep the *answer* short even though the thinking is not.
- `CHAT_MODEL` stays env-configurable, so swapping in a non-reasoning 2B instruct
  GGUF later is a one-line `.env` change with no code edits - it would cut roughly
  100s off every query. Not needed for v1.

The alternative (patching LM Studio's Jinja chat template to force
`enable_thinking=false`) remains available and is documented here for later, but it
requires GUI work on the model's chat template and is not on the critical path.

### 5.3 Latency mitigations (all cheap, all local)

1. **Stream everything.** `stream: true` on the chat call; print `reasoning_content`
   as a live "thinking" indicator and `content` as the answer.
2. **Cache query embeddings** in a dict keyed by the question string - repeated
   questions skip the embedding call (~1-2s each).
3. **Cache answers** keyed by (question, context hash) - a demo/eval loop re-asking the
   same 50 questions should not re-pay 4 minutes 50 times.
4. **Keep the context small.** k=3 parents of ~350 words, not k=6 of 600. Prefill is
   the cost we control directly.
5. **Never rebuild the index at query time** - the index is built once, checkpointed,
   and memory-mapped from disk.

### 5.4 Prompt contract

- Model `qwen3.5-2b`, temperature 0, `max_tokens=1024` (the model needs ~450 of that
  for its thinking trace before it will emit an answer at all).
- System prompt: answer **only** from the context; cite the SCP id and section for
  every claim; if the context does not contain the answer, reply exactly
  `I don't know.` and do not speculate.
- Context is presented as a list of labelled blocks so the model can cite:
  `[SCP-002 - The "Living" Room | Special Containment Procedures] ...`
- The corpus is Series 1 only, so the system prompt states that, so the model does not
  try to answer about SCP-2000-something it cannot see.

---

## 6. Evaluation set

`data/eval/eval_questions.jsonl`:

```json
{"q": "What is the object class of SCP-002?", "expect_scp": "SCP-002", "expect_sections": ["Object Class"]}
```

~50 questions, deliberately mixed:

- ID lookups ("Tell me about SCP-173") - tests the fast path.
- Section-specific ("How is SCP-002 contained?") - tests section-aware chunking.
- Object-class filters ("Which Keter-class SCPs mention mirrors?").
- Cross-entry reasoning ("Which of these two SCPs is more dangerous?").
- Out-of-corpus ("Who won the 2022 World Cup?") - tests abstention.

Metrics: **recall@parents** (is the expected SCP among the 3 retrieved parents),
**MRR**, plus an answer-correctness check (keyword/LLM-judged).

This is what "calibration" actually means in practice - we tune chunk size, child
overlap, k, and fusion weights against it instead of by intuition.

---

## 7. Target file layout

```
app/
  config.py            # extended: model IDs, retrieval params (k, RRF k, chunk sizes)
  scraper.py           # NEW: index page -> raw HTML cache
  parser.py            # NEW: raw HTML -> sections
  document_loader.py   # rewritten: txt -> Section objects -> parents -> children
  embeddings.py        # NEW: Nomic wrapper that injects task prefixes
  chunker.py           # NEW: small-to-big chunking
  vector_store.py      # FAISS (IndexFlatIP, normalised) + BM25 index, saved/loaded
  retrieval.py         # NEW: hybrid search + RRF + parent dedupe + id fast path
  rag_chain.py         # rewritten: retrieval -> prompt -> generate
main.py                # CLI: `python main.py --rebuild` / `--chat` / `--eval`
scripts/
  build_index.py       # one-shot: scrape -> parse -> chunk -> embed -> persist
data/
  raw/scp-NNN.html     # raw HTML cache (resumable)
  scp/scp-NNN.txt      # parsed sections
  scp/manifest.json
  eval/eval_questions.jsonl
  index/               # faiss index + chunks.pkl + bm25.pkl
docs/
  DESIGN.md            # this file
  d2/pipeline.d2       # D2 source - end-to-end pipeline (both phases + eval loop)
  d2/pipeline.svg      # rendered
  d2/chunk-schema.d2   # D2 source - document/chunk data model
  d2/chunk-schema.svg  # rendered
```

Rendering the diagrams (the `d2` CLI is the real one; `d2-svg` ships with the npm
package and is enough for a quick check):

```bash
npm install -g @terrastruct/d2
d2 docs/d2/pipeline.d2 docs/d2/pipeline.svg
```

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

## 9. Risks

| Risk | Mitigation |
|---|---|
| Index build is ~4h of CPU | Checkpoint per 100 chunks, resume on crash, run in background |
| Model reload thrash between chat and embed | Keep both loaded in LM Studio; batch all embeddings per build step |
| 2B model hallucinating | Prompt-level abstention + citation requirement + eval set to measure |
| Wikidot rate limiting / outage | 1 req/s, retries with backoff, resumable cache |
| Parser misses odd entry formats (joke entries, no-sections narratives) | Fallback: unstructured entries become a single section, then chunked normally; spot-check the parse report (section counts per entry) |
