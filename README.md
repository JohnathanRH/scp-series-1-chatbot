# Local RAG demo - SCP Foundation (Series 1)

A naive RAG pipeline over the SCP Foundation Wiki's original series (`SCP-001`..`SCP-999`),
running entirely locally: **Qwen3.5-2B (GGUF)** for generation and **Nomic Embed
Text v1.5** for embeddings, both served by LM Studio.

> **Status: design phase.** The pipeline design is agreed and written up in
> [`docs/DESIGN.md`](docs/DESIGN.md). The code below is the original template; the
> implementation plan (scraper -> parser -> chunker -> hybrid index -> RAG chain) is
> in the design doc, §8.

## Pipeline

![RAG pipeline](docs/d2/pipeline.svg)

Source: [`docs/d2/pipeline.d2`](docs/d2/pipeline.d2) - render with
`d2 docs/d2/pipeline.d2 docs/d2/pipeline.svg`.

Ingest (offline, ~3.5h on CPU): scrape `scp-series` -> cache raw HTML -> parse into
named sections -> small-to-big chunk (~250-word children, section parents) -> embed
with Nomic -> two indexes (FAISS cosine + BM25).

Query (online, ~3 min on CPU): embed the question -> retrieve from both indexes ->
fuse with RRF -> map child chunks back to parent sections -> prompt Qwen3.5-2B ->
stream the answer with citations.

## Chunk data model

![Chunk data model](docs/d2/chunk-schema.svg)

Source: [`docs/d2/chunk-schema.d2`](docs/d2/chunk-schema.d2).

## Running the template

Start the LM Studio server at `http://127.0.0.1:1234` and load both a chat model
and an embedding model. The chat model cannot be used to generate embeddings.

Copy `.env.example` to `.env` if you do not already have one. Set `CHAT_MODEL`
and `EMBEDDING_MODEL` to the exact model IDs available in LM Studio, and set
`OPENAI_API_KEY` to your server token if authentication is enabled. Both clients
use these settings; an OpenAI cloud key is not required for the local server.

Install `requirements.txt` in your virtual environment, then run `main.py` from
the project root.

## Hardware notes (measured on this machine)

AMD Ryzen 3 3250U, 6 GB RAM, **no GPU** (Vulkan offload crashes the LM Studio
server). Consequences baked into the design:

- Embeddings run at ~140 tok/s -> the Series 1 index takes ~3.5h to build. Run it
  in the background, with checkpointing.
- The chat model emits ~400-550 **thinking tokens** before answering, and no API
  flag disables it. `max_tokens=1024` and streaming are required; expect ~3 minutes
  per question.
- LM Studio does **not** apply Nomic's `search_document:` / `search_query:` task
  prefixes - the client has to add them.

See `docs/DESIGN.md` §0 for the full measurement table.
