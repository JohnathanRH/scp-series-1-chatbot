import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------- models
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "lm-studio"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5-2b")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5"
)

# ---------------------------------------------------------------- judge
# The RAGAS judge. It is deliberately *not* the model that wrote the answers:
# a model grading its own output flatters itself. The judge is Gemini, and
# the pipeline still answers with the local model.
#
# JUDGE_PROVIDER "gemini" uses the Gemini API; "local" goes back to the
# LM Studio model (same model as the answers - kept for comparison only).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Any model with generateContent works. The 2.5 family returns a 404 for new
# API users, so the default is the 3.x flash tier - but note the free tier
# allows only 20 generateContent requests per day for it, which is not enough
# for a full eval. Swap in a model with headroom if the quota is gone.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3-flash-preview")
JUDGE_PROVIDER = os.getenv(
    "JUDGE_PROVIDER", "gemini" if GEMINI_API_KEY else "local"
)
# Gemini 2.5 is a thinking model. The judge's tasks (is this statement
# supported? is this context useful?) do not need a thinking trace, and
# thinking makes every call slower and more expensive. Set to -1 to let it
# think as much as it wants.
JUDGE_THINKING_BUDGET = int(os.getenv("JUDGE_THINKING_BUDGET", "0"))

# The free tier allows as few as 5 generateContent requests per minute on
# some models, and RAGAS runs 4 workers at once - which blows straight
# through that. This is the floor on the gap between two judge requests, in
# seconds, applied globally rather than per worker. 13.5s is 4.4 requests a
# minute, which stays under a 5/min cap. Set to 0 for a model with a
# generous quota (or a paid tier).
JUDGE_MIN_INTERVAL = float(os.getenv("JUDGE_MIN_INTERVAL", "0"))

# ---------------------------------------------------------------- corpus
WIKI_INDEX_URL = "https://scp-wiki.wikidot.com/scp-series"
WIKI_BASE_URL = "https://scp-wiki.wikidot.com"
FIRST_SCP = 1
LAST_SCP = 999

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = Path(os.getenv("RAW_DIR", DATA_DIR / "raw"))
TXT_DIR = Path(os.getenv("TXT_DIR", DATA_DIR / "scp"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", DATA_DIR / "index"))
EVAL_DIR = Path(os.getenv("EVAL_DIR", DATA_DIR / "eval"))
EVAL_QUESTIONS_PATH = EVAL_DIR / "eval_questions.jsonl"
MANIFEST_PATH = TXT_DIR / "manifest.json"

# ---------------------------------------------------------------- scraper
SCRAPE_DELAY = float(os.getenv("SCRAPE_DELAY", "1.0"))  # seconds between requests
SCRAPE_RETRIES = int(os.getenv("SCRAPE_RETRIES", "5"))
SCRAPE_TIMEOUT = int(os.getenv("SCRAPE_TIMEOUT", "30"))
USER_AGENT = os.getenv(
    "USER_AGENT",
    "scp-series-1-chatbot/0.1 (educational RAG project; be gentle)",
)

# ---------------------------------------------------------------- chunking
# Child chunk: the unit that is embedded and scored.
CHILD_WORDS = int(os.getenv("CHILD_WORDS", "250"))
CHILD_OVERLAP_WORDS = int(os.getenv("CHILD_OVERLAP_WORDS", "50"))
# Parent: one wiki section, capped. This is the unit handed to the LLM and its
# size is a latency budget (see docs/DESIGN.md 5.1), not a context budget.
PARENT_MAX_WORDS = int(os.getenv("PARENT_MAX_WORDS", "350"))

# ---------------------------------------------------------------- retrieval
# How many child chunks the two rank lists are fused over. Deeper lists give
# RRF more to work with; the cost is only CPU, so this is deliberately
# generous.
TOP_CHILDREN = int(os.getenv("TOP_CHILDREN", "24"))
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "50"))
RRF_K = int(os.getenv("RRF_K", "60"))
TOP_PARENTS = int(os.getenv("TOP_PARENTS", "3"))
# Diversity caps: how many child chunks one parent / one entry may take, and
# how many of the final parents may come from the same entry. Without the last
# one a single well-matching entry could fill the whole context.
MAX_CHILDREN_PER_PARENT = int(os.getenv("MAX_CHILDREN_PER_PARENT", "3"))
MAX_CHILDREN_PER_ENTRY = int(os.getenv("MAX_CHILDREN_PER_ENTRY", "6"))
MAX_PARENTS_PER_ENTRY = int(os.getenv("MAX_PARENTS_PER_ENTRY", "2"))

# ---------------------------------------------------------------- generation
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
# LM Studio accepts OpenAI's `reasoning_effort` for Qwen3.5. "none" disables the
# thinking trace entirely (measured: 0 reasoning tokens, ~10s instead of ~5 min).
# Set to "low"/"medium"/"high" to let the model think again.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "none")
