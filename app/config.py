import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "lm-studio"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5-2b")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3-flash-preview")
JUDGE_PROVIDER = os.getenv(
    "JUDGE_PROVIDER", "gemini" if GEMINI_API_KEY else "local"
)
JUDGE_THINKING_BUDGET = int(os.getenv("JUDGE_THINKING_BUDGET", "0"))

JUDGE_MIN_INTERVAL = float(os.getenv("JUDGE_MIN_INTERVAL", "0"))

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

SCRAPE_DELAY = float(os.getenv("SCRAPE_DELAY", "1.0"))
SCRAPE_RETRIES = int(os.getenv("SCRAPE_RETRIES", "5"))
SCRAPE_TIMEOUT = int(os.getenv("SCRAPE_TIMEOUT", "30"))
USER_AGENT = os.getenv(
    "USER_AGENT",
    "scp-series-1-chatbot/0.1 (educational RAG project; be gentle)",
)

CHILD_WORDS = int(os.getenv("CHILD_WORDS", "250"))
CHILD_OVERLAP_WORDS = int(os.getenv("CHILD_OVERLAP_WORDS", "50"))
PARENT_MAX_WORDS = int(os.getenv("PARENT_MAX_WORDS", "350"))

TOP_CHILDREN = int(os.getenv("TOP_CHILDREN", "24"))
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "50"))
RRF_K = int(os.getenv("RRF_K", "60"))
TOP_PARENTS = int(os.getenv("TOP_PARENTS", "3"))
MAX_CHILDREN_PER_PARENT = int(os.getenv("MAX_CHILDREN_PER_PARENT", "3"))
MAX_CHILDREN_PER_ENTRY = int(os.getenv("MAX_CHILDREN_PER_ENTRY", "6"))
MAX_PARENTS_PER_ENTRY = int(os.getenv("MAX_PARENTS_PER_ENTRY", "2"))

MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "none")
