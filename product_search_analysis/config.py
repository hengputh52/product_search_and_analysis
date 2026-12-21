import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent  # the project folder
load_dotenv(ROOT / ".env")

# --- from .env ---
DATABASE_URL = os.getenv("DATABASE_URL", "")
PRODUCTS_PER_CATEGORY = int(os.getenv("PRODUCTS_PER_CATEGORY", "150"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# --- constants ---
CATEGORIES = [
    "laptop", "smartphone", "tablet", "headphones", "tv",                   
    "smartwatch", "wearable", "audio", "mini_pc", "desktop",                
    "monitor", "camera", "handheld", "e_reader",
    "powerbank", "speaker", "keyboard", "charger",                          
    "computer", "gaming" , "apple", "computer-accessories", "computer-components" , "printer",
    "tablet-case", "phone-case", "earphones", "earbuds", "adapter-cable", "watch-straps",
    "wireless-charger", "watch-straps"                                          
]
MIN_DESCRIPTION_LENGTH = 20


SCHEMA_FILE = ROOT / "db" / "schema.sql"
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"            # saved search index (gitignored, rebuilt from the DB)
INDEX_FILE = INDEX_DIR / "inverted_index.pkl"
FIELD_POSITION_GAP = 100       # separate title, brand, description, features and specs

# --- ranking & retrieval (ranking/) ---
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npz"   # dense vectors (gitignored, rebuilt from the DB)
# Embedding model presets. Pick one in .env with DENSE_MODEL_PROFILE=e5-multilingual (or set
# DENSE_MODEL_NAME to any sentence-transformers model). Changing the model? Rebuild the
# embeddings (python -m product_search_analysis.ranking.dense); old ones are refused.
#   minilm           small, fast, English only: Khmer text becomes 100% [UNK] tokens
#   e5-multilingual  ~100 languages incl. Khmer; expects "query: " / "passage: " prefixes
#   bge-m3           strongest multilingual, 8192 tokens, but ~570M parameters (slow on CPU)
DENSE_MODEL_PROFILES = {
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": "", "document_prefix": ""},
    "e5-multilingual": {"model": "intfloat/multilingual-e5-small",
                        "query_prefix": "query: ", "document_prefix": "passage: "},
    "bge-m3": {"model": "BAAI/bge-m3", "query_prefix": "", "document_prefix": ""},
}
DENSE_MODEL_PROFILE = os.getenv("DENSE_MODEL_PROFILE", "minilm").strip().lower()
if DENSE_MODEL_PROFILE not in DENSE_MODEL_PROFILES:
    raise ValueError(f"DENSE_MODEL_PROFILE={DENSE_MODEL_PROFILE!r} in .env is not one of "
                     f"{', '.join(DENSE_MODEL_PROFILES)}")
DENSE_MODEL_NAME = (os.getenv("DENSE_MODEL_NAME", "").strip()
                    or DENSE_MODEL_PROFILES[DENSE_MODEL_PROFILE]["model"])
# A DENSE_MODEL_NAME that is a preset's model gets that preset's prefixes; any other gets none.
_dense_profile = next((p for p in DENSE_MODEL_PROFILES.values() if p["model"] == DENSE_MODEL_NAME),
                      {"query_prefix": "", "document_prefix": ""})
DENSE_QUERY_PREFIX = _dense_profile["query_prefix"]
DENSE_DOCUMENT_PREFIX = _dense_profile["document_prefix"]
DENSE_BATCH_SIZE = 64          # passages encoded at once while building embeddings
# Long products are split into overlapping passages, each embedded separately, because the
# model only reads its first 256 tokens. A product scores as its best passage (MaxP).
# Product text is ~1.5 MiniLM tokens per word (model codes, numbers), so 160 words is often
# too long. Products the model reads in full: 59.7% unsplit, 69.4% at 160/30, 96.1% at 112/20
# (11,955 passages for 4,207 products).
DENSE_PASSAGE_MAX_WORDS = 112  # words per passage, title prefix included
DENSE_PASSAGE_OVERLAP = 20     # words shared by neighbouring passages, so no sentence is cut in two
# How dense search finds the nearest vectors (ranking/ann.py): "exact" compares the query with
# every vector (~1 ms here, always correct); "ivf" / "hnsw" are approximate (pip install faiss-cpu).
DENSE_VECTOR_INDEX = os.getenv("DENSE_VECTOR_INDEX", "exact").strip().lower()
BM25_K1 = 1.5                  # how quickly repeated words stop adding score (term-frequency saturation)
BM25_B = 0.75                  # how much long product texts are penalised (0 = not at all, 1 = fully)
RRF_K = 60                     # Reciprocal Rank Fusion constant (60 is the value from the original paper)
HYBRID_METHODS = ["bm25", "dense"]   # which registered methods "hybrid" fuses (any 2 or more)
HYBRID_WEIGHTS = None          # None = equal; or one weight per HYBRID_METHODS entry, e.g. [1.0, 2.0]
HYBRID_CANDIDATES = 100        # top results taken from each method before fusing them
DEFAULT_TOP_K = 10
# Product columns returned with every search result (must be columns of the products table).
# Add one here, rebuild the index, and it appears in retrieve() / search_boolean() results.
SEARCH_RESULT_FIELDS = ["title", "brand", "category", "price", "rating", "source", "source_url"]
BENCHMARK_DIR = DATA_DIR / "benchmark"
BENCHMARK_QUERIES_FILE = ROOT / "product_search_analysis" / "ranking" / "benchmark_queries.json"

# --- link analysis (PageRank & HITS) ---
LINK_GRAPH_FILE = INDEX_DIR / "link_graph.json"  # saved link graphs + PageRank scores (gitignored)
PAGERANK_DAMPING = 0.85        # damping factor d (probability of following an out-link)
PAGERANK_MAX_ITER = 100        # maximum PageRank power-iteration steps
PAGERANK_TOL = 1e-6            # L1 convergence tolerance for PageRank
PAGERANK_LAMBDA = 0.85         # weight on BM25 in BM25 + PageRank score fusion
HITS_LAMBDA = 0.85             # weight on BM25 in BM25 + HITS authority score fusion
LINK_GRAPH_TOP_K = 10          # outgoing nearest-neighbor links per product in the catalog graph
LINK_GRAPH_MIN_SIM = 0.55      # minimum cosine similarity to add a directed catalog link

# --- RAG: answer questions with an LLM (rag/) ---
# Two providers are supported:
#   - "openai": OpenAI API (or any OpenAI-compatible endpoint) using OPENAI_API_KEY / OPEN_AI_KEY in .env
#   - "ollama": local LLM in Ollama (https://ollama.com) -> `ollama pull qwen2.5:7b-instruct`
#   - "auto" (default): uses OpenAI when an API key is set in .env, otherwise Ollama.
# 127.0.0.1, not "localhost": on Windows, localhost tries IPv6 first and every new connection
# loses ~2 seconds before falling back to IPv4 (measured: 2.2 s vs 0.17 s).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")  # ~4.7 GB, fits an 8 GB GPU
OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY") or os.getenv("open_ai_key") or ""
).strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
RAG_METHOD = "hybrid"          # which ranking method finds the products (see ranking/retrieve.py)
RAG_TOP_K = 5                  # max products given to the LLM (fewer are returned when fewer match)
RAG_MIN_DENSE_SCORE = 0.36     # minimum cosine similarity to treat a query/product as relevant
RAG_MIN_DENSE_RATIO = 0.65     # drop candidates whose dense similarity falls far below the top match
RAG_MIN_TFIDF_SCORE = 0.14     # fallback lexical minimum when dense embeddings are unavailable
RAG_MIN_TFIDF_RATIO = 0.45     # drop TF-IDF candidates far below the top score
RAG_MIN_BM25_RATIO = 0.50      # drop BM25 / link-analysis candidates after a sharp relevance cliff
RAG_MAX_DESCRIPTION_CHARS = 300  # each product's description is cut to this length in the prompt
RAG_MAX_SPECS = 8              # at most this many spec lines per product in the prompt
LLM_MAX_ANSWER_TOKENS = 550    # enough room to summarize all 5 matching products concisely
LLM_REASONING_MAX_TOKENS = 2048  # reasoning models spend tokens on hidden thoughts before the answer
LLM_CONTEXT_TOKENS = 4096      # prompt + answer must fit; 5 products use about 1,500
LLM_TEMPERATURE = 0.2          # low = sticks to the given products, less "creative"
LLM_KEEP_ALIVE = "30m"         # keep the model in GPU memory between questions (reloading takes seconds)
LLM_TIMEOUT_SECONDS = 120

# --- API server (api/) ---
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("PORT") or os.getenv("API_PORT", "8000"))
IR_DENSE = os.getenv("IR_DENSE", "1").strip().lower() not in ("0", "false", "no")
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None
API_DB_PATH = Path(os.getenv("API_DB_PATH", str(DATA_DIR / "api_store.db")))


AMAZON_BASE_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
    "/resolve/main/raw/meta_categories"
)

AMAZON_CATEGORY_RULES = {
    "laptop": ("meta_Electronics.jsonl", "Electronics > Computers & Accessories > Computers & Tablets > Laptops"),
    "tablet": ("meta_Electronics.jsonl", "Electronics > Computers & Accessories > Computers & Tablets > Tablets"),
    "tv": ("meta_Electronics.jsonl", "Electronics > Television & Video > Televisions"),
    "headphones": ("meta_Electronics.jsonl", "Electronics > Headphones, Earbuds & Accessories > Headphones & Earbuds"),
    "smartphone": ("meta_Cell_Phones_and_Accessories.jsonl", "Cell Phones & Accessories > Cell Phones"),
}

MAX_LINES_PER_FILE = 2_000_000


AMAZON_WEB_SEARCHES = {
    # "smartphone": "https://www.amazon.com/s?k=cell+phones&rh=n%3A7072561011",
    # "powerbank": "https://www.amazon.com/s?k=power+bank",
    # "speaker": "https://www.amazon.com/s?k=speakers",
    "keyboard": "https://www.amazon.com/s?k=keyboard",

}
AMAZON_WEB_MAX_PAGES = 20       
AMAZON_WEB_DELAY_SECONDS = 2.0   

AMAZON_WEB_COOKIES = {"i18n-prefs": "USD", "lc-main": "en_US"}
KHR_PER_USD = 4000.0


ALIBABA_SEARCHES = {
    # "keyboard": (
    #     "https://www.alibaba.com/search/page?spm=a2700.product_home_fy25.home_login_first_screen_fy23_pc_search_bar.keydown__Enter&SearchScene=proSearch&SearchText=keyboard&pro=true&from=pcHomeContent"
    # ),
    # "powerbank": ("https://www.alibaba.com/search/page?spm=a2700.prosearch.the-new-header_fy23_pc_search_bar.keydown__Enter&SearchScene=proSearch&SearchText=powerbank&pro=true&from=pcHomeContent")
    "charger": ("https://www.alibaba.com/search/page?spm=a2700.prosearch.the-new-header_fy23_pc_search_bar.keydown__Enter&SearchScene=proSearch&SearchText=charger&pro=true&from=pcHomeContent")
}

ALIBABA_MAX_PAGES = 10         
ALIBABA_MAX_SCROLLS = 10        
ALIBABA_DELAY_SECONDS = 3.0     



PTC_COMPUTER_LISTINGS = {
    # "computer": "https://ptc-computer.com.kh/parent_category/computer",
    # "gaming": "https://ptc-computer.com.kh/parent_category/computer---gaming-xk0jn",
    # "apple": "https://ptc-computer.com.kh/parent_category/apple-wknsu",
    # "monitor": "https://ptc-computer.com.kh/parent_category/monitor",
    # "computer-accessories": "https://ptc-computer.com.kh/parent_category/computer-accessories",
    # "computer-components": "https://ptc-computer.com.kh/parent_category/computer-components",
    "printer": "https://ptc-computer.com.kh/parent_category/printer-and-cartdridges",
}
PTC_COMPUTER_MAX_PAGES = 50
PTC_COMPUTER_DELAY_SECONDS = 2.0


ANGKOR_MEAS_LISTINGS = {
    # "smartphone": "https://angkormeas.com/cate/smartphone/",
    # "tablet": "https://angkormeas.com/cate/tablet/",
    "smartwatch": "https://angkormeas.com/cate/watch/",
    "computer": "https://angkormeas.com/cate/computer/",
    "tablet-case": "https://angkormeas.com/cate/accessories/ipad-tables-case/",
    "phone-case": "https://angkormeas.com/cate/accessories/phone-case/",
    "earphones": "https://angkormeas.com/cate/accessories/earphones/",
    "headphones": "https://angkormeas.com/cate/accessories/headphone/",
    "speaker": "https://angkormeas.com/cate/accessories/speakers/",
    "earbuds": "https://angkormeas.com/cate/accessories/earbuds/",
    "adapter-cable": "https://angkormeas.com/cate/accessories/adapter-cable/",
    "watch-straps": "https://angkormeas.com/cate/accessories/watch-straps/",
    "powerbank": "https://angkormeas.com/cate/accessories/power-bankbatery/",
    "wireless-charger": "https://angkormeas.com/cate/accessories/wireless-charger/",
}
ANGKOR_MEAS_MAX_PAGES = 50
ANGKOR_MEAS_DELAY_SECONDS = 2.0


SUNSIMEXCO_LISTINGS = {
    "tv": "https://sunsimexco.com.kh/products?category=tv-projector",
    "speaker": "https://sunsimexco.com.kh/products?category=home-audio-video",
}
SUNSIMEXCO_MAX_PAGES = 50           
SUNSIMEXCO_DELAY_SECONDS = 2.0       


_TOPIC = "https://www.notebookcheck.net/Topics.92152.0.html?tag="
NOTEBOOKCHECK_LISTINGS = {
    "laptop": "https://www.notebookcheck.net/Laptop.315784.0.html",
    "smartphone": "https://www.notebookcheck.net/Smartphone.305158.0.html",
    "tablet": _TOPIC + "11",
    "smartwatch": _TOPIC + "25",
    "wearable": _TOPIC + "75",      
    "audio": _TOPIC + "102",        
    "mini_pc": _TOPIC + "161",      
    "desktop": _TOPIC + "20",
    "monitor": _TOPIC + "92",
    "camera": _TOPIC + "175",
    "handheld": _TOPIC + "265",     
    "e_reader": _TOPIC + "254",     
}
NOTEBOOKCHECK_DELAY_SECONDS = 2.0                          
NOTEBOOKCHECK_MAX_LISTING_PAGES = 40                       
NOTEBOOKCHECK_CACHE_DIR = DATA_DIR / "raw" / "notebookcheck"  
USER_AGENT = "ShopBot-ResearchBot/0.1 (academic information-retrieval project)"
USD_PER_EUR = 1.1081


KAGGLE_AMAZON_IN_FILE = DATA_DIR / "raw" / "kaggle" / "amazon.csv"
KAGGLE_AMAZON_IN_CATEGORY_RULES = [
    ("Electronics|Mobiles&Accessories|Smartphones&BasicMobiles|Smartphones", "smartphone"),
    ("Electronics|WearableTechnology|SmartWatches", "smartwatch"),
    ("Electronics|HomeTheater,TV&Video|Televisions", "tv"),
    ("Electronics|Headphones,Earbuds&Accessories|Headphones", "headphones"),
    ("Electronics|HomeAudio|Speakers", "audio"),
    ("Computers&Accessories|Accessories&Peripherals|Audio&VideoAccessories|PCSpeakers", "audio"),
    ("Computers&Accessories|Laptops", "laptop"),
    ("Computers&Accessories|Tablets", "tablet"),
    ("Computers&Accessories|Monitors", "monitor"),
]

INR_PER_USD = 82.8
MAX_REVIEW_TEXT_CHARS = 1500
