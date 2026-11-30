"""Try the RAG chatbot: edit the settings below, then run this file (VS Code ▶ or `python run_rag.py`).

It searches our products for each question (ranking/), gives the best ones to a local LLM,
and prints the answer as it is written, then the products it was based on and the timings.

One-time setup:
    1. Ollama app running, with the model downloaded:   ollama pull qwen2.5:7b-instruct
    2. The search index:                                 python -m product_search_analysis.search.index
    3. For METHOD "dense"/"hybrid", the embeddings:      python -m product_search_analysis.ranking.dense
"""

# ---------- settings ----------
QUESTIONS = [
    "cheap phone with a big battery",
    "something to listen to music while running",
    # "which power bank can charge a laptop?",
]
INTERACTIVE = False     # True = after QUESTIONS, keep asking for questions in the terminal (empty line quits)
METHOD = "hybrid"       # how products are found: "tfidf" | "bm25" | "dense" | "hybrid"
TOP_K = 5               # products given to the LLM (fewer = faster, more = more choice)
MODEL = "qwen2.5:7b-instruct"   # any model you have in `ollama list`
SHOW_PRODUCTS = True    # print the products the answer was based on
# -------------------------------

import logging
import time

from product_search_analysis.rag import OllamaLLM, ShopBot
from product_search_analysis.rag.llm import LLMError


def price(value) -> str:
    return f"${value:,.2f}" if isinstance(value, (int, float)) else "no price"


def ask(bot: ShopBot, question: str, typed: bool = False) -> None:
    if not typed:                  # a typed question is already on screen
        print(f"\nYou: {question}")
    print("ShopBot: ", end="", flush=True)
    result = bot.answer(question, on_chunk=lambda piece: print(piece, end="", flush=True))
    print()
    if SHOW_PRODUCTS and result.products:
        print("  based on:")
        for n, p in enumerate(result.products, start=1):
            print(f"   [{n}] {p.get('title', '')[:70]}  ({price(p.get('price'))}, {p.get('source')})")
    t = result.timings
    print(f"  time: search {t['retrieval']:.2f}s | first word {t['first_token']:.2f}s | "
          f"full answer {t['total']:.2f}s")


def main():
    logging.basicConfig(level=logging.WARNING)
    print(f"Loading search index, product details and {MODEL} ...", flush=True)
    start = time.perf_counter()
    bot = ShopBot(llm=OllamaLLM(model=MODEL), method=METHOD, top_k=TOP_K)
    try:
        bot.warm_up()
    except LLMError as e:
        raise SystemExit(str(e))
    print(f"Ready in {time.perf_counter() - start:.1f}s")

    for question in QUESTIONS:
        ask(bot, question)
    while INTERACTIVE:
        question = input("\nYou (empty line quits): ").strip()
        if not question:
            break
        ask(bot, question, typed=True)


if __name__ == "__main__":
    main()
