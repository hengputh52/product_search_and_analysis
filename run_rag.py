"""Try the RAG chatbot: edit the settings below, then run this file (VS Code ▶ or `python run_rag.py`).

It searches our products for each question (ranking/), gives the best ones to an LLM,
and prints the answer as it is written, then the products it was based on and the timings.

One-time setup:
    1. LLM — pick either:
         a) OpenAI via .env (no Ollama needed): add OPENAI_API_KEY=... (or OPEN_AI_KEY=...) to .env
         b) Local Ollama: Ollama app running, with `ollama pull qwen2.5:7b-instruct`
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
PROVIDER = None         # None = follow .env (OpenAI if key is set, else Ollama); or "openai" | "ollama"
MODEL = None            # None = provider default (OPENAI_MODEL or LLM_MODEL); or e.g. "gpt-4o-mini" / "qwen2.5:7b-instruct"
SHOW_PRODUCTS = True    # print the products the answer was based on
# -------------------------------

import logging
import time

from product_search_analysis.rag import LLMError, ShopBot, create_llm


def price(value) -> str:
    return f"${value:,.2f}" if isinstance(value, (int, float)) else "no price"


def ask(bot: ShopBot, question: str, typed: bool = False) -> None:
    if not typed:                  # a typed question is already on screen
        print(f"\nYou: {question}")
    print("ShopBot: ", end="", flush=True)
    try:
        result = bot.answer(question, on_chunk=lambda piece: print(piece, end="", flush=True))
    except LLMError as e:
        print(f"\nError: {e}")
        return
    print()
    if SHOW_PRODUCTS and result.products:
        print("  based on:")
        for n, p in enumerate(result.products, start=1):
            print(f"   [{n}] {p.get('title', '')[:70]}  ({price(p.get('price'))}, {p.get('source')})")
    t = result.timings
    first_word = f"{t['first_token']:.2f}s" if "first_token" in t else "n/a"
    print(f"  time: search {t['retrieval']:.2f}s | first word {first_word} | "
          f"full answer {t['total']:.2f}s")


def main():
    logging.basicConfig(level=logging.WARNING)
    llm = create_llm(provider=PROVIDER, model=MODEL)
    print(f"Loading search index, product details and {llm.provider} ({llm.model}) ...", flush=True)
    start = time.perf_counter()
    bot = ShopBot(llm=llm, method=METHOD, top_k=TOP_K)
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
