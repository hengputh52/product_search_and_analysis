"""RAG (Retrieval-Augmented Generation): answer shopping questions from our own products.

    question ──► retrieve()      ──► top products ──► prompt ──► local LLM ──► answer citing [1], [2]
                 (ranking/)          + full details    (prompt.py)  (llm.py)
                                     (details.py)

Hand-off:
    from product_search_analysis.rag import ShopBot
    bot = ShopBot()
    bot.warm_up()                                    # optional: load everything before the first user
    result = bot.answer("cheap phone with a big battery")
    result.text, result.products, result.timings

    for chunk in bot.stream("cheap phone with a big battery"):   # word by word, for a chat UI
        print(chunk, end="", flush=True)

Files:
    bot.py      ShopBot: ties retrieval, prompt and LLM together, measures timings
    details.py  full product details (description, specs) from the exported data/*.jsonl
    prompt.py   turns products + question into the messages sent to the LLM
    llm.py      talks to the Ollama server (streaming)

Try it: python run_rag.py
"""
from product_search_analysis.rag.bot import Answer, ShopBot
from product_search_analysis.rag.llm import OllamaLLM

__all__ = ["ShopBot", "Answer", "OllamaLLM"]
