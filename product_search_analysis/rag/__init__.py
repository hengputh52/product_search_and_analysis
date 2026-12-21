"""RAG (Retrieval-Augmented Generation): answer shopping questions from our own products.

    question ──► retrieve()      ──► top products ──► prompt ──► LLM (OpenAI / Ollama) ──► answer citing [1], [2]
                 (ranking/)          + full details    (prompt.py)  (llm.py)
                                     (details.py)

Hand-off:
    from product_search_analysis.rag import ShopBot
    bot = ShopBot()                                  # uses OpenAI if key is in .env, else Ollama
    bot = ShopBot(provider="openai")                 # or explicitly pick "openai" / "ollama"
    bot.warm_up()                                    # optional: load everything before the first user
    result = bot.answer("cheap phone with a big battery")
    result.text, result.products, result.timings

    for chunk in bot.stream("cheap phone with a big battery"):   # word by word, for a chat UI
        print(chunk, end="", flush=True)

Files:
    bot.py      ShopBot: ties retrieval, prompt and LLM together, measures timings
    details.py  full product details (description, specs) from the exported data/*.jsonl
    prompt.py   turns products + question into the messages sent to the LLM
    llm.py      LLM clients: OpenAILLM (API key in .env) and OllamaLLM (local Ollama)

Try it: python run_rag.py
"""
from product_search_analysis.rag.bot import Answer, NO_RESULTS, ShopBot, contextualize_query
from product_search_analysis.rag.guardrails import (
    ScopeCheck,
    VerificationReport,
    align_products_with_answer,
    check_query_intent,
    filter_and_gate_products,
    verify_answer,
)
from product_search_analysis.rag.llm import LLMError, OllamaLLM, OpenAILLM, create_llm

__all__ = [
    "ShopBot",
    "Answer",
    "NO_RESULTS",
    "contextualize_query",
    "ScopeCheck",
    "VerificationReport",
    "align_products_with_answer",
    "check_query_intent",
    "filter_and_gate_products",
    "verify_answer",
    "OllamaLLM",
    "OpenAILLM",
    "LLMError",
    "create_llm",
]
