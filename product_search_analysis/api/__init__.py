"""IR-only FastAPI backend for ShopBot (search, RAG chat, conversation history, analytics)."""

from product_search_analysis.api.app import app, create_app

__all__ = ["app", "create_app"]
