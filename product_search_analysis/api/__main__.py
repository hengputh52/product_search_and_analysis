"""Run the IR-only ShopBot FastAPI server: python -m product_search_analysis.api"""
import uvicorn

from product_search_analysis.config import API_HOST, API_PORT


def main() -> None:
    uvicorn.run(
        "product_search_analysis.api.app:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
