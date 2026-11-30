"""Full product details (description, specs, features) for the products the search returns.

retrieve() only returns short fields (title, brand, price, ...), but the LLM needs the
description and specs to answer questions like "which one has the biggest battery?".
They are read from the exported files in data/ (python -m product_search_analysis.export),
which every teammate has from git, so no database connection or network call is needed.
That keeps answering fast: the files are read once, when the bot starts.

If a product is in several export files, the newest file wins.
"""
import json
import logging
import re
from pathlib import Path

from product_search_analysis.config import DATA_DIR

log = logging.getLogger(__name__)

# products_<filters>_2026-11-14_115023.jsonl -> "2026-11-14_115023" (the export time)
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{6})\.jsonl$")


def export_files(data_dir: Path = DATA_DIR) -> list[Path]:
    """Every exported products_*.jsonl, oldest export first."""
    files = [p for p in data_dir.glob("products_*.jsonl") if _STAMP.search(p.name)]
    return sorted(files, key=lambda p: _STAMP.search(p.name).group(1))


def load_details(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    """product_id -> every exported field of that product."""
    details: dict[str, dict] = {}
    files = export_files(data_dir)
    for path in files:                       # oldest first, so newer files overwrite older ones
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    product = json.loads(line)
                    details[product["product_id"]] = product
    if not files:
        log.warning("No exported products in %s; answers will only see titles and prices. "
                    "Run: python -m product_search_analysis.export", data_dir)
    return details
