"""ShopBot search app: type a query, pick a method, see ranked products with their source links.

    pip install -r requirements.txt
    streamlit run app.py                 # opens http://localhost:8501

Methods (sidebar):
    Hybrid / BM25 / TF-IDF / Dense   ranked retrieval (ranking/retrieve.py)
    BM25 + PageRank / BM25 + HITS    BM25 fused with link analysis (ranking/link_analysis.py)
    Boolean                          AND / OR / NOT / "phrase" / ( ) (search/boolean.py), not ranked
    Compare all                      every ranked method side by side, with their overlap
    Ask ShopBot                      RAG: an LLM answers from the retrieved products, citing them (rag/)

Needs the search index (python -m product_search_analysis.search.index); BM25 + PageRank and
BM25 + HITS also need the link graph (python -m product_search_analysis.ranking.link_analysis);
Dense and Hybrid also need the embeddings (python -m product_search_analysis.ranking.dense);
Ask ShopBot uses either OpenAI (OPENAI_API_KEY / OPEN_AI_KEY in .env) or local Ollama.
Slow things (index, embeddings model, product details, LLM client) load once and are shared.
"""
import importlib.util
import re
import threading
import time

import streamlit as st

from product_search_analysis.config import (
    EMBEDDINGS_FILE,
    INDEX_FILE,
    LINK_GRAPH_FILE,
    LLM_MODEL,
    OPENAI_MODEL,
)

st.set_page_config(page_title="ShopBot Product Search", page_icon="🔎", layout="wide")

# label -> (key, one-line explanation shown under the method picker)
METHODS = {
    "Hybrid (BM25 + dense)": ("hybrid", "BM25 and dense rankings fused with Reciprocal Rank Fusion. "
                                        "Best overall in our benchmark."),
    "BM25": ("bm25", "Okapi BM25: word matches, with term-frequency saturation and length normalisation."),
    "BM25 + PageRank": ("bm25_pagerank", "Okapi BM25 blended with global PageRank authority "
                        "from the product link graph."),
    "BM25 + HITS": ("bm25_hits", "Okapi BM25 blended with query-dependent HITS authority "
                    "on an expanded subgraph."),
    "TF-IDF + cosine": ("tfidf", "Products and query as TF-IDF vectors, ranked by cosine similarity."),
    "Dense (embeddings)": ("dense", "Sentence embeddings (all-MiniLM-L6-v2): matches meaning, "
                                    "not just shared words."),
    "Boolean (AND / OR / NOT)": ("boolean", "Exact matching on the inverted index. Results are a set, "
                                            "not ranked."),
    "Compare all": ("compare", "Every ranked method side by side for the same query."),
    "Ask ShopBot (RAG)": ("rag", "Retrieves products, then an LLM (OpenAI via .env or local Ollama) "
                                 "answers from them, citing [1], [2]..."),
}
LLM_PROVIDERS = {
    "openai": f"OpenAI API ({OPENAI_MODEL})",
    "ollama": f"Ollama local ({LLM_MODEL})",
}
RANKED = ["tfidf", "bm25", "bm25_pagerank", "bm25_hits", "dense", "hybrid"]
NEEDS_DENSE = {"dense", "hybrid"}
NEEDS_LINK_GRAPH = {"bm25_pagerank", "bm25_hits"}
LABEL = {key: label for label, (key, _) in METHODS.items()}

EXAMPLES = {
    "boolean": ['(speaker OR headphones) AND bluetooth NOT sony', '"power bank" NOT case',
                "gaming AND (laptop OR monitor)"],
    "rag": ["cheap phone with a big battery", "something to listen to music while running",
            "which power bank can charge a laptop?"],
    "ranked": ["bluetooth speaker", "wireless earbuds for running", "gaming laptop under 1000",
               "samsung galaxy phone"],
}


# ---------- loading (once per server, shared by every user) ----------

@st.cache_resource(show_spinner="Loading the search index...")
def get_retriever():
    from product_search_analysis.ranking.retrieve import get_retriever as load
    retriever = load()
    for method in ("tfidf", "bm25"):       # build now, so the first search's time is the search alone
        retriever.ranker(method)
    return retriever


@st.cache_resource(show_spinner="Loading product details...")
def get_details() -> dict:
    from product_search_analysis.rag.details import load_details
    return load_details()


@st.cache_resource(show_spinner=False)
def get_llm(provider: str):
    from product_search_analysis.rag.llm import create_llm
    return create_llm(provider=provider)


def _warm_up_ollama() -> None:
    try:
        get_llm("ollama").warm_up()
    except Exception:          # Ollama not running: the first question shows the error instead
        pass


@st.cache_resource(show_spinner=False)
def ollama_loader() -> threading.Thread:
    """Load the Ollama model into GPU memory in the background when Ollama is picked,
    so the first answer doesn't wait for it (~4 s cold vs ~1.5 s warm on an RTX 4060)."""
    thread = threading.Thread(target=_warm_up_ollama, daemon=True)
    thread.start()
    return thread


def dense_ready() -> bool:
    return EMBEDDINGS_FILE.exists() and importlib.util.find_spec("sentence_transformers") is not None


def link_graph_ready() -> bool:
    return LINK_GRAPH_FILE.exists()


def available_ranked() -> list[str]:
    has_dense = dense_ready()
    has_link_graph = link_graph_ready()
    return [
        m for m in RANKED
        if (m not in NEEDS_DENSE or has_dense)
        and (m not in NEEDS_LINK_GRAPH or has_link_graph)
    ]


@st.cache_resource(show_spinner=False)
def dense_loader() -> threading.Thread:
    """Load the embedding model in the background as soon as the app starts.

    Importing PyTorch takes ~45 s on a cold start, so BM25 / TF-IDF / Boolean stay usable
    meanwhile and Dense / Hybrid only wait for whatever is left of the load.
    """
    thread = threading.Thread(target=get_retriever().ranker, args=("dense",), daemon=True)
    thread.start()
    return thread


def ranked_search(method: str, query: str, top_k: int) -> tuple[list[dict], float]:
    """Results and the search time in ms (the time excludes loading the embedding model)."""
    retriever = get_retriever()
    if method in NEEDS_DENSE:
        loader = dense_loader()
        if loader.is_alive():
            with st.spinner("Loading the embedding model (only once, after the app starts)..."):
                loader.join()
    start = time.perf_counter()
    results = retriever.retrieve(query, method, top_k)
    return results, (time.perf_counter() - start) * 1000


# ---------- showing results ----------

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+|!~$])")


def md(text) -> str:
    """Escape text so product titles with [ ] * | etc. show as typed instead of as markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(text or ""))


def price(value) -> str:
    return f"${value:,.2f}" if isinstance(value, (int, float)) else "no price"


def title_link(product: dict, limit: int | None = None) -> str:
    title = product.get("title") or product.get("product_id", "")
    if limit and len(title) > limit:
        title = title[:limit - 1] + "…"
    url = product.get("source_url")
    return f"[{md(title)}]({url})" if url else md(title)


def meta_line(product: dict) -> str:
    parts = [product.get("brand"), product.get("category"), price(product.get("price"))]
    if product.get("rating") is not None:
        parts.append(f"★ {product['rating']}")
    parts.append(f"from {product.get('source')}")
    return " · ".join(md(p) for p in parts if p)


def show_product(product: dict, number: str, score: float | None = None) -> None:
    details = get_details().get(product.get("product_id"), {})
    with st.container(border=True):
        image_col, text_col = st.columns([1, 6], vertical_alignment="center")
        image = details.get("image_url")
        if image:
            image_col.image(image, width=90)
        else:
            image_col.markdown("🛒")
        text_col.markdown(f"**{number}** {title_link(product)}")
        line = meta_line(product)
        if score is not None:
            line += f" · score `{score:.4f}`"
        text_col.caption(line)


def show_ranked(method: str, query: str, top_k: int) -> None:
    results, ms = ranked_search(method, query, top_k)
    st.caption(f"{LABEL[method]} · top {len(results)} · {ms:.1f} ms")
    if not results:
        st.info("No products matched. Try other words, or the Dense / Hybrid method.")
    for r in results:
        show_product(r, f"{r['rank']}.", r["score"])


def show_boolean(query: str, top_k: int) -> None:
    from product_search_analysis.search import search_boolean
    start = time.perf_counter()
    try:
        results = search_boolean(query, get_retriever().index)
    except ValueError as error:
        st.error(f"Invalid Boolean query: {error}")
        return
    ms = (time.perf_counter() - start) * 1000
    st.caption(f"{len(results):,} matching products (not ranked, in product-id order) · {ms:.1f} ms")
    if not results:
        st.info("No product contains all of those words. Try OR instead of AND, or fewer words.")
    for n, r in enumerate(results[:top_k], start=1):
        show_product(r, f"{n}.")
    if len(results) > top_k:
        st.caption(f"... and {len(results) - top_k:,} more. Raise \"Results\" in the sidebar to see them.")


def show_compare(query: str, top_k: int) -> None:
    methods = available_ranked()
    runs = {m: ranked_search(m, query, top_k) for m in methods}

    columns = st.columns(len(methods))
    for column, method in zip(columns, methods):
        results, ms = runs[method]
        column.markdown(f"#### {LABEL[method]}")
        column.caption(f"{ms:.1f} ms")
        for r in results:
            column.markdown(f"{r['rank']}. {title_link(r, 60)}  \n"
                            f"<small>{md(r.get('category'))} · {price(r.get('price'))} · "
                            f"`{r['score']:.3f}`</small>", unsafe_allow_html=True)

    # How much the methods agree: products shared by each pair's top-k lists.
    st.markdown("#### Overlap between methods")
    st.caption(f"How many of the top {top_k} products each pair of methods has in common.")
    ids = {m: {r["product_id"] for r in runs[m][0]} for m in methods}
    table = {LABEL[a]: {LABEL[b]: len(ids[a] & ids[b]) for b in methods} for a in methods}
    st.dataframe(table, use_container_width=True)
    missing_notes = []
    if not link_graph_ready():
        missing_notes.append(
            "BM25 + PageRank and BM25 + HITS are hidden: the link graph is not built yet (see the sidebar)."
        )
    if not dense_ready():
        missing_notes.append(
            "Dense and Hybrid are hidden: the embeddings are not built yet (see the sidebar)."
        )
    if missing_notes:
        st.caption(" ".join(missing_notes))


# ---------- RAG ----------

_CITATION = re.compile(r"\[(\d+)\]")


def link_citations(text: str, products: list[dict]) -> str:
    """[2] in the answer -> a link to product 2's source page."""
    def link(match):
        n = int(match.group(1))
        if 1 <= n <= len(products) and products[n - 1].get("source_url"):
            return f"[\\[{n}\\]]({products[n - 1]['source_url']})"
        return match.group(0)
    return _CITATION.sub(link, text)


def show_rag(question: str, top_k: int, method: str, llm_provider: str) -> None:
    from product_search_analysis.rag.bot import NO_RESULTS, ShopBot
    from product_search_analysis.rag.llm import LLMError
    from product_search_analysis.rag.prompt import build_messages

    llm = get_llm(llm_provider)
    # Changing an unrelated widget reruns the page: reuse the answer instead of asking the LLM again.
    key = (question, method, top_k, llm.provider, llm.model)
    cached = st.session_state.get("rag_answer")
    if cached and cached["key"] == key:
        answer, products, timings = cached["text"], cached["products"], cached["timings"]
        st.markdown(link_citations(answer, products))
    else:
        bot = ShopBot(retriever=get_retriever(), llm=llm, details=get_details(),
                      method=method, top_k=top_k)
        start = time.perf_counter()
        if method in NEEDS_DENSE and dense_loader().is_alive():
            ranked_search(method, "warm up", 1)            # wait for the model outside the timer
            start = time.perf_counter()
        products = bot.find_products(question)
        timings = {"retrieval": time.perf_counter() - start}
        if not products:
            answer = NO_RESULTS
            st.markdown(answer)
        else:
            box, answer = st.empty(), ""
            try:
                with st.spinner(f"Asking {llm.model} ({llm.provider})..."):
                    for piece in bot.llm.stream(build_messages(question, products)):
                        if not answer:
                            timings["first_token"] = time.perf_counter() - start
                        answer += piece
                        box.markdown(link_citations(answer, products) + " ▌")
            except LLMError as error:
                st.error(str(error))
                st.caption("The products the answer would have used are below.")
            box.markdown(link_citations(answer, products))
        timings["total"] = time.perf_counter() - start
        if answer:
            st.session_state["rag_answer"] = {"key": key, "text": answer, "products": products,
                                              "timings": timings}

    parts = [f"search {timings['retrieval']:.2f}s"]
    if "first_token" in timings:
        parts.append(f"first word {timings['first_token']:.2f}s")
    parts.append(f"full answer {timings['total']:.2f}s")
    st.caption(f"{LABEL[method]} retrieval · {llm.provider} ({llm.model}) · " + " | ".join(parts))

    if products:
        st.markdown("#### Sources")
        for n, p in enumerate(products, start=1):
            show_product(p, f"[{n}]", p.get("score"))


# ---------- page ----------

def set_query(text: str) -> None:
    st.session_state["query"] = text


def sidebar() -> tuple[str, int, str, str]:
    with st.sidebar:
        st.header("Search method")
        label = st.radio("Method", list(METHODS), label_visibility="collapsed")
        method, help_text = METHODS[label]
        st.caption(help_text)

        rag_method = "hybrid"
        llm_provider = "ollama"
        if method == "rag":
            from product_search_analysis.rag.llm import has_openai_api_key, resolve_provider
            provider_choices = ["openai", "ollama"]
            default_provider = resolve_provider()
            llm_provider = st.selectbox(
                "LLM provider",
                provider_choices,
                index=provider_choices.index(default_provider),
                format_func=LLM_PROVIDERS.get,
            )
            if llm_provider == "ollama":
                ollama_loader()
            elif not has_openai_api_key():
                st.warning("`OPENAI_API_KEY` (or `OPEN_AI_KEY`) is not set in `.env`. "
                           "Add it and restart the app, or pick Ollama.")
            choices = available_ranked()
            default_index = choices.index("hybrid") if "hybrid" in choices else len(choices) - 1
            rag_method = st.selectbox("Find products with", choices, index=default_index,
                                      format_func=LABEL.get)
            top_k = st.slider("Products given to the LLM", 1, 10, 5,
                              help="Fewer = shorter prompt = faster answer.")
        else:
            top_k = st.slider("Results", 5, 50, 10, step=5)

        if method == "boolean":
            st.markdown("**Syntax**  \n`AND` `OR` `NOT` `\"exact phrase\"` `( )`  \n"
                        "Words next to each other are ANDed.")

        st.divider()
        index = get_retriever().index
        st.caption(f"Index: {len(index.docs):,} products · {len(index.postings):,} terms")
        if dense_ready() and dense_loader().is_alive():
            st.caption("⏳ Embedding model still loading; Dense and Hybrid will wait for it.")
        if not link_graph_ready():
            st.warning("BM25 + PageRank and BM25 + HITS need the link graph:\n\n"
                       "`python -m product_search_analysis.ranking.link_analysis`")
        if not dense_ready():
            st.warning("Dense and Hybrid need the embeddings:\n\n"
                       "`pip install sentence-transformers`\n\n"
                       "`python -m product_search_analysis.ranking.dense`")
    return method, top_k, rag_method, llm_provider


def main() -> None:
    if not INDEX_FILE.exists():
        st.error("The search index is not built yet. Build it once (needs DATABASE_URL in .env), "
                 "then reload this page:")
        st.code("python -m product_search_analysis.search.index", language="bash")
        st.stop()

    if dense_ready():
        dense_loader()                     # start loading the embedding model now, in the background
    method, top_k, rag_method, llm_provider = sidebar()

    st.title("🔎 ShopBot Product Search")
    placeholder = "Ask a shopping question..." if method == "rag" else "Search products..."
    query = st.text_input("Query", key="query", placeholder=placeholder, label_visibility="collapsed")

    examples = EXAMPLES.get(method, EXAMPLES["ranked"])
    columns = st.columns(len(examples))
    for column, example in zip(columns, examples):
        column.button(example, on_click=set_query, args=(example,), use_container_width=True)

    if method in NEEDS_DENSE and not dense_ready():
        st.warning(f"{LABEL[method]} needs the embeddings; see the sidebar. Pick BM25 meanwhile.")
        st.stop()
    if method in NEEDS_LINK_GRAPH and not link_graph_ready():
        st.warning(f"{LABEL[method]} needs the link graph; see the sidebar. Pick BM25 meanwhile.")
        st.stop()
    if not query.strip():
        st.caption("Type a query and press Enter, or click an example.")
        return

    if method == "boolean":
        show_boolean(query, top_k)
    elif method == "compare":
        show_compare(query, top_k)
    elif method == "rag":
        show_rag(query, top_k, rag_method, llm_provider)
    else:
        show_ranked(method, query, top_k)


main()
