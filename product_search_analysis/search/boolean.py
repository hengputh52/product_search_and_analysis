"""Boolean query engine over the inverted index.

Supports: AND OR NOT "exact phrase" "ordered proximity"~N ( grouping ).
N counts extra token positions in total; matches cannot cross field boundaries.
Precedence (tightest first):  phrase / () , NOT , AND , OR
Adjacent terms are ANDed implicitly, so  `bluetooth speaker`  ==  `bluetooth AND speaker`.
Operators are case-insensitive (AND / and both work).

    from product_search_analysis.search import search_boolean
    search_boolean('(speaker OR headphones) AND bluetooth NOT sony')
"""
import re
from bisect import bisect_left

from product_search_analysis.search.index import load_index
from product_search_analysis.search.text import normalize_compounds, tokenize_with_positions

# A query splits into: a "quoted phrase", a single parenthesis, or a run of other chars.
_LEX_RE = re.compile(r'"[^"]*"(?:~[^\s()]*)?|[()]|[^\s()"]+')
_OPERATORS = {"AND", "OR", "NOT"}


def _lex(query: str) -> list[str]:
    query = query or ""
    if query.count('"') % 2:
        raise ValueError('Unclosed double quote in query')
    return _LEX_RE.findall(normalize_compounds(query))


def _atom(token: str):
    """A phrase ("a b") or a word -> an AST leaf. Both go through tokenize()."""
    slop = 0
    quoted = token.startswith('"')
    if quoted:
        match = re.fullmatch(r'"([^"]*)"(?:~(\d+))?', token)
        if not match:
            raise ValueError('Phrase proximity must be a non-negative integer, e.g. "power bank"~2')
        token = match[1]
        slop = int(match[2] or 0)
    positioned = tokenize_with_positions(token)
    terms = [term for term, _ in positioned]
    offsets = [pos - positioned[0][1] for _, pos in positioned]
    if quoted:
        return ("PHRASE", terms, offsets, slop)
    if len(terms) == 1:
        return ("TERM", terms[0])
    return ("PHRASE", terms, offsets, slop)


class _Parser:
    """Recursive-descent parser. Grammar (loosest to tightest):
        or_expr  := and_expr (OR and_expr)*
        and_expr := not_expr ((AND)? not_expr)*     # AND is optional between atoms
        not_expr := NOT not_expr | atom
        atom     := '(' or_expr ')' | phrase | term
    """

    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.pos = 0

    def parse(self):
        node = self._or()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected token in query: {self._peek()!r}")
        return node

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self):
        token = self._peek()
        self.pos += 1
        return token

    def _is_op(self, name: str) -> bool:
        token = self._peek()
        return (token is not None and token not in ("(", ")")
                and not token.startswith('"') and token.upper() == name)

    def _or(self):
        node = self._and()
        while self._is_op("OR"):
            self._next()
            node = ("OR", node, self._and())
        return node

    def _and(self):
        node = self._not()
        while True:
            token = self._peek()
            if token is None or token == ")" or self._is_op("OR"):
                break
            if self._is_op("AND"):          # explicit AND
                self._next()
            node = ("AND", node, self._not())   # ...or implicit AND between adjacent atoms
        return node

    def _not(self):
        if self._is_op("NOT"):
            self._next()
            return ("NOT", self._not())
        return self._atom()

    def _atom(self):
        token = self._peek()
        if token is None:
            raise ValueError("Unexpected end of query")
        if token == "(":
            self._next()
            node = self._or()
            if self._next() != ")":
                raise ValueError("Missing closing ')'")
            return node
        if token == ")":
            raise ValueError("Unexpected ')'")
        if token.upper() in _OPERATORS:
            raise ValueError(f"Expected a term or phrase, got operator {token!r}")
        self._next()
        return _atom(token)


def _intersect(left: list[str], right: list[str]) -> list[str]:
    """Intersect sorted unique document IDs using two pointers."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            result.append(left[i])
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return result


def _union(left: list[str], right: list[str]) -> list[str]:
    """Union sorted unique document IDs using two pointers."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            result.append(left[i])
            i += 1
            j += 1
        elif left[i] < right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return result + left[i:] + right[j:]


def _difference(left: list[str], right: list[str]) -> list[str]:
    """Return left minus right, preserving sorted unique document IDs."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
        elif left[i] < right[j]:
            result.append(left[i])
            i += 1
        else:
            j += 1
    return result + left[i:]


def _phrase_docs(index, terms, offsets=None, slop=0) -> list[str]:
    """Ordered phrase match with at most slop *extra* positions in total.

Query stop-word gaps are minimum distances between retained terms. With slop=0
they must match exactly. Field ranges prohibit even wide proximity queries from
crossing fields. Removed stop words themselves cannot be verified by this index.
"""
    offsets = list(range(len(terms))) if offsets is None else offsets
    postings = [index.positions(t) for t in terms]
    if not terms or any(not p for p in postings):
        return []
    ordered = sorted(postings, key=len)
    candidates = list(ordered[0])
    for p in ordered[1:]:
        candidates = _intersect(candidates, list(p))
    result = []
    for doc in candidates:
        for start in postings[0][doc]:
            ranges = getattr(index, "field_ranges", {}).get(doc, [])
            field_end = next((end for begin, end in ranges if begin <= start <= end), float("inf"))
            limit = min(field_end, start + offsets[-1] + slop)
            previous = start
            for i, posting in enumerate(postings[1:], start=1):
                positions = posting[doc]
                target = previous + offsets[i] - offsets[i - 1]
                at = bisect_left(positions, target)
                if at == len(positions) or positions[at] > limit:
                    break
                previous = positions[at]
            else:
                result.append(doc)
                break
    return result


def _and_leaves(node):
    if node[0] == "AND":
        yield from _and_leaves(node[1])
        yield from _and_leaves(node[2])
    else:
        yield node


def _evaluate(node, index) -> list[str]:
    kind = node[0]
    if kind == "TERM":
        return list(index.positions(node[1]))
    if kind == "PHRASE":
        return _phrase_docs(index, *node[1:])
    if kind == "AND":
        lists = sorted((_evaluate(leaf, index) for leaf in _and_leaves(node)), key=len)
        result = lists[0]
        for posting in lists[1:]:
            if not result:
                break
            result = _intersect(result, posting)
        return result
    if kind == "OR":
        return _union(_evaluate(node[1], index), _evaluate(node[2], index))
    if kind == "NOT":
        return _difference(list(index.docs), _evaluate(node[1], index))
    raise ValueError(f"Unknown node: {node!r}")


def search_boolean(query: str, index=None) -> list[dict]:
    """Run a Boolean query and return matching products, ordered by product_id.

    Each result is {"product_id", "title", "source_url", "brand", "category", "price", ...}.
    `index` defaults to the one saved on disk (load_index); pass one in for tests.
    """
    index = index if index is not None else load_index()
    tokens = _lex(query)
    if not tokens:
        return []
    index.finalize()
    doc_ids = _evaluate(_Parser(tokens).parse(), index)
    return [{"product_id": doc_id, **index.docs[doc_id]} for doc_id in doc_ids]
