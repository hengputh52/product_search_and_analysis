# Evaluation: how the ranking methods compare, and where they fail

Numbers come from `data/benchmark/benchmark_2026-12-21_124438.md`: 38 queries, 4,207 products,
top 10 results per method. To reproduce them:

```bash
python -m product_search_analysis.ranking.benchmark
```

The 38 queries come in four groups: 16 keyword ("4k smart tv"), 5 brand ("jbl speaker"),
7 natural-language ("cheap phone with a big battery") and 10 Khmer ("ទូរស័ព្ទដៃ", mobile phone).

A result counts as relevant if its product category is one the query expects, for example
`speaker` or `audio` for "bluetooth speaker". A few queries also require words in the title.
Section 5 explains why this is only approximate.

## 1. Results

| method | P@5 | P@10 | R@10 | F1@10 | MAP@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + cosine | 0.437 | 0.432 | 0.052 | 0.070 | 0.040 | 0.491 | 0.431 | 4.3 |
| BM25 | 0.558 | 0.534 | 0.070 | 0.094 | 0.064 | 0.577 | 0.541 | 1.6 |
| BM25 + PageRank | 0.563 | 0.542 | 0.071 | 0.095 | 0.065 | 0.580 | 0.549 | 5.1 |
| BM25 + HITS | 0.568 | 0.545 | 0.071 | 0.095 | 0.065 | 0.612 | 0.556 | 47.4 |
| Dense (MiniLM, passages) | 0.647 | 0.650 | 0.070 | 0.097 | 0.062 | 0.701 | 0.656 | 24.5 |
| Hybrid (BM25 + dense, RRF) | **0.668** | **0.671** | **0.079** | **0.109** | **0.075** | **0.702** | **0.675** | 11.0 |

nDCG@10 by query group:

| query group | TF-IDF | BM25 | BM25 + PageRank | BM25 + HITS | Dense | Hybrid |
|---|---|---|---|---|---|---|
| keyword | 0.675 | 0.778 | 0.788 | 0.810 | 0.845 | **0.883** |
| brand | 0.508 | 0.728 | 0.754 | 0.742 | 0.830 | **0.925** |
| natural language | 0.387 | 0.545 | 0.547 | 0.545 | **0.767** | 0.714 |
| Khmer | 0.032 | 0.065 | 0.065 | 0.065 | **0.191** | **0.191** |

Are the differences real? Paired tests on nDCG@10 over the 38 queries (W/T/L = queries won,
tied and lost by the first method):

| comparison | mean gain | W/T/L | paired t-test p | Wilcoxon p |
|---|---:|---:|---:|---:|
| BM25 vs TF-IDF | +0.110 | 18/15/5 | 0.001 | 0.001 |
| Dense vs BM25 | +0.115 | 17/10/11 | 0.012 | 0.017 |
| Hybrid vs BM25 | +0.134 | 20/14/4 | 0.0003 | 0.0006 |
| Hybrid vs Dense | +0.019 | 13/21/4 | 0.44 | 0.19 |

What the numbers say:
- **The order is the same on almost every metric:** Hybrid > Dense > BM25 + link analysis >
  BM25 > TF-IDF. The first three gaps in the table above are significant (p < 0.05).
  **Hybrid vs Dense is not** (p = 0.44): on this benchmark the two are about equal.
- **The Khmer group pulls every score down.** Without its 10 queries, Hybrid's nDCG@10 would be
  about 0.85. Section 4 explains why Khmer fails.
- **Recall@10 and MAP@10 are low for all methods by design.** Most queries have over 90 relevant
  products in the collection, and only 10 fit in the top 10. For example, "graphics card" has
  233 relevant products, so the best possible R@10 is below 0.05. MAP uses the lecture-slide
  formula, which divides by *all* relevant products, so it is just as small. Use R@10, F1@10 and
  MAP@10 to compare methods, not as a score out of 1.
- **Hybrid wins on keyword and brand queries.** When the query names a brand or model, BM25's
  exact word match ("jbl", "thinkpad") adds what the embedding misses. Example: "lenovo
  thinkpad" scores Dense 0.55, Hybrid 0.93.
- **Dense wins on natural-language queries.** BM25 can only match the words the user typed,
  and phrases like "big screen" or "office work" rarely appear in product text. Mixing in BM25
  then pulls Hybrid down on these queries (0.767 → 0.714).
- **Speed:** BM25 answers in under 2 ms, TF-IDF in about 4 ms. Dense and Hybrid need 10 to 25 ms,
  because the query has to be embedded first. HITS is the slowest (47 ms), because it builds a
  small graph around each query's results. Timings vary between runs on the same laptop, so
  compare only the size of the gap. All of these are fast enough for a person typing.

## 2. TF-IDF vs BM25: why they rank differently

Both methods score the same words from the same inverted index. They differ in how they
weight them ([rankers.py](product_search_analysis/ranking/rankers.py)):

| | TF-IDF + cosine | BM25 |
|---|---|---|
| Repeated words | log-scaled: 1 + log(tf) | saturates: past a few repeats, more adds almost nothing (k1 = 1.5) |
| Document length | divides by the vector length, so short texts score high | compares to the average length (224 tokens), and only partly (b = 0.75) |
| Query words | cosine of two vectors: one strong match can beat two weaker ones | adds a score per matching word: matching more of the query wins |

The last row explains most of the gap (nDCG 0.431 vs 0.541, significant). The benchmark has
clear examples:

- **"mini pc" (TF-IDF 0.00, BM25 0.64).** TF-IDF's top results are "G-Case iPad Mini 6|7" and
  other short tablet-case titles that contain "mini" and never "pc". A short vector gives a high
  cosine from one word. BM25 puts three real mini PCs (Framework Desktop, Ninkear L20,
  Mac Mini) in its top 5, because they contain *both* words.
- **"samsung galaxy phone" (TF-IDF 0.00, BM25 0.31).** TF-IDF's top result is "Samsung Wireless
  Charger (In Stock)", whose short listing repeats "galaxy" in its compatibility list, followed by
  short Galaxy case titles. Cosine rewards that density. BM25 still ranks cases first, but it
  caps the effect of repeats, so a real phone ("Samsung Galaxy S26 Ultra ... Smartphone") reaches
  #4.
- **"iphone case" is the opposite (TF-IDF 0.85, BM25 0.64).** Here the short titles really are
  the answer ("Silicon Case iPhone 15 Pro"). BM25 ranks "iPhone Duo Case" (shop category
  `tablet-case`) first, and section 5 shows that this is the label's mistake, not BM25's.

So TF-IDF favours short, dense listings, and BM25 favours listings that match more of the query.
Both are word matchers, so both fail when the user's words differ from the shop's words.

## 3. Link analysis: PageRank and HITS

Both methods re-score BM25's results with a product graph: each product links to its most
similar products (cosine similarity of the embeddings).
- **PageRank** adds a global "importance" score, computed once.
- **HITS** builds a small graph around each query's top results and adds the authority score.

They give a small, consistent gain over plain BM25 (nDCG 0.541 → 0.549 and 0.556), largest on
keyword and brand queries, for example "usb c fast charger" goes from 0.86 to 0.92 and 1.00.
They cannot help when BM25's word matches are wrong: on "graphics card" and "computer for
office work" all three score 0. A product catalog has no real hyperlinks, so the graph is built
from similarity; on the web, links carry more information than this.

## 4. Weak queries: what went wrong and why

These are the English queries where the best lexical method (BM25) scores 0.6 or below, plus
the Khmer group.

| query | TF-IDF | BM25 | Dense | Hybrid | main cause |
|---|---|---|---|---|---|
| protect my tablet from scratches | 0.00 | 0.00 | 0.13 | 0.00 | intent: wants a case |
| computer for office work | 0.09 | 0.00 | 0.73 | 0.41 | words appear in accessory listings |
| graphics card | 0.00 | 0.00 | 0.60 | 0.07 | words appear in PC specs |
| samsung galaxy phone | 0.00 | 0.31 | 0.93 | 1.00 | accessories mention the phone |
| gaming monitor | 0.39 | 0.36 | 0.79 | 0.86 | "monitor" means two things |
| big screen to watch movies in the living room | 0.24 | 0.56 | 1.00 | 1.00 | vocabulary mismatch |
| Khmer queries (average of 10) | 0.03 | 0.07 | 0.19 | 0.19 | models can't read Khmer |

**"protect my tablet from scratches": every method fails.**
- The user wants a *tablet case*. The query never says "case", and the products never say "protect
  my tablet".
- TF-IDF, BM25, Dense and Hybrid all return mostly kids' tablets. BM25's top result is a
  599-token tablet listing (the average is 224) that says "tablet" many times and mentions
  protection.
- The problem is intent, not one word: the right product is a case, and no query word says so.
  Query expansion ("protect" → "case", "screen protector") or a cross-encoder reranker could help.

**"computer for office work".**
- TF-IDF's top 4 are keyboards, and BM25's top 2 are headsets. Accessory listings are written to
  match these exact words ("Computer Keyboard for PC Laptop Desktop Home Office").
- Dense understands that the user wants a computer: its top 5 are Microsoft Surface laptops and
  tablets (and one mislabelled product, see section 5).
- Hybrid lands in between (0.41): its first result is a Samsung smart monitor.

**"graphics card": the clearest case where Hybrid is worse than Dense.**
- TF-IDF and BM25 rank laptops and Dell desktops first, because their spec lines say
  "Integrated **Graphics**" and "SD **card** reader".
- Dense finds two real cards ("VGA Card ASUS ... RTX3080") in its top 5, after MSI gaming laptops.
- Hybrid (0.07) keeps only the gaming laptops. RRF rewards products that appear in *both* lists:
  the laptops mention "NVIDIA graphics" and appear in both, while the real cards appear only in
  Dense's list.

**"samsung galaxy phone".**
- TF-IDF and BM25 return Samsung chargers, earphones and Galaxy cases. Accessory titles name the
  phone they fit, so they match every query word.
- Dense and Hybrid return only phones: the embedding sees that the query is about a phone, not
  something for a phone.

**"gaming monitor".**
- In product text "monitor" also means *heart-rate monitor* or *energy monitoring*. TF-IDF returns
  a monitor stand, cables and a smart plug "with Energy Monitoring"; BM25 has a smartwatch at #3.
  Of the 108 products with "monitor" in the title, 24 are smartwatches.
- Dense sees that "gaming monitor" means a screen: its top 4 are Dell gaming monitors.
- Here Hybrid (0.86) beats both: BM25 adds plain monitors and Dense adds the gaming ones.

**"big screen to watch movies in the living room".**
- The shop's word is "TV", which the user never types. TF-IDF returns a Galaxy Buds case and
  earbuds; BM25 finds TVs from "screen" and "watch", but also a soundbar and a smartwatch.
- Dense maps the meaning to TVs: all of its top 5 are TVs.

**Khmer queries: no method works.**
- Products are almost all described in English, so word matching finds nothing for Khmer words.
  The one mixed query, "laptop សម្រាប់លេងហ្គេម" (laptop for gaming), works only through the
  English word "laptop".
- MiniLM, the dense model, has no Khmer vocabulary: notebook 03 shows it turns 100% of pure
  Khmer text into the unknown token `[UNK]`. Its 0.19 average comes mostly from one query
  (Bluetooth speaker, 0.63), which we treat as chance, not understanding.
- The fix is a multilingual model. `DENSE_MODEL_PROFILE=e5-multilingual` turns 0% of Khmer
  into `[UNK]`, but we have not re-run the benchmark with it yet.

**What the failures have in common:**
1. Lexical methods fail on vocabulary mismatch (what users say vs what shops write).
2. Lexical methods fail on words with several meanings ("monitor", "graphics", "card").
3. Accessory listings name the product they fit, so they match product queries word for word.
4. A query in a language the model doesn't know fails for every method.

Dense embeddings fix the first three, and that is why Dense and Hybrid lead. Exact names still
need BM25, and that is why Hybrid beats Dense on brand queries.

### Stop-word fix: "my" and other pronouns

"my" was not in the stop-word list ([text.py](product_search_analysis/search/text.py)). It
appeared in only 21 products, almost all WD "My Book" and "My Passport" drives, so it got the
highest IDF in any query that used it (5.3, against 2.6 for "tablet"). For example, TF-IDF
returned five WD hard drives for "protect my tablet from scratches". We added the pronouns
`i me my we our he him his she her they them` to the stop words. We kept "us" on purpose: in
product text it usually means "US plug".

Measured on the earlier 28-query benchmark (`data/benchmark/benchmark_2026-12-17_202618.md`
before, `benchmark_2026-12-18_084402.md` after):

| | before | after |
|---|---|---|
| "portable battery to charge my phone…", TF-IDF nDCG@10 | 0.06 | 0.45 |
| "portable battery to charge my phone…", BM25 nDCG@10 | 0.55 | 0.61 |
| all queries, TF-IDF nDCG@10 | 0.585 | 0.599 |

No other query changed by more than 0.01. Dense is unchanged, because it reads the raw text
and does not use the stop-word list.

## 5. Limits of this evaluation

Relevance comes from the shop's category, not from a person's judgment. We read the top results
for the weak queries above, and the categories are sometimes wrong in both directions:

- **Correct results marked not relevant.**
  - "Anitech Speaker Wireless Bluetooth" and "Speaker Razer Leviathan Mini Bluetooth Speaker" are filed
    under `computer-accessories`, which costs every method points on "bluetooth speaker".
  - "iPhone Duo Case" is filed as `tablet-case`. This is why Dense scores only 0.27 on
    "iphone case": its top 5 are all iPhone Duo cases.
- **Wrong results marked relevant.** "Ubuntu 22.04 Linux Operating System" is filed as `laptop`,
  so it counts as a correct answer to "computer for office work", where Dense ranks it first.

So scores can differ by about 0.1 on single queries, and close calls (Dense vs Hybrid overall)
should not be over-read. The big gaps (TF-IDF vs the rest, lexical vs dense on natural language)
are much larger than this noise, and the significance tests in section 1 confirm them.

The code for human judgments is ready (`ranking/qrels.py`, `benchmark --qrels`), but
`data/benchmark/qrels_pool.json` has no grades yet.

**Next steps:**
1. Hand-grade the top 10 of each method for at least 10 queries (at most 400 products, fewer
   because the methods overlap) and re-run with `--qrels`.
2. Re-run the benchmark with `DENSE_MODEL_PROFILE=e5-multilingual` to test the Khmer queries.
3. Weight the RRF towards Dense for natural-language queries, or rerank the hybrid top 50 with a
   cross-encoder. This would recover cases like "graphics card", where Hybrid (0.07) loses to
   Dense (0.60).
