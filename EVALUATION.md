# Evaluation: how the ranking methods compare, and where they fail

Numbers come from `data/benchmark/benchmark_2026-12-17_202618.md`: 28 queries, 4,207 products,
top 10 results per method. To reproduce them:

```bash
python -m product_search_analysis.ranking.benchmark
```

A result counts as relevant if its product category is one the query expects, for example
`speaker` or `audio` for "bluetooth speaker". Section 4 explains why this is only approximate.

## 1. Results

| method | P@5 | P@10 | R@10 | F1@10 | MAP@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + cosine | 0.586 | 0.568 | 0.069 | 0.093 | 0.480 | 0.725 | 0.585 | 2.2 |
| BM25 | 0.764 | 0.736 | 0.096 | 0.128 | 0.681 | 0.884 | 0.758 | 1.1 |
| Dense (MiniLM) | 0.871 | 0.846 | 0.098 | 0.135 | 0.788 | **0.910** | 0.858 | 34.3 |
| Hybrid (BM25 + dense, RRF) | **0.886** | **0.861** | **0.106** | **0.145** | **0.824** | 0.891 | **0.871** | 18.6 |

nDCG@10 by query type:

| query type | TF-IDF | BM25 | Dense | Hybrid |
|---|---|---|---|---|
| keyword ("4k smart tv") | 0.700 | 0.813 | 0.874 | **0.903** |
| brand ("jbl speaker") | 0.592 | 0.798 | 0.862 | **0.937** |
| natural language ("cheap phone with a big battery") | 0.318 | 0.604 | **0.818** | 0.750 |

What the numbers say:
- **The order is the same on every metric except MRR:** Hybrid > Dense > BM25 > TF-IDF.
  Dense has a slightly better MRR, meaning it puts a relevant product first a bit more often.
- **Recall@10 is low for all methods by design.** Most queries have over 90 relevant
  products in the collection (up to 928), and only 10 fit in the top 10. For example,
  "graphics card" has 233 relevant products, so the best possible R@10 is 10 / 233 = 0.04.
  Use R@10 and F1@10 to compare methods, not as a score out of 1.
- **Hybrid wins on keyword and brand queries.** When the query names a brand or model, BM25's
  exact word match ("jbl", "thinkpad") adds what the embedding misses. Example: "lenovo
  thinkpad" scores Dense 0.69, Hybrid 1.00.
- **Dense wins on natural-language queries.** BM25 can only match the words the user typed,
  and phrases like "big screen" or "listen to music" rarely appear in product text. Mixing in
  BM25 then pulls Hybrid down on these queries (0.818 → 0.750).
- **Speed:** TF-IDF and BM25 answer in about 1 to 2 ms. Dense and Hybrid need 20 to 35 ms,
  because the query has to be embedded first. All of these are fast enough for a person typing.

## 2. TF-IDF vs BM25: why they rank differently

Both methods score the same words from the same inverted index. They differ in how they
weight them ([rankers.py](product_search_analysis/ranking/rankers.py)):

| | TF-IDF + cosine | BM25 |
|---|---|---|
| Repeated words | log-scaled: 1 + log(tf) | saturates: past a few repeats, more adds almost nothing (k1 = 1.5) |
| Document length | divides by the vector length, so short texts score high | compares to the average length (170 tokens), and only partly (b = 0.75) |
| Query words | cosine of two vectors: one strong match can beat two weaker ones | adds a score per matching word: matching more of the query wins |

The last row explains most of the gap (nDCG 0.585 vs 0.758). The benchmark has clear examples:

- **"mini pc" (TF-IDF 0.18, BM25 0.94).** TF-IDF's top result is "G-Case iPad Mini 6|7", a
  12-token text that contains "mini" twice and "pc" never. Its short vector gives a high cosine
  from one word. BM25 ranks "Framework Desktop Ryzen AI Max" first, because it contains
  *both* "mini" and "pc".
- **"samsung galaxy phone" (TF-IDF 0.09, BM25 0.51).** TF-IDF's top result is "Samsung Wireless
  Charger (In Stock)", a 50-token listing that says "galaxy" 10 times in its compatibility list.
  Cosine rewards that density. BM25 caps the effect of repeats, so real Galaxy phones, which
  also contain "phone", rank higher.
- **"iphone case" is the opposite (TF-IDF 0.84, BM25 0.69).** Here the short titles really are
  the answer ("Silicon Case iPhone 15 Pro"). BM25 ranks "iPhone Duo Case" (shop category
  `tablet-case`) first, and section 4 shows that this is the label's mistake, not BM25's.

So TF-IDF favours short, dense listings, and BM25 favours listings that match more of the query.
Both are word matchers, so both fail when the user's words differ from the shop's words.

## 3. Weak queries: what went wrong and why

These are the queries where the best lexical method (BM25) scores 0.6 or below.

| query | TF-IDF | BM25 | Dense | Hybrid | main cause |
|---|---|---|---|---|---|
| protect my tablet from scratches | 0.00 | 0.00 | 0.14 | 0.07 | stop words + intent |
| computer for office work | 0.11 | 0.14 | 0.76 | 0.49 | words appear in accessory listings |
| graphics card | 0.07 | 0.25 | 0.93 | 0.53 | words appear in PC specs |
| gaming monitor | 0.25 | 0.22 | 0.70 | 0.93 | "monitor" means two things |
| portable battery to charge my phone when traveling | 0.06 | 0.55 | 0.91 | 0.77 | vocabulary mismatch |

**"protect my tablet from scratches": every method fails.**
- The user wants a *tablet case*. The query never says "case", and the products never say "protect
  my tablet".
- TF-IDF returns five WD external hard drives ("WD **My** Book", "**My** Passport"). The word
  "my" is not in our stop-word list ([text.py](product_search_analysis/search/text.py)), and
  it appears in only 21 products, almost all WD drives. That gives it the highest IDF in the
  query (5.3, against 2.6 for "tablet").
- BM25 returns kids' tablets. The top one has a 510-token description that says "tablet"
  31 times and "protect" 10 times (for example, "Eye Protection").
- Dense returns phone cases. It understands "protect from scratches", but not that the case is
  for a tablet.
- **Fix:** add pronouns ("my", "me", "i", "we") to the stop words; a cross-encoder reranker
  could also help with this kind of intent.

**"computer for office work".**
- BM25's first result is a Bluetooth headset, and TF-IDF's is a keyboard. Accessory listings are
  written to match these exact words ("Computer Keyboard for PC Laptop Desktop Home Office").
- Dense understands that the user wants a computer: 4 of its top 5 are laptops or PCs.

**"graphics card".**
- TF-IDF and BM25 rank Dell desktops and a Chromebook first, because their spec lines say
  "Integrated **Graphics**" and "SD **Card** reader".
- Dense returns real cards, all five of its top results being "VGA Card ASUS ... RTX".
- Hybrid lands in between (0.53), because RRF gives the two lists equal weight.

**"gaming monitor".**
- In product text "monitor" also means *heart-rate monitor*, so BM25 ranks smartwatches at #2
  and #3. Of the 108 products with "monitor" in the title, 24 are smartwatches.
- Dense sees that "gaming monitor" means a screen: its top 4 are Dell gaming monitors.
- Here Hybrid (0.93) beats both: BM25 adds a Samsung monitor that Dense missed, and Dense
  pushes the smartwatches down.

**"portable battery to charge my phone when traveling".**
- The shop's term is "power bank", which the user never types.
- TF-IDF returns the same five WD drives as above, again because of "my" (0.06). BM25 does
  better (0.55): "portable", "charge" and "battery" appear in power-bank listings, and three of
  its top five are power banks.
- Dense maps the meaning to "power bank" (0.91).

**What the failures have in common:**
1. Lexical methods fail on vocabulary mismatch (what users say vs what shops write).
2. Lexical methods fail on words with several meanings ("monitor", "graphics", "card").
3. All methods can be misled by a word that the stop-word list should drop.

Dense embeddings fix the first two, and that is why Dense and Hybrid lead. Exact names still
need BM25, and that is why Hybrid beats Dense on brand queries.

## 4. Limits of this evaluation

Relevance comes from the shop's category, not from a person's judgment. We read the top results
for the weak queries above, and the categories are sometimes wrong in both directions:

- **Correct results marked not relevant.**
  - "Anitech Speaker Wireless Bluetooth" and "Razer Leviathan Mini Bluetooth Speaker" are filed
    under `computer-accessories`. That costs every method points on "bluetooth speaker", and
    Dense most, since it ranks Anitech first.
  - "iPhone Duo Case" is filed as `tablet-case`.
- **Wrong results marked relevant.** "Ubuntu 22.04 Linux Operating System" is filed as `laptop`,
  so it counts as a correct answer to "computer for office work".

So scores can differ by about 0.1 on single queries, and close calls (Dense vs Hybrid overall)
should not be over-read. The big gaps (TF-IDF vs the rest, lexical vs dense on natural language)
are much larger than this noise.

**Next steps:**
1. Hand-judge the top 10 of each method for at least 10 of the 28 queries. That's at most 400
   products, and fewer because the methods overlap. Then re-run the metrics on those labels.
2. Add the pronouns to the stop words and re-run. We expect "protect my tablet…" and
   "portable battery…" to improve for TF-IDF and BM25.
3. Try weighting the RRF towards Dense for natural-language queries, or rerank the hybrid top 50
   with a cross-encoder. This would recover cases like "graphics card", where Hybrid
   (0.53) loses to Dense (0.93).
