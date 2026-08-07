# Data provenance

## Why the corpus text is not in this repository

The corpus is assembled from three sources with different terms. Counted by retrieval chunk:

| terms recorded on the chunk | chunks | redistributable here |
|---|---|---|
| U.S. Government public domain (USDA FoodData Central) | 1,400 | yes |
| Europe PMC, declared CC-BY | 1,792 | yes, with attribution |
| Europe PMC, declared CC0 | 10 | yes |
| wger.de, CC-BY-SA 4.0 / 3.0 / CC0 per exercise | 769 | yes, with attribution and share-alike |
| Europe PMC, declared CC-BY-SA / CC-BY-ND | 25 | mixed |
| Europe PMC, declared CC-BY-NC / NC-ND / NC-SA | 501 | non-commercial only |
| Europe PMC, "abstract redistributed for research; see source record" | 1,162 | unclear |

About 30% of the chunks carry NC, ND or unclear terms. ND in particular is a problem for this
corpus specifically: chunking an abstract into 900-character pieces is plausibly a derivative
work, which is exactly what an ND licence does not allow. Rather than publish 5,659 records
under a licence that only fits 3,971 of them, the text stays out.

## What ships instead

`corpus/corpus_manifest.jsonl`, one line per chunk:

```json
{"doc_id": "wger-00000-00", "parent_id": "wger-00000", "source": "wger",
 "source_url": "https://wger.de/en/exercise/1962/view/", "title": "Step Jack",
 "category": "exercise_technique", "licence": "...", "n_chars": 412, "sha256": "..."}
```

Identifiers, URLs, titles and hashes are facts about the records rather than the expression in
them. Every gold label in `eval/` references a `doc_id`, so the manifest is what connects the
evaluation sets back to their sources, and the SHA-256 lets you check whether a rebuild produced
byte-identical text.

## Rebuilding

```bash
export CONTACT_EMAIL="you@example.com"
python3 src/build_corpus.py
```

It fetches from `https://wger.de/api/v2/`, `https://fdc.nal.usda.gov/` and
`https://europepmc.org/`, then chunks with sentence-aware greedy packing (900-character target,
150-character overlap, chunks under 40 characters dropped).

### Known limitation of this arrangement

`doc_id` is positional (`euro-02712-03` is the fourth chunk of the 2712th Europe PMC record in
fetch order), not a hash of the content. A rebuild reproduces the same IDs only if the three
APIs return the same records in the same order. Europe PMC search results and the wger database
both change over time, so a rebuild months from now will drift, and some gold labels will point
at chunks that no longer carry the same text. The `sha256` column is there so that drift is
detectable rather than silent: compare it after a rebuild and you will know exactly which labels
moved.

Making `doc_id` content-addressed would fix this properly. It was not worth re-running the whole
suite to change an identifier scheme, so it is written down here instead of quietly ignored.

## Attribution

- **Europe PMC** — https://europepmc.org/ — per-record licences as recorded in the manifest.
- **USDA FoodData Central, SR Legacy** — https://fdc.nal.usda.gov/ — U.S. Government work, public domain.
- **wger** — https://wger.de/ — open exercise database, AGPL-3.0 project, per-exercise text under CC-BY-SA 4.0, CC-BY-SA 3.0 or CC0 as recorded.
