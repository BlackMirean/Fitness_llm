"""Stage 0 -- build a real, citable fitness + nutrition corpus.

Sources (all public, all recorded with a source_url and a licence):

  1. wger.de open exercise database   -- AGPL-3.0, https://wger.de/api/v2/
     Exercise name + description + primary/secondary muscles + equipment +
     category.  Gives us the "movement technique / equipment" slice and, more
     importantly, real structured metadata (muscle group, equipment) that
     stage 7.2 metadata filtering needs.

  2. USDA FoodData Central, SR Legacy release -- U.S. public domain,
     https://fdc.nal.usda.gov/  Per-100 g macro/micro profile for ~7.8k foods.
     Gives the "nutrition numbers" slice.

  3. Europe PMC REST API -- https://europepmc.org/  Abstracts of peer reviewed
     sports-science / nutrition literature retrieved by topic query.  Abstract
     text is redistributed here for research evaluation only; per-record
     licence (where the source declares one) is kept in the metadata.
     Gives the "why / physiology / injury / programming" slice.

Wikipedia was in the original plan but en.wikipedia.org is unreachable from the
training host (HTTP 503 / connection refused, with and without the proxy), so
Europe PMC replaces it.  This is recorded in RESULTS.md.

Output: corpus/raw_docs.jsonl   (un-chunked source documents)
        corpus/corpus.jsonl     (chunked, the retrieval unit)
        corpus/corpus_stats.json
"""
import io
import json
import os
import re
import sys
import time
import zipfile

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

# Europe PMC and USDA both ask callers to identify themselves. Set CONTACT_EMAIL
# before a full rebuild so they have someone to reach if a fetch misbehaves.
_CONTACT = os.environ.get("CONTACT_EMAIL", "").strip()
UA = {"User-Agent": "fitness-rag-eval/0.1 (research evaluation"
                    + ("; contact " + _CONTACT if _CONTACT else "") + ")"}
S = requests.Session()
S.headers.update(UA)


def get(url, params=None, tries=4, timeout=60):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            print(f"  [http {r.status_code}] {url}")
        except Exception as e:
            print(f"  [err] {e}")
        time.sleep(2 * (i + 1))
    return None


# --------------------------------------------------------------- 1. wger
def build_wger():
    print("== wger ==")
    # muscle + equipment + category lookup tables
    def table(ep, field):
        out, url = {}, f"https://wger.de/api/v2/{ep}/?limit=200&format=json"
        while url:
            r = get(url)
            if r is None:
                break
            j = r.json()
            for it in j["results"]:
                out[it["id"]] = it.get(field) or it.get("name") or str(it["id"])
            url = j.get("next")
        return out

    muscles = table("muscle", "name")
    equipment = table("equipment", "name")
    categories = table("exercisecategory", "name")
    print(f"  muscles={len(muscles)} equipment={len(equipment)} categories={len(categories)}")

    docs, url = [], "https://wger.de/api/v2/exerciseinfo/?limit=100&format=json"
    page = 0
    while url:
        r = get(url)
        if r is None:
            break
        j = r.json()
        page += 1
        for base in j["results"]:
            # English translation only (language id 2)
            tr = None
            for t in base.get("translations", []) or []:
                if str(t.get("language")) == "2":
                    tr = t
                    break
            if not tr:
                continue
            name = (tr.get("name") or "").strip()
            desc = html_to_text(tr.get("description") or "")
            if len(desc) < 60 or not name:
                continue
            prim = [m["name"] for m in base.get("muscles", []) if m.get("name")]
            sec = [m["name"] for m in base.get("muscles_secondary", []) if m.get("name")]
            eq = [e["name"] for e in base.get("equipment", []) if e.get("name")]
            cat = (base.get("category") or {}).get("name", "")
            body = [f"{name} is a {cat.lower()} exercise." if cat else f"{name}."]
            if prim:
                body.append("Primary muscles worked: " + ", ".join(prim) + ".")
            if sec:
                body.append("Secondary muscles worked: " + ", ".join(sec) + ".")
            body.append("Equipment required: " + (", ".join(eq) if eq else "none / bodyweight") + ".")
            body.append(desc)
            docs.append({
                "source": "wger",
                "licence": "wger.de open exercise database (AGPL-3.0 project; per-exercise text licence: "
                           + str(tr.get("license_title") or base.get("license", {}).get("short_name", "CC-BY-SA-4.0")) + ")",
                "title": name,
                "text": " ".join(body),
                "source_url": f"https://wger.de/en/exercise/{base['id']}/view/",
                "category": "exercise_technique",
                "meta": {"muscle_group": prim + sec, "equipment": eq,
                         "exercise_category": cat, "food_category": None},
            })
        url = j.get("next")
        if page % 5 == 0:
            print(f"  wger page {page}, docs={len(docs)}")
    print(f"  wger docs: {len(docs)}")
    return docs


TAG = re.compile(r"<[^>]+>")


def html_to_text(s):
    s = re.sub(r"</(p|li|div|br)>", " ", s, flags=re.I)
    s = TAG.sub(" ", s)
    s = (s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
          .replace("&gt;", ">").replace("&#39;", "'").replace("&quot;", '"'))
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------- 2. USDA
USDA_ZIP = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip"
WANT = {"Protein": "protein_g", "Total lipid (fat)": "fat_g",
        "Carbohydrate, by difference": "carb_g", "Energy": "energy_kcal",
        "Fiber, total dietary": "fiber_g",
        "Sugars, total including NLEA": "sugar_g", "Sugars, total": "sugar_g",
        "Sodium, Na": "sodium_mg", "Calcium, Ca": "calcium_mg",
        "Iron, Fe": "iron_mg", "Potassium, K": "potassium_mg",
        "Cholesterol": "cholesterol_mg",
        "Fatty acids, total saturated": "satfat_g"}


def build_usda(cache="corpus/_usda.zip", limit=1400):
    print("== USDA FoodData Central (SR Legacy) ==")
    if not os.path.exists(cache):
        r = get(USDA_ZIP, timeout=600)
        if r is None:
            print("  USDA download FAILED -> skipping source")
            return []
        with open(cache, "wb") as f:
            f.write(r.content)
    z = zipfile.ZipFile(cache)
    name = [n for n in z.namelist() if n.endswith(".json")][0]
    print(f"  parsing {name} ...")
    data = json.loads(z.read(name).decode("utf-8"))
    foods = data.get("SRLegacyFoods") or list(data.values())[0]
    print(f"  {len(foods)} foods in release")

    import random
    rng = random.Random(C.SEED)
    rng.shuffle(foods)
    docs = []
    for fo in foods:
        desc = (fo.get("description") or "").strip()
        if not desc:
            continue
        cat = ((fo.get("foodCategory") or {}).get("description") or "").strip()
        nut = {}
        for fn in fo.get("foodNutrients", []):
            nm = ((fn.get("nutrient") or {}).get("name") or "")
            un = ((fn.get("nutrient") or {}).get("unitName") or "")
            if nm == "Energy" and un.upper() != "KCAL":
                continue
            if nm in WANT and fn.get("amount") is not None:
                nut.setdefault(WANT[nm], fn["amount"])
        if "energy_kcal" not in nut or "protein_g" not in nut:
            continue
        parts = [f"{desc}."]
        if cat:
            parts.append(f"Food category: {cat}.")
        parts.append(
            "Per 100 g edible portion this food provides "
            f"{nut.get('energy_kcal')} kcal of energy, "
            f"{nut.get('protein_g')} g of protein, "
            f"{nut.get('carb_g', 'unreported')} g of total carbohydrate and "
            f"{nut.get('fat_g', 'unreported')} g of total fat.")
        extra = []
        for k, label, unit in [("fiber_g", "dietary fibre", "g"), ("sugar_g", "total sugars", "g"),
                               ("satfat_g", "saturated fat", "g"), ("sodium_mg", "sodium", "mg"),
                               ("potassium_mg", "potassium", "mg"), ("calcium_mg", "calcium", "mg"),
                               ("iron_mg", "iron", "mg"), ("cholesterol_mg", "cholesterol", "mg")]:
            if k in nut:
                extra.append(f"{label} {nut[k]} {unit}")
        if extra:
            parts.append("It also contains " + ", ".join(extra) + " per 100 g.")
        pk = nut.get("protein_g", 0) * 4
        if nut.get("energy_kcal"):
            parts.append(f"Protein supplies about {round(100 * pk / max(nut['energy_kcal'], 1))}% "
                         "of the energy in this food, which matters when hitting a daily protein target.")
        docs.append({
            "source": "usda_fdc_sr_legacy",
            "licence": "U.S. Government public domain (USDA FoodData Central)",
            "title": desc,
            "text": " ".join(parts),
            "source_url": f"https://fdc.nal.usda.gov/fdc-app.html#/food-details/{fo.get('fdcId')}/nutrients",
            "category": "nutrition_facts",
            "meta": {"muscle_group": [], "equipment": [], "exercise_category": None,
                     "food_category": cat, "nutrients": nut},
        })
        if len(docs) >= limit:
            break
    print(f"  USDA docs: {len(docs)}")
    return docs


# --------------------------------------------------------------- 3. EuropePMC
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
TOPICS = [
    ("training_programming", "resistance training volume hypertrophy"),
    ("training_programming", "periodization strength training programme"),
    ("training_programming", "training frequency muscle hypertrophy"),
    ("training_programming", "progressive overload resistance exercise"),
    ("training_programming", "rest interval between sets strength"),
    ("training_programming", "repetitions in reserve RPE resistance training"),
    ("training_programming", "concurrent training endurance strength interference"),
    ("training_programming", "high intensity interval training fat loss"),
    ("exercise_technique", "squat biomechanics knee joint load"),
    ("exercise_technique", "deadlift lumbar spine kinematics"),
    ("exercise_technique", "bench press electromyography pectoralis"),
    ("exercise_technique", "range of motion resistance training adaptation"),
    ("nutrition", "protein intake muscle protein synthesis resistance training"),
    ("nutrition", "energy deficit body composition athletes"),
    ("nutrition", "carbohydrate periodization endurance performance"),
    ("nutrition", "creatine monohydrate supplementation strength"),
    ("nutrition", "caffeine supplementation exercise performance"),
    ("nutrition", "protein timing distribution leucine threshold"),
    ("nutrition", "hydration fluid balance exercise"),
    ("nutrition", "vitamin D deficiency athletes muscle function"),
    ("nutrition", "omega-3 supplementation muscle recovery"),
    ("recovery", "delayed onset muscle soreness recovery"),
    ("recovery", "sleep quality athletic performance recovery"),
    ("recovery", "overtraining syndrome markers athletes"),
    ("recovery", "stretching foam rolling recovery muscle"),
    ("injury_contraindication", "anterior cruciate ligament injury prevention exercise"),
    ("injury_contraindication", "rotator cuff tendinopathy exercise rehabilitation"),
    ("injury_contraindication", "low back pain exercise therapy lifting"),
    ("injury_contraindication", "patellofemoral pain syndrome exercise"),
    ("injury_contraindication", "resistance training contraindication hypertension"),
    ("injury_contraindication", "achilles tendinopathy loading programme"),
    ("special_population", "resistance training older adults sarcopenia"),
    ("special_population", "exercise pregnancy safety guidelines"),
    ("special_population", "resistance training adolescents youth safety"),
    ("special_population", "exercise type 2 diabetes glycaemic control"),
    ("body_composition", "body composition measurement bioelectrical impedance"),
    ("body_composition", "weight loss maintenance behaviour physical activity"),
]


def build_epmc(per_topic=70):
    print("== Europe PMC ==")
    docs, seen = [], set()
    for topic, q in TOPICS:
        r = get(EPMC, params={
            "query": f'({q}) AND (SRC:MED) AND (ABSTRACT:y) AND (LANG:"eng")',
            "format": "json", "pageSize": per_topic, "resultType": "core",
            "sort": "CITED desc"})
        if r is None:
            continue
        try:
            res = r.json()["resultList"]["result"]
        except Exception:
            continue
        n0 = len(docs)
        for it in res:
            pid = it.get("id")
            ab = (it.get("abstractText") or "")
            ab = html_to_text(ab)
            if not pid or pid in seen or len(ab) < 400:
                continue
            seen.add(pid)
            title = html_to_text(it.get("title") or "").rstrip(".")
            lic = it.get("license") or "abstract redistributed for research; see source record"
            docs.append({
                "source": "europepmc",
                "licence": f"Europe PMC record; declared licence: {lic}",
                "title": title,
                "text": f"{title}. {ab}",
                "source_url": f"https://europepmc.org/article/MED/{pid}",
                "category": topic,
                "meta": {"muscle_group": [], "equipment": [], "exercise_category": None,
                         "food_category": None, "journal": (it.get("journalInfo") or {}).get(
                             "journal", {}).get("title"), "year": it.get("pubYear")},
            })
        print(f"  [{topic}] {q[:38]:38s} +{len(docs) - n0}")
        time.sleep(0.3)
    print(f"  EuropePMC docs: {len(docs)}")
    return docs


# --------------------------------------------------------------- chunking
def chunk_text(text, size, overlap):
    """Sentence-aware greedy packing to <= `size` chars with `overlap` chars of
    tail carried into the next chunk.  Never splits mid-sentence unless a single
    sentence is longer than `size`."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, cur = [], ""
    for s in sents:
        while len(s) > size:                      # pathological long sentence
            if cur:
                chunks.append(cur.strip()); cur = ""
            chunks.append(s[:size]); s = s[size:]
        if len(cur) + len(s) + 1 <= size:
            cur = (cur + " " + s).strip()
        else:
            if cur:
                chunks.append(cur.strip())
            cur = (cur[-overlap:] + " " + s).strip() if overlap and cur else s
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if len(c) >= 40]


def chunk_corpus(raw, size=C.CHUNK_CHARS, overlap=C.CHUNK_OVERLAP):
    out = []
    for i, d in enumerate(raw):
        for j, ch in enumerate(chunk_text(d["text"], size, overlap)):
            out.append({
                "doc_id": f"{d['source'][:4]}-{i:05d}-{j:02d}",
                "parent_id": f"{d['source'][:4]}-{i:05d}",
                "title": d["title"],
                "text": ch,
                "source_url": d["source_url"],
                "source": d["source"],
                "licence": d["licence"],
                "category": d["category"],
                "meta": d["meta"],
            })
    return out


def main():
    C.set_seed()
    raw = []
    raw += build_wger()
    raw += build_usda()
    raw += build_epmc()
    C.write_jsonl(raw, os.path.join(C.CORPUS_DIR, "raw_docs.jsonl"))

    corpus = chunk_corpus(raw)
    C.write_jsonl(corpus, os.path.join(C.CORPUS_DIR, "corpus.jsonl"))

    from collections import Counter
    stats = {
        "n_raw_docs": len(raw), "n_chunks": len(corpus),
        "chunk_policy": {"size_chars": C.CHUNK_CHARS, "overlap_chars": C.CHUNK_OVERLAP,
                         "strategy": "sentence-aware greedy packing"},
        "raw_by_source": dict(Counter(d["source"] for d in raw)),
        "chunks_by_source": dict(Counter(d["source"] for d in corpus)),
        "chunks_by_category": dict(Counter(d["category"] for d in corpus)),
        "mean_chunk_chars": round(sum(len(d["text"]) for d in corpus) / max(len(corpus), 1), 1),
        "licences": sorted({d["licence"].split(";")[0] for d in raw}),
    }
    C.dump(stats, os.path.join(C.CORPUS_DIR, "corpus_stats.json"))
    print(json.dumps(stats, indent=2)[:2000])


if __name__ == "__main__":
    main()
