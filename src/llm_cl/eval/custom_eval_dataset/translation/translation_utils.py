from functools import lru_cache

from datasets import Dataset, DatasetDict, load_dataset as hf_load_dataset
from sacrebleu.metrics import BLEU, CHRF


LANGUAGES = {"zh": "Chinese", "fr": "French"}
CONFIGS = {
    "ntrex": {
        "repo": "davidstap/NTREX",
        "split": "test",
        "en": "eng_Latn",
        "zh": "zho_Hans",
        "fr": "fra_Latn",
    },
    "flores": {
        "repo": "openlanguagedata/flores_plus",
        "split": "devtest",
        "en": "eng_Latn",
        "zh": "cmn_Hans",
        "fr": "fra_Latn",
    },
}

TRAIN_PROMPT = (
    "Translate the following text from {source_language} to {target_language}:\n"
    "Return only the translation, without explanations.\n\n"
    "Text:\n{source_text}\n\n"
    "Translation:\n"
)


@lru_cache(maxsize=6)
def _load(repo, config, split, revision):
    return hf_load_dataset(repo, config, split=split, revision=revision)


def load_dataset(benchmark, target_code, revision="main", **kwargs):
    config = CONFIGS[benchmark]
    target_language = LANGUAGES[target_code]
    source = _load(config["repo"], config["en"], config["split"], revision)
    target = _load(config["repo"], config[target_code], config["split"], revision)

    if benchmark == "ntrex":
        if len(source) != len(target):
            raise ValueError(f"NTREX en-{target_code}: different lengths")
        pairs = (
            (str(i), src["text"], tgt["text"])
            for i, (src, tgt) in enumerate(zip(source, target))
        )
    else:
        target_by_id = {row["id"]: row["text"] for row in target}
        source_ids = {row["id"] for row in source}
        if (
            len(target_by_id) != len(target)
            or len(source_ids) != len(source)
            or source_ids != set(target_by_id)
        ):
            raise ValueError(f"FLORES+ en-{target_code}: duplicate/mismatched IDs")
        pairs = (
            (str(row["id"]), row["text"], target_by_id[row["id"]])
            for row in source
        )

    rows = []
    for sample_id, source_text, target_text in pairs:
        if (
            not isinstance(source_text, str)
            or not isinstance(target_text, str)
            or not source_text.strip()
            or not target_text.strip()
        ):
            raise ValueError(f"Empty/non-text reference: {benchmark}/{sample_id}")
        rows.append({
            "id": f"{benchmark}|en-{target_code}|{sample_id}",
            "source_text": source_text,
            "target_text": target_text,
            "source_language": "English",
            "target_language": target_language,
            "target_code": target_code,
            "benchmark": benchmark,
        })
    if not rows:
        raise ValueError(f"Empty dataset: {benchmark}/en-{target_code}")
    return DatasetDict({"test": Dataset.from_list(rows)})


def doc_to_text(doc):
    return TRAIN_PROMPT.format(**doc)


def doc_to_target(doc):
    return doc["target_text"]


def process_results(doc, results):
    if len(results) != 1 or not isinstance(results[0], str):
        raise ValueError("Expected exactly one generated string")
    item = (
        doc["target_text"].strip(), 
        results[0].strip(), 
        doc["target_code"]
    )
    return {"bleu": item}


def _unpack(items):
    items = list(items)
    if not items:
        raise ValueError("No results to aggregate")
    references, predictions, languages = zip(*items)
    if len(set(languages)) != 1:
        raise ValueError("Compute corpus scores separately for each target language")
    return list(predictions), [list(references)], languages[0]


def corpus_bleu(items):
    predictions, references, target_code = _unpack(items)
    metric = BLEU(tokenize="zh" if target_code == "zh" else "13a")
    return metric.corpus_score(predictions, references).score


def corpus_chrf(items):
    predictions, references, _ = _unpack(items)
    metric = CHRF(char_order=6, word_order=0, beta=2, whitespace=False)
    return metric.corpus_score(predictions, references).score


def check():
    """Download/load each task and verify reference-as-prediction scores."""
    for benchmark in CONFIGS:
        for target_code in LANGUAGES:
            ds = load_dataset(benchmark, target_code)["test"]
            items = [
                process_results(doc, [doc_to_target(doc)])["bleu"]
                for doc in ds
            ]
            bleu, chrf = corpus_bleu(items), corpus_chrf(items)
            assert abs(bleu - 100) < 1e-6, bleu
            assert abs(chrf - 100) < 1e-6, chrf
            assert doc_to_text(ds[0]).endswith("Translation:\n")
            print(f"{benchmark} en-{target_code}: {len(ds):,}; BLEU={bleu:.2f}, chrF={chrf:.2f}")
    print("Loader/prompt/scoring checks passed; no model or GPU was used.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    check()
