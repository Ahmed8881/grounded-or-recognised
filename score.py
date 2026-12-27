"""Give every test response a hallucination score (higher = more likely hallucinated) from each scorer.

    python score.py baselines | hhem | lettuce
"""
import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import data

RESULTS = Path(__file__).parent / "results"
THREADS = 5
# Sources per task for the two neural detectors, set from measured speed so that each
# detector takes roughly 90 minutes or less on a laptop CPU. The full test split has 150 per task.
TRUE_SOURCES, SWAPPED_SOURCES = 30, 20
HHEM = ("vectara/hallucination_evaluation_model", "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8")
FLAN = ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2")
LETTUCE = ("KRLabsOrg/lettucedect-base-modernbert-en-v1", "bbd77832f52f9bd87546a3924c032467921f5c34")
# Prompt copied from the HHEM model repository.
HHEM_PROMPT = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {}\n\nHypothesis: {}"


def lookup_table(train):
    """Training hallucination rate for each (task, generator). Reads neither the answer nor the source."""
    total, bad = Counter(), Counter()
    for r in train:
        total[r["task"], r["generator"]] += 1
        bad[r["task"], r["generator"]] += r["label"]
    return {cell: bad[cell] / n for cell, n in total.items()}


def content_words(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS]


def lcs_length(a, b):
    """Length of the longest common subsequence."""
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_risk(response, source):
    """Share of the answer's content words that are not matched, in order, in the source."""
    words = content_words(response)
    return 1 - lcs_length(words, content_words(source)) / len(words) if words else 0.0


def score_baselines():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from metrics import pooled_auroc

    train, test = data.load("train"), data.load("test")
    swapped = data.swap_sources(test)
    table = lookup_table(train)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    x_train = vectorizer.fit_transform(r["response"] for r in train)
    x_test = vectorizer.transform(r["response"] for r in test)
    y_train = [r["label"] for r in train]
    tfidf = LogisticRegression(max_iter=1000).fit(x_train, y_train).predict_proba(x_test)[:, 1]
    # Can the wording alone reveal the generator?
    who = LogisticRegression(max_iter=1000).fit(x_train, [r["generator"] for r in train])
    who_accuracy = who.score(x_test, [r["generator"] for r in test])

    # The direction of the length score is chosen on training data only.
    train_length = [len(r["response"].split()) for r in train]
    sign = 1 if pooled_auroc(y_train, train_length) >= 0.5 else -1

    out = []
    for r, s, t in zip(test, swapped, tfidf):
        out.append({
            "id": r["id"],
            "lookup": table[r["task"], r["generator"]],
            "length": sign * len(r["response"].split()),
            "tfidf": round(float(t), 6),
            "rouge": round(rouge_risk(r["response"], r["source"]), 6),
            "rouge_swapped": round(rouge_risk(r["response"], s["source"]), 6),
        })
    with open(RESULTS / "scores_baselines.jsonl", "w", newline="\n") as f:
        f.writelines(json.dumps(row) + "\n" for row in out)
    items = [{k: r[k] for k in ("id", "source_id", "task", "generator", "label")} for r in test]
    with open(RESULTS / "items.jsonl", "w", newline="\n") as f:
        f.writelines(json.dumps(row) + "\n" for row in items)
    info = {"train_responses": len(train), "test_responses": len(test), "length_sign": sign,
            "generator_guess_accuracy": who_accuracy}
    (RESULTS / "baseline_info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(info)


def load_hhem():
    """Load the published HHEM weights into the stock T5 class, so no code from the model repo is run."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer, T5ForTokenClassification

    tokenizer = AutoTokenizer.from_pretrained(FLAN[0], revision=FLAN[1])
    model = T5ForTokenClassification(AutoConfig.from_pretrained(FLAN[0], revision=FLAN[1]))
    weights = load_file(hf_hub_download(HHEM[0], "model.safetensors", revision=HHEM[1]))
    missing, unexpected = model.load_state_dict(
        {k.removeprefix("t5."): v for k, v in weights.items()}, strict=False)
    # The only acceptable gap is the second name of the shared embedding matrix.
    if unexpected or any("embed_tokens" not in name and "shared" not in name for name in missing):
        raise RuntimeError(f"HHEM weights do not fit: missing {missing}, unexpected {unexpected}")
    model.eval()

    def encode(row):
        return tokenizer(HHEM_PROMPT.format(row["source"], row["response"]), return_tensors="pt", verbose=False)

    def risk(inputs):
        return 1 - model(**inputs).logits[0, 0].softmax(-1)[1].item()

    # The model card publishes a consistency score of 0.0111 for this pair.
    example = {"source": "The capital of France is Berlin.", "response": "The capital of France is Paris."}
    if abs(1 - risk(encode(example)) - 0.0111) > 0.001:
        raise RuntimeError("HHEM does not reproduce its published example score")
    return encode, risk


def load_lettuce():
    """LettuceDetect labels each answer token; the answer's score is its most suspicious token."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LETTUCE[0], revision=LETTUCE[1])
    model = AutoModelForTokenClassification.from_pretrained(LETTUCE[0], revision=LETTUCE[1]).eval()

    def encode(row):
        return tokenizer(row["prompt"], row["response"], return_tensors="pt", truncation="only_first", max_length=4096)

    def risk(inputs):
        probabilities = model(**inputs).logits[0].softmax(-1)[:, 1]
        answer = [i for i, part in enumerate(inputs.sequence_ids(0)) if part == 1]
        return probabilities[answer].max().item()
    return encode, risk


def score_model(name):
    """Score one answer at a time and append to a file, so an interrupted run carries on where it stopped."""
    import torch
    torch.set_num_threads(THREADS)

    test = data.load("test")
    true_ids, swapped_ids = data.sample_sources(test, TRUE_SOURCES), data.sample_sources(test, SWAPPED_SOURCES)
    jobs = [(name, r) for r in test if r["source_id"] in true_ids]
    jobs += [(f"{name}_swapped", r) for r in data.swap_sources(test) if r["source_id"] in swapped_ids]
    path = RESULTS / f"scores_{name}.jsonl"
    done = set()
    if path.exists():
        done = {(d["scorer"], d["id"]) for d in map(json.loads, open(path))}
    jobs = [j for j in jobs if (j[0], j[1]["id"]) not in done]
    if not jobs:
        return
    encode, risk = {"hhem": load_hhem, "lettuce": load_lettuce}[name]()
    start = time.time()
    with torch.inference_mode(), open(path, "a", newline="\n") as f:
        for n, (scorer, row) in enumerate(jobs, 1):
            inputs = encode(row)
            t = time.time()
            value = risk(inputs)
            f.write(json.dumps({"scorer": scorer, "id": row["id"], "score": round(value, 6),
                                "tokens": inputs["input_ids"].shape[1], "seconds": round(time.time() - t, 3)}) + "\n")
            if n % 50 == 0 or n == len(jobs):
                f.flush()
                print(f"{name} {n}/{len(jobs)} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scorer", choices=["baselines", "hhem", "lettuce"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    data.download()
    if args.scorer == "baselines":
        score_baselines()
    else:
        score_model(args.scorer)
