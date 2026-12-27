"""Download RAGTruth at a pinned commit and load it. Nothing from the dataset is stored in this repo."""
import hashlib
import json
import random
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
URL = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{COMMIT}/dataset/"
SHA256 = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}


def download():
    DATA.mkdir(exist_ok=True)
    for name, expected in SHA256.items():
        path = DATA / name
        if not path.exists():
            print("downloading", name, flush=True)
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(URL + name, part)
            part.replace(path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{path} has an unexpected checksum; delete it and run again")


def source_text(source):
    """The evidence as plain text: an article, a question with passages, or a business record."""
    info = source["source_info"]
    if source["task_type"] == "QA":
        return f"{info['question']}\n{info['passages']}"
    return info if isinstance(info, str) else json.dumps(info, ensure_ascii=False)


def load(split):
    """One dict per response. label is 1 if annotators marked at least one hallucinated span."""
    with open(DATA / "source_info.jsonl", encoding="utf-8") as f:
        sources = {s["source_id"]: s for s in map(json.loads, f)}
    rows = []
    with open(DATA / "response.jsonl", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["split"] != split:
                continue
            source = sources[r["source_id"]]
            rows.append({
                "id": r["id"],
                "source_id": r["source_id"],
                "task": source["task_type"],
                "generator": r["model"],
                "response": r["response"],
                "label": int(bool(r["labels"])),
                "source": source_text(source),
                "prompt": source["prompt"],
            })
    return rows


def swap_sources(rows):
    """Give every response the evidence of the next source in the same task.

    All responses to one source get the same wrong source, and no response keeps its own.
    """
    evidence = {r["source_id"]: (r["source"], r["prompt"]) for r in rows}
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], set()).add(r["source_id"])
    donor = {}
    for ids in by_task.values():
        ids = sorted(ids)
        donor.update(zip(ids, ids[1:] + ids[:1]))
    swapped = []
    for r in rows:
        source, prompt = evidence[donor[r["source_id"]]]
        swapped.append({**r, "source": source, "prompt": prompt, "donor_id": donor[r["source_id"]]})
    return swapped


def sample_sources(rows, per_task):
    """A fixed random sample of sources per task. A smaller sample is always part of a larger one."""
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], set()).add(r["source_id"])
    chosen = []
    for task in sorted(by_task):
        ids = sorted(by_task[task])
        random.Random(0).shuffle(ids)
        chosen.extend(ids[:per_task])
    return set(chosen)
