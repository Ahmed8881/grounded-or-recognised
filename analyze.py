"""Turn the saved scores into the tables and the figure. Needs only the files in results/."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from data import sample_sources
from metrics import bootstrap_rows, interval, macro_auroc, pooled_auroc, same_cell_pair_share, within_auroc

RESULTS = Path(__file__).parent / "results"
RESAMPLES = 2000
NAMES = {
    "lookup": "Lookup table (task and generator)",
    "length": "Answer length",
    "tfidf": "TF-IDF on the answer",
    "rouge": "ROUGE-L",
    "hhem": "HHEM-2.1-open",
    "lettuce": "LettuceDetect-base",
    "lettuce_spans": "LettuceDetect-base, spans only",
}
BLIND = ("lookup", "length", "tfidf")
READERS = ("rouge", "hhem", "lettuce")


def read_lines(name):
    with open(RESULTS / name) as f:
        return [json.loads(line) for line in f]


def load_scores():
    """Items joined with every score they have. The neural scorers cover a sample of the items."""
    items = {r["id"]: r for r in read_lines("items.jsonl")}
    for r in read_lines("scores_baselines.jsonl"):
        items[r["id"]].update(r)
    for name in ("hhem", "lettuce"):
        for r in read_lines(f"scores_{name}.jsonl"):
            items[r["id"]][r["scorer"]] = r["score"]
    return list(items.values())


def order_changes(pooled, within):
    """How many pairs of scorers swap places between the two views."""
    return int(sum((pooled[a] - pooled[b]) * (within[a] - within[b]) < 0 for a, b in combinations(pooled, 2)))


def audit(rows, scorers):
    """Both AUROCs for each scorer, with intervals from resampling whole sources."""
    y = np.array([r["label"] for r in rows])
    # Numbers instead of names, because the bootstrap compares them many times.
    cells = np.unique([f"{r['task']}|{r['generator']}" for r in rows], return_inverse=True)[1]
    scores = {k: np.array([r[k] for r in rows], float) for k in scorers}

    def both(i):
        return ({k: pooled_auroc(y[i], s[i]) for k, s in scores.items()},
                {k: within_auroc(y[i], s[i], cells[i]) for k, s in scores.items()})

    rng = np.random.default_rng(0)
    sources, tasks = [r["source_id"] for r in rows], [r["task"] for r in rows]
    draws = [both(bootstrap_rows(sources, tasks, rng)) for _ in range(RESAMPLES)]
    pooled, within = both(np.arange(len(rows)))

    out = {}
    for k in scorers:
        cell_average = np.array([scores[k][cells == c].mean() for c in cells])
        out[k] = {
            "pooled": pooled[k], "pooled_ci": interval([p[k] for p, _ in draws]),
            "within": within[k], "within_ci": interval([w[k] for _, w in draws]),
            "drop": pooled[k] - within[k], "drop_ci": interval([p[k] - w[k] for p, w in draws]),
            "pooled_from_cell_averages": pooled_auroc(y, cell_average),
        }
        if "lookup" in scorers:
            out[k]["pooled_minus_lookup"] = pooled[k] - pooled["lookup"]
            out[k]["pooled_minus_lookup_ci"] = interval([p[k] - p["lookup"] for p, _ in draws])
        if "tfidf" in scorers:
            out[k]["within_minus_tfidf"] = within[k] - within["tfidf"]
            out[k]["within_minus_tfidf_ci"] = interval([w[k] - w["tfidf"] for _, w in draws])
        if f"{k}_swapped" in scorers:
            out[k]["riskier_when_swapped"] = float(np.mean(scores[f"{k}_swapped"] > scores[k]))
            out[k]["mean_risk_by_task_right_wrong"] = {
                t: [float(scores[x][np.array(tasks) == t].mean()) for x in (k, f"{k}_swapped")] for t in sorted(set(tasks))}
            for view, now, resampled in (("pooled", pooled, 0), ("within", within, 1)):
                out[k][f"{view}_loss_when_swapped"] = now[k] - now[f"{k}_swapped"]
                out[k][f"{view}_loss_when_swapped_ci"] = interval(
                    [d[resampled][k] - d[resampled][f"{k}_swapped"] for d in draws])
    return {
        "responses": len(rows), "sources": len(set(sources)), "hallucinated": int(y.sum()),
        "same_cell_pair_share": same_cell_pair_share(y, cells),
        "order_changes": order_changes(pooled, within),
        "order_changes_ci": interval([order_changes(p, w) for p, w in draws]),
        "scorer_pairs": len(scorers) * (len(scorers) - 1) // 2,
        "scorers": out,
    }


def with_ci(entry, key):
    low, high = entry[f"{key}_ci"]
    return f"{entry[key]:.3f} [{low:.3f}, {high:.3f}]"


def markdown(result):
    def size(part):
        return f"{part['responses']} answers to {part['sources']} sources, {part['hallucinated']} hallucinated"

    def main_table(part):
        lines = ["| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |", "|---|---|---|---|---|"]
        for k, e in part["scorers"].items():
            lines.append(f"| {NAMES[k]} | {'no' if k in BLIND else 'yes'} | {with_ci(e, 'pooled')} | "
                         f"{with_ci(e, 'within')} | {with_ci(e, 'drop')} |")
        return lines

    sample, full, swap = result["sample"], result["full"], result["swap"]
    first, second, spans = result["first_half"], result["second_half"], result["lettuce_spans"]
    lines = [f"**All six scorers, on a sample** ({size(sample)})", "", *main_table(sample), "",
             f"**Cheap scorers, on the full test split** ({size(full)})", "", *main_table(full), "",
             f"**First 30 sources per task** ({size(first)})", "", *main_table(first), "",
             f"**The 30 added later** ({size(second)})", "", *main_table(second), "",
             f"**LettuceDetect with token scores below 0.5 set to 0** ({size(spans)})", "", *main_table(spans), "",
             f"**Right source against wrong source** ({size(swap)})", "",
             "| Scorer | Pooled, right | Pooled, wrong | Within, right | Within, wrong |", "|---|---|---|---|---|"]
    for k in READERS:
        e, w = swap["scorers"][k], swap["scorers"][f"{k}_swapped"]
        lines.append(f"| {NAMES[k]} | {with_ci(e, 'pooled')} | {with_ci(w, 'pooled')} | "
                     f"{with_ci(e, 'within')} | {with_ci(w, 'within')} |")
    return "\n".join(lines) + "\n"


def draw(part):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#222222", "#666666"
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, (k, e) in enumerate(part["scorers"].items()):
        y = -i - (0.5 if k in READERS else 0)
        for view, dy, color, marker in (("pooled", 0.14, "#f47230", "o"), ("within", -0.14, "#257de0", "s")):
            label = {"pooled": "Pooled: any two answers", "within": "Within cell: same task, same generator"}[view]
            ax.plot(e[f"{view}_ci"], [y + dy] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(e[view], y + dy, marker, color=color, ms=8, mec="white", mew=1.2, label=label if i == 0 else None)
            ax.text(1.01, y + dy, f"{e[view]:.2f}", transform=ax.get_yaxis_transform(), va="center", color=ink, fontsize=9)
        ax.text(-0.02, y, NAMES[k], transform=ax.get_yaxis_transform(), ha="right", va="center", color=ink)
    for y, text in ((0.6, "Never sees the source"), (-2.9, "Reads the source")):
        ax.text(-0.02, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center", color=muted, fontsize=9, style="italic")
    ax.axvline(0.5, color=muted, lw=1, ls="--")
    ax.text(0.503, 0.6, "chance", color=muted, fontsize=9, va="center")
    ax.set(yticks=[], ylim=(-6, 0.9), xlabel="AUROC with 95% interval (sources resampled)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.3, 0.995), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.31, right=0.93, top=0.91, bottom=0.12)
    fig.savefig(RESULTS / "pooled_vs_within.png", dpi=170)


def main():
    rows = load_scores()
    sample = [r for r in rows if "hhem" in r and "lettuce" in r]
    swap = [r for r in rows if "hhem_swapped" in r and "lettuce_swapped" in r]
    # The same detector if it only reports tokens above its 0.5 threshold: no such token means risk 0.
    for r in sample:
        r["lettuce_spans"] = r["lettuce"] if r["lettuce"] >= 0.5 else 0.0
    first = sample_sources(rows, 30)
    result = {
        "sample": audit(sample, [*BLIND, *READERS]),
        # The first 30 sources per task were analysed before the other 30 were added.
        "first_half": audit([r for r in sample if r["source_id"] in first], [*BLIND, *READERS]),
        "second_half": audit([r for r in sample if r["source_id"] not in first], [*BLIND, *READERS]),
        "lettuce_spans": audit(sample, ["lookup", "tfidf", "lettuce_spans"]),
        "full": audit(rows, [*BLIND, "rouge"]),
        "swap": audit(swap, [x for k in READERS for x in (k, f"{k}_swapped")]),
    }
    y, cells = [r["label"] for r in rows], [f"{r['task']}|{r['generator']}" for r in rows]
    result["full_macro_auroc_cells_with_10_of_each"] = {
        k: macro_auroc(y, [r[k] for r in rows], cells) for k in (*BLIND, "rouge")}
    (RESULTS / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    (RESULTS / "table.md").write_text(markdown(result))
    draw(result["sample"])
    print(markdown(result))


if __name__ == "__main__":
    main()
