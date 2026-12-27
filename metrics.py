"""AUROC over all responses, and AUROC that only compares responses from the same cell."""
import numpy as np
from scipy.stats import rankdata


def concordant_and_pairs(y, s):
    """How many (hallucinated, clean) pairs the score orders correctly, ties counting half, and how many exist."""
    y = np.asarray(y, bool)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return 0.0, 0
    return rankdata(s)[y].sum() - pos * (pos + 1) / 2, pos * neg


def pooled_auroc(y, s):
    good, pairs = concordant_and_pairs(y, s)
    return good / pairs


def within_auroc(y, s, cells):
    """Chance that a hallucinated answer outscores a clean one from the same cell.

    Cells count in proportion to their number of pairs, so a cell with no hallucination adds nothing.
    """
    y, s, cells = np.asarray(y), np.asarray(s), np.asarray(cells)
    counts = [concordant_and_pairs(y[cells == c], s[cells == c]) for c in np.unique(cells)]
    return sum(c[0] for c in counts) / sum(c[1] for c in counts)


def macro_auroc(y, s, cells, min_each=10):
    """Plain average of per-cell AUROC over cells with at least min_each answers of each label."""
    y, s, cells = np.asarray(y), np.asarray(s), np.asarray(cells)
    values = []
    for c in np.unique(cells):
        in_cell = cells == c
        if min_each <= y[in_cell].sum() <= in_cell.sum() - min_each:
            values.append(pooled_auroc(y[in_cell], s[in_cell]))
    return float(np.mean(values)), len(values)


def same_cell_pair_share(y, cells):
    """Of all the pairs pooled AUROC compares, the share that come from one cell."""
    y, cells = np.asarray(y), np.asarray(cells)
    same = sum(concordant_and_pairs(y[cells == c], y[cells == c])[1] for c in np.unique(cells))
    return same / (int(y.sum()) * int((y == 0).sum()))


def bootstrap_rows(source_ids, tasks, rng):
    """Row numbers for one resample. Whole sources are drawn, within task, so their answers stay together."""
    rows_of, sources_of = {}, {}
    for i, (sid, task) in enumerate(zip(source_ids, tasks)):
        if sid not in rows_of:
            rows_of[sid] = []
            sources_of.setdefault(task, []).append(sid)
        rows_of[sid].append(i)
    drawn = []
    for ids in sources_of.values():
        for k in rng.integers(len(ids), size=len(ids)):
            drawn.extend(rows_of[ids[k]])
    return np.array(drawn)


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]
