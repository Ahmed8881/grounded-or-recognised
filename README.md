# Grounded or recognised? What a hallucination detection score on RAGTruth measures

A hallucination detector reads a source and an answer, and says how likely it is that the answer contains something the source does not support. RAGTruth (Niu et al., 2024) is a common test set: answers from six language models on three tasks, labelled by people. Some models and tasks have far more hallucinations than others. **So how much of a detector's score can be had by knowing only which model and task produced the answer, without checking the source?**

## Answer

Most of the usual score can. A lookup table that knows only the task and the model that wrote the answer, and reads neither the answer nor the source, scores as high as one of the two neural detectors tested (HHEM) and 0.045 below the other (LettuceDetect).

The usual score is *pooled AUROC*: the chance that a hallucinated answer gets a higher risk than a clean one, over all answers. 0.5 is guessing and 1.0 is perfect. *Within-cell AUROC* asks the same, but only compares answers from the same model on the same task (a "cell").

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC |
|---|---|---|---|
| Lookup table (task and generator) | no | 0.853 [0.830, 0.875] | 0.500 (by design) |
| Answer length | no | 0.678 [0.640, 0.714] | 0.580 [0.527, 0.633] |
| TF-IDF on the answer | no | 0.822 [0.795, 0.846] | 0.619 [0.570, 0.665] |
| ROUGE-L | yes | 0.800 [0.772, 0.830] | 0.640 [0.592, 0.691] |
| HHEM-2.1-open | yes | 0.848 [0.824, 0.871] | 0.712 [0.667, 0.755] |
| LettuceDetect-base | yes | 0.898 [0.874, 0.920] | 0.827 [0.782, 0.866] |

This is a **sample**: 1,080 answers to 180 of the 450 test sources, 373 of them hallucinated, because the two neural detectors are slow without a GPU. Brackets are 95% intervals from resampling whole sources. I first ran 90 sources and then added 90 more; [results/table.md](results/table.md) shows both halves. On the first half alone, LettuceDetect was not clearly better than the lookup table (+0.033 [-0.009, 0.072]).

![Pooled and within-cell AUROC for six scorers. The lookup table falls from 0.85 to 0.50, LettuceDetect from 0.90 to 0.83.](results/pooled_vs_within.png)

- **Pooled, only LettuceDetect clearly beats the lookup table**, by +0.045 [0.015, 0.074]. HHEM differs from it by -0.005 [-0.036, 0.023], and ROUGE-L is below it.
- **That lead depends on how LettuceDetect is scored.** I use the highest token score. If tokens below 0.5 count as 0, as when a detector only reports the spans it flags, it gets 0.851 pooled, level with the table: -0.002 [-0.034, 0.028].
- **Within cells, both neural detectors clearly beat a word-count model that never sees the source.** Over TF-IDF, LettuceDetect gains +0.208 [0.155, 0.265] and HHEM +0.094 [0.037, 0.150]. ROUGE-L does not clearly beat it: +0.021 [-0.036, 0.083].
- **The order of the three real detectors does not change.** LettuceDetect, HHEM, ROUGE-L is the order in both views. Of the 15 pairs of scorers, 5 swap places [3, 6], and every swap involves the lookup table or TF-IDF.
- **Why it happens:** only 3.2% of the pairs that pooled AUROC compares come from the same cell. The rest compare different models or tasks.

The four cheap scorers also ran on the full test split (2,700 answers, 450 sources) with the same pattern: the lookup table gets 0.850 [0.835, 0.864] pooled, TF-IDF 0.814 falls to 0.615, and ROUGE-L 0.793 falls to 0.629. See [results/table.md](results/table.md).

**The detectors do use the source.** I gave 360 answers (60 sources) the source of a different item in the same task. The risk went up for 98% of answers with ROUGE-L, 99% with HHEM and 94% with LettuceDetect, and pooled AUROC fell from 0.84-0.89 to 0.29-0.33. It falls below 0.5 because the ranking of the tasks changes: with a wrong source, all three give summaries the highest average risk, while the descriptions of businesses have the most real hallucinations. So a high pooled score does not mean a detector ignores the source. It means the score cannot tell you how well the detector checks it.

## Run it

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux and macOS: .venv/bin/python
.venv/Scripts/python run.py
.venv/Scripts/python -m pytest -q
```

`run.py` downloads RAGTruth (37 MB, pinned commit, checksum checked) and rebuilds the tables and figure in `results/`. With the saved detector scores it took about 6 minutes. `run.py --fresh` also scores the detectors again and downloads their weights (about 1 GB). Detector scoring took 78 minutes for HHEM and 66 for LettuceDetect, on 4 or 5 threads of a 12-thread Windows laptop that was also doing other work. An interrupted run carries on where it stopped. Python 3.12 on Windows is the only setup tested.

## How it works

- `data.py` loads the data, swaps sources and draws the sample (60 sources per task, all six answers to each; 20 per task for the swap test).
- `score.py` gives each answer a risk. The lookup table is the hallucination rate of each task and generator in the training split. TF-IDF is a logistic regression on the words of the answer, also fitted on the training split. ROUGE-L is the share of the answer's content words not matched, in order, in the source. LettuceDetect marks single tokens, and I take the highest one.
- `metrics.py` has the two AUROCs and the bootstrap. In within-cell AUROC a cell counts by its number of hallucinated-clean pairs, so cells with almost no hallucinations add almost nothing.
- `analyze.py` writes the tables and the figure from the raw scores in `results/scores_*.jsonl`.

Model revisions are pinned in `score.py`. `trust_remote_code` is **not** used: HHEM's published weights are loaded into the standard T5 class, and the script stops unless it reproduces the first example score on the model card (0.0111). HHEM reads the whole source here, up to 2,723 tokens.

## What this does not show

- It does not show that the detectors recognise the generator. They get credit for differences between cells, whatever the reason. Some of that credit is fair: a good detector should give higher risk to a model that hallucinates more.
- Within-cell AUROC is not the one right number. If you must rank a mixed queue of answers, pooled is the relevant one. The lookup table should then be reported next to it.
- The neural detectors were not run on the other 270 test sources. The second half of the sample was added after looking at the first, so the combined intervals are a little less strict than they look.
- TF-IDF and the lookup table learn from RAGTruth's training split. So did LettuceDetect, and HHEM according to Tamber et al. (2025). ROUGE-L did not. Other detectors and other data may behave differently.
- The labels are the original ones. Yu et al. (2026) re-annotated the data and report 1.68 times as many hallucination cases.
- One dataset, with models from 2023.

## Related work

The base-rate problem is already known, and this project builds on that:

- Dubanowska et al. (2025), [Representation-based Broad Hallucination Detectors Fail to Generalize Out of Distribution](https://arxiv.org/abs/2509.19372). The closest work. On RAGTruth answers from Llama-2-7B, a rule that only looks at the task (AUROC 0.71) comes close to detectors built on model internals (0.70 to 0.75). They advise reporting per task.
- Rathmayr, Kovács, Recski (2026), [Grounding Probes](https://arxiv.org/abs/2610.04642). Says that pooling generators adds base-rate separation, and reports LettuceDetect-large at 0.864 pooled and 0.826 averaged over generators. It also gives answer length alone 0.664, the same as here on the full test split, and LettuceDetect-base 0.840, against 0.898 here. My guess is that they scored flagged spans only, which gives 0.851 on my sample, but I have not confirmed that.
- Hussain, Kantarcioglu (2026), [PARALLAX](https://arxiv.org/abs/2605.17028). Finds artifacts in how several hallucination benchmarks are built.
- Liu et al. (2026), [RAGScope](https://arxiv.org/abs/2609.39075). Reports 0.792 pooled AUROC for ROUGE-L, and 0.655 for HHEM cut to 512 tokens.
- [hallucination-detection-rag](https://github.com/Tharun2908/hallucination-detection-rag), a code repository. Reports that adding task and generator to a detector raises its AUROC on RAGTruth from 0.847 to 0.871.
- Niu et al. (2024), [RAGTruth](https://arxiv.org/abs/2401.00396) (data, MIT licence). Tamber et al. (2025), [Benchmarking LLM Faithfulness in RAG with Evolving Leaderboards](https://arxiv.org/abs/2505.04847) (HHEM). Kovács, Recski (2025), [LettuceDetect](https://arxiv.org/abs/2502.17125). Yu et al. (2026), [Retromorphic Testing with Hierarchical Verification](https://arxiv.org/abs/2603.27752) (re-annotation).

What this adds is the generator in the lookup table, a model that reads only the answer, and off-the-shelf detectors compared inside each task and generator. A few web searches (source-blind, answer-only and generator baselines on RAGTruth) did not turn up the same comparison. That is not a full literature review.

## Next question

Does the same gap appear on data with newer generators, where hallucination rates may differ less from one model to the next?
