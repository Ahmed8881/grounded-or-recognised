**All six scorers, on a sample** (1080 answers to 180 sources, 373 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.853 [0.830, 0.875] | 0.500 [0.500, 0.500] | 0.353 [0.330, 0.375] |
| Answer length | no | 0.678 [0.640, 0.714] | 0.580 [0.527, 0.633] | 0.098 [0.054, 0.144] |
| TF-IDF on the answer | no | 0.822 [0.795, 0.846] | 0.619 [0.570, 0.665] | 0.203 [0.165, 0.243] |
| ROUGE-L | yes | 0.800 [0.772, 0.830] | 0.640 [0.592, 0.691] | 0.160 [0.121, 0.197] |
| HHEM-2.1-open | yes | 0.848 [0.824, 0.871] | 0.712 [0.667, 0.755] | 0.136 [0.104, 0.168] |
| LettuceDetect-base | yes | 0.898 [0.874, 0.920] | 0.827 [0.782, 0.866] | 0.071 [0.045, 0.101] |

**Cheap scorers, on the full test split** (2700 answers to 450 sources, 943 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.850 [0.835, 0.864] | 0.500 [0.500, 0.500] | 0.350 [0.335, 0.364] |
| Answer length | no | 0.664 [0.643, 0.687] | 0.582 [0.551, 0.614] | 0.082 [0.057, 0.107] |
| TF-IDF on the answer | no | 0.814 [0.799, 0.830] | 0.615 [0.586, 0.644] | 0.199 [0.176, 0.223] |
| ROUGE-L | yes | 0.793 [0.775, 0.811] | 0.629 [0.598, 0.658] | 0.164 [0.141, 0.187] |

**First 30 sources per task** (540 answers to 90 sources, 186 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.867 [0.839, 0.894] | 0.500 [0.500, 0.500] | 0.367 [0.339, 0.394] |
| Answer length | no | 0.704 [0.657, 0.750] | 0.587 [0.519, 0.654] | 0.117 [0.058, 0.176] |
| TF-IDF on the answer | no | 0.858 [0.830, 0.887] | 0.652 [0.588, 0.715] | 0.206 [0.152, 0.265] |
| ROUGE-L | yes | 0.825 [0.784, 0.863] | 0.666 [0.610, 0.727] | 0.159 [0.113, 0.206] |
| HHEM-2.1-open | yes | 0.859 [0.825, 0.890] | 0.716 [0.641, 0.783] | 0.143 [0.094, 0.197] |
| LettuceDetect-base | yes | 0.900 [0.863, 0.929] | 0.818 [0.753, 0.877] | 0.081 [0.039, 0.130] |

**The 30 added later** (540 answers to 90 sources, 187 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.840 [0.805, 0.875] | 0.500 [0.500, 0.500] | 0.340 [0.305, 0.375] |
| Answer length | no | 0.652 [0.596, 0.708] | 0.579 [0.491, 0.658] | 0.074 [0.007, 0.147] |
| TF-IDF on the answer | no | 0.782 [0.741, 0.821] | 0.592 [0.522, 0.664] | 0.190 [0.135, 0.249] |
| ROUGE-L | yes | 0.776 [0.728, 0.821] | 0.619 [0.535, 0.697] | 0.157 [0.096, 0.224] |
| HHEM-2.1-open | yes | 0.839 [0.802, 0.874] | 0.726 [0.661, 0.788] | 0.112 [0.066, 0.164] |
| LettuceDetect-base | yes | 0.896 [0.863, 0.926] | 0.843 [0.787, 0.891] | 0.054 [0.017, 0.094] |

**LettuceDetect with token scores below 0.5 set to 0** (1080 answers to 180 sources, 373 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.853 [0.830, 0.875] | 0.500 [0.500, 0.500] | 0.353 [0.330, 0.375] |
| TF-IDF on the answer | no | 0.822 [0.795, 0.846] | 0.619 [0.570, 0.665] | 0.203 [0.165, 0.243] |
| LettuceDetect-base, spans only | yes | 0.851 [0.824, 0.877] | 0.781 [0.741, 0.820] | 0.070 [0.046, 0.097] |

**Right source against wrong source** (360 answers to 60 sources, 122 hallucinated)

| Scorer | Pooled, right | Pooled, wrong | Within, right | Within, wrong |
|---|---|---|---|---|
| ROUGE-L | 0.839 [0.794, 0.879] | 0.334 [0.278, 0.394] | 0.700 [0.614, 0.776] | 0.519 [0.430, 0.611] |
| HHEM-2.1-open | 0.853 [0.812, 0.893] | 0.322 [0.271, 0.372] | 0.712 [0.616, 0.804] | 0.599 [0.518, 0.676] |
| LettuceDetect-base | 0.887 [0.839, 0.932] | 0.288 [0.242, 0.334] | 0.804 [0.714, 0.886] | 0.536 [0.453, 0.619] |
