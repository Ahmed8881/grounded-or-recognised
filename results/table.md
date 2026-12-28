**All six scorers, on a sample** (540 answers to 90 sources, 186 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.867 [0.839, 0.894] | 0.500 [0.500, 0.500] | 0.367 [0.339, 0.394] |
| Answer length | no | 0.704 [0.657, 0.750] | 0.587 [0.519, 0.654] | 0.117 [0.058, 0.176] |
| TF-IDF on the answer | no | 0.858 [0.830, 0.887] | 0.652 [0.588, 0.715] | 0.206 [0.152, 0.265] |
| ROUGE-L | yes | 0.825 [0.784, 0.863] | 0.666 [0.610, 0.727] | 0.159 [0.113, 0.206] |
| HHEM-2.1-open | yes | 0.859 [0.825, 0.890] | 0.716 [0.641, 0.783] | 0.143 [0.094, 0.197] |
| LettuceDetect-base | yes | 0.900 [0.863, 0.929] | 0.818 [0.753, 0.877] | 0.081 [0.039, 0.130] |

**Cheap scorers, on the full test split** (2700 answers to 450 sources, 943 hallucinated)

| Scorer | Reads the source | Pooled AUROC | Within-cell AUROC | Difference |
|---|---|---|---|---|
| Lookup table (task and generator) | no | 0.850 [0.835, 0.864] | 0.500 [0.500, 0.500] | 0.350 [0.335, 0.364] |
| Answer length | no | 0.664 [0.643, 0.687] | 0.582 [0.551, 0.614] | 0.082 [0.057, 0.107] |
| TF-IDF on the answer | no | 0.814 [0.799, 0.830] | 0.615 [0.586, 0.644] | 0.199 [0.176, 0.223] |
| ROUGE-L | yes | 0.793 [0.775, 0.811] | 0.629 [0.598, 0.658] | 0.164 [0.141, 0.187] |

**Right source against wrong source** (360 answers to 60 sources, 122 hallucinated)

| Scorer | Pooled, right | Pooled, wrong | Within, right | Within, wrong |
|---|---|---|---|---|
| ROUGE-L | 0.839 [0.794, 0.879] | 0.334 [0.278, 0.394] | 0.700 [0.614, 0.776] | 0.519 [0.430, 0.611] |
| HHEM-2.1-open | 0.853 [0.812, 0.893] | 0.322 [0.271, 0.372] | 0.712 [0.616, 0.804] | 0.599 [0.518, 0.676] |
| LettuceDetect-base | 0.887 [0.839, 0.932] | 0.288 [0.242, 0.334] | 0.804 [0.714, 0.886] | 0.536 [0.453, 0.619] |
