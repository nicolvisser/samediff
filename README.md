# `samediff`: same-different evaluation with DTW and edit distance

![DTW cost distribution by pair type (continuous DTW, CUDA, LibriSpeech dev-clean)](docs/distance-histogram.png)

This library evaluates how well speech features discriminate between words. The task is to predict whether two spoken-word tokens are the same word type.

Feature **shape** chooses the distance:

- Continuous `float32` arrays of shape `(T, D)` → duration-normalized **DTW** (cosine frame distance, `cost / (N + M)`), matching [kamperh/speech_dtw](https://github.com/kamperh/speech_dtw) and Carlin et al.
- Discrete integer arrays of shape `(T,)` → **normalized edit distance** (`edit / max(N, M)`), after collapsing consecutive repeated units.

`backend` chooses the device: `"cpu"` (Rust) or `"cuda"` (Triton).

The metrics follow Carlin et al., [Rapid Evaluation of Speech Representations for Spoken Term Discovery](https://www.isca-archive.org/interspeech_2011/carlin11_interspeech.pdf).

## Metrics

Every unordered pair of word tokens falls in one of four conditions:

|condition|meaning                           |paper|
|---------|----------------------------------|-----|
|SWSP     |same word, same speaker           |$C_1$|
|SWDP     |same word, different speakers     |$C_2$|
|DWSP     |different word, same speaker      |$C_3$|
|DWDP     |different word, different speakers|$C_4$|

If the `.item` file has no speaker IDs, pairs are labeled `SW` / `DW` instead; speaker-split recall is omitted.

A pair is declared "same word" when its distance is at or below a threshold $\tau$. With $N_k(\tau)$ the number of $C_k$ pairs at or below $\tau$, sweeping $\tau$ gives one precision curve and three recall curves:

$$
P_{SW}(\tau) = \frac{N_1 + N_2}{N_1 + N_2 + N_3 + N_4},
\quad
R_{SW}(\tau) = \frac{N_1 + N_2}{|C_1| + |C_2|},
\quad
R_{SWSP}(\tau) = \frac{N_1}{|C_1|},
\quad
R_{SWDP}(\tau) = \frac{N_2}{|C_2|}
$$

The reported metrics are:

- **AP**: average precision, the area under $P_{SW}$ vs $R_{SW}$ (computed with the standard step-wise estimator, `sklearn.metrics.average_precision_score`)
- **PRB SW / PRB SWSP / PRB SWDP**: the precision-recall breakeven, i.e. the value where $P_{SW}$ crosses each recall curve (linearly interpolated between thresholds)

There is a single precision curve computed over **all** pairs; the speaker conditions only change the recall denominator. Higher AP / PRB means better discrimination.

`run_tasks` scores **every** unordered token pair (no sampling). Pair count is $N(N-1)/2$. The shipped LibriSpeech `dev-clean` item file has ~7.6k tokens (~29M pairs); larger sets grow quadratically.

## Installation

Requirements:
- A linux machine.
- Python 3.12, 3.13 or 3.14.
- The Rust toolchain ([install Rust](https://rustup.rs/) if you don't have it — the installer is quick and lightweight).
- For the faster GPU computations, you might need to install a CUDA compatible version of PyTorch first.

**Add to your current project** (build from GitHub):

```sh
# uv
uv add git+https://github.com/nicolvisser/samediff.git

# pip
pip install git+https://github.com/nicolvisser/samediff.git
```

**Or clone for local development:**

```sh
git clone https://github.com/nicolvisser/samediff.git
cd samediff
uv sync          # or: pip install -e .
```

## Examples

End-to-end scripts can be found in the repo root (`example_*.py`). Edit paths in each file before running.

A typical discrete workflow on LibriSpeech dev-clean would follow:

```sh
python example_make_item.py
python example_extract_hubert_bshall_discrete.py
python example_eval_discrete_cpu.py   # or example_eval_discrete_cuda.py
```

## Data preparation

### 1. The `.item` file

You should have a `.item` file containing the word boundaries.

    #file onset offset #word speaker
    84-121123-0001 1.55 2.07 staircase 84
    84-121123-0001 2.86 3.46 extraordinary 84
    84-121123-0002 4.62 5.3 bloodshot 84
    ...

This `.item` file is a space-separated file with the following columns:

|column |type   |description                  |
|-------|-------|-----------------------------|
|#file  |`str`  |filename without extension   |
|onset  |`float`|start time of word in seconds|
|offset |`float`|end time of word in seconds  |
|#word  |`str`  |the word label               |
|speaker|optional|an ID unique to each speaker; omit to skip speaker-split metrics|

If you already have a directory with the alignments as `.TextGrid` files, then you can use the `make_samediff_item_file` function. By default no speaker column is written. Pass `speaker_fn` to derive a speaker ID from each TextGrid path:

```py
from samediff import make_samediff_item_file

make_samediff_item_file(
    textgrid_dir="path/to/TextGrid/directory/",
    item_file_path="desired/path/to/samediff.item",
    tier_name="words",
    min_chars=5,
    min_dur=0.5,
    speaker_fn=lambda path: path.parent.name,  # adjust to your needs or omit to leave speaker unassigned
)
```

For LibriSpeech specifically, see `example_make_item.py` in the repo root.

`min_chars`, `min_dur`, and `min_count` default to the values from the [same-different paper](https://www.isca-archive.org/interspeech_2011/carlin11_interspeech.pdf).

You can find `.item` files for LibriSpeech in the `data/` directory.

### 2. The features directory

Each utterance is one file. Kind is inferred from the array:

- **Continuous:** 2-D `float32` arrays of shape `(T, D)`, e.g. `(154, 768)`. Each word is sliced from that array for DTW. Optional `normalize=True` z-scores each utterance per dimension.
- **Discrete:** 1-D integer of shape `(T,)`, e.g. `[6, 6, 4, 4, 1, 1, 7, 7]`. The word slice is collapsed to unique consecutive units (`[6, 4, 1, 7]`) before edit distance. Unit IDs must be non-negative integers that fit in 32 bits. Pass `deduplicate=False` to keep repeats.

Word slices use frame indices `floor(onset * frequency) : ceil(offset * frequency)` on the full utterance array. `frequency` must match the frame rate (50 Hz for HuBERT). Ideally files are `.npy` with the same stems as in the `.item` file. For other formats, see [Non-standard features](#non-standard-features) below.

## Usage

The evaluation is three steps: setup, run, evaluate.

```py
from samediff import setup_tasks, run_tasks, evaluate_results

tasks = setup_tasks(
    item_file_path="path/to/item/file.item",
    features_dir="path/to/features/directory/",
    frequency=50,
)

results = run_tasks(tasks)
evaluated_results = evaluate_results(results)

print(f"AP: {evaluated_results.average_precision}")
print(f"PRB SWDP: {evaluated_results.prb_swdp}")
evaluated_results.save_json("results.json")
```

### `setup_tasks`

Load the item file and slice per-token feature arrays.

- `item_file_path` — path to the space-separated `.item` file.
- `features_dir` — directory containing per-utterance feature files (searched recursively by extension).
- `frequency` — frame rate used to convert onset/offset seconds to indices (default `50`).
- `extension` — file extension to match under `features_dir` (default `".npy"`).
- `features_maker` — callable that loads a feature file given its path (default `numpy.load`).
- `normalize` — z-score continuous utterances per dimension before slicing; no effect on discrete features (default `False`).
- `deduplicate` — collapse consecutive repeated units on discrete token slices after slicing (default `True`).

Returns `Tasks` ready for `run_tasks`.

### `run_tasks`

Compute distances for all unordered token pairs.

- `tasks` — word tokens and per-token feature arrays from `setup_tasks`.
- `batch_size` — maximum pairs per chunk (default `16_384`). On CPU, each chunk has this many pairs. On CUDA, each GPU step uses `min(batch_size, max_safe_batch())`, where `max_safe_batch()` is chosen from free VRAM and the token shape.
- `metric` — DTW frame distance for continuous features: `"cosine"`, `"euclidean"`, or `"euclidean_squared"` (default `"cosine"`). Ignored for discrete features.
- `dur_normalize` — for continuous features, divide DTW cost by (N + M) (default `True`). Ignored for discrete features, which are always normalized by max(N, M).
- `backend` — `"cpu"` uses the Rust implementation (default); `"cuda"` uses PyTorch and Triton on a GPU.

Returns `Results` with one row per pair, labeled by condition and distance.

### `evaluate_results`

Compute the same-different metrics defined by Carlin et al. (2011). See [Metrics](#metrics).

- `results` — pair distances and conditions from `run_tasks`.

Returns threshold curves and scalar summary metrics (`average_precision`, `prb_sw`, `prb_swsp`, `prb_swdp`).

### GPU backend (optional)

The default backend is **CPU** (Rust). For a large speedup on big pair sets, pass `backend="cuda"` to `run_tasks` (requires a CUDA-enabled PyTorch install and an NVIDIA GPU):

```py
results = run_tasks(tasks, backend="cuda")
```

CUDA scores pairs on the GPU and can be much faster than CPU on large evaluations. **All token features are loaded onto the GPU once** before pair scoring. If that token bank does not fit in VRAM (large `N`, long `T`, or high `D`), use a bigger GPU, evaluate fewer tokens, or fall back to `backend="cpu"`.

CPU distances use float64 (Rust). CUDA uses float32 DP. Costs typically agree to about 1e-4 to 1e-5 relative on speech-length slices. Use one backend consistently when reporting.

GPU memory has two parts:

1. **Token bank.** All token features packed on the GPU once (`N` tokens × `T` frames × `D` dimensions for continuous features; discrete unit sequences are much smaller). Fixed for a given `tasks` object; lowering `batch_size` does not shrink it.
2. **Pair batch buffers.** Each GPU step scores up to `min(batch_size, max_safe_batch())` pairs (distance matrices and DP buffers), capped automatically from free VRAM and scaling with `T` and `D`.

If you hit an out-of-memory error during `run_tasks`, lower `batch_size` first:

```py
results = run_tasks(tasks, backend="cuda", batch_size=512)
```

If the token bank alone exceeds your VRAM, use `backend="cpu"` or reduce how many tokens you evaluate at once. CUDA DTW and edit distance support tokens of at most 128 frames (or units); longer tokens need `backend="cpu"`. See `example_eval_continuous_cuda.py` and `example_eval_discrete_cuda.py`.

### Non-standard features

By default `setup_tasks` looks for `.npy` files and loads them with `np.load`. If your features use another format (e.g. `.pt` tensors), pass `extension` so files are discovered and a `features_maker` that returns a numpy array per utterance. Kind is still inferred from shape: 2-D float for continuous, 1-D integer for discrete.

```py
import torch


def features_maker(path):
    return torch.load(path).float().numpy()  # continuous (T, D)
    # return torch.load(path).long().numpy()  # discrete (T,)


tasks = setup_tasks(
    ...,
    extension=".pt",
    features_maker=features_maker,
)
```

### Plots

Optional helpers to inspect results after `run_tasks` and `evaluate_results`.

`plot_distance_histogram` shows per-condition distance histograms (SWSP/SWDP/… or SW/DW). Each condition is normalized separately, so clean separation there does not contradict a moderate PR curve: ranking mixes all pairs, and different-word pairs outnumber same-word pairs by thousands to one.

`plot_precision_vs_recall` plots the single precision curve against the three recall definitions from the Carlin metrics.

The figures below are from `example_eval_continuous_cuda.py` on LibriSpeech dev-clean with [bshall/hubert](https://github.com/bshall/hubert) layer-12 frames (continuous DTW, cosine, duration-normalized, CUDA backend).

```py
from samediff import plot_distance_histogram, plot_precision_vs_recall

fig_hist = plot_distance_histogram(results)
fig_hist.savefig("distance-histogram.png", format="png")

fig_pr = plot_precision_vs_recall(evaluated_results)
fig_pr.savefig("precision-recall.png", format="png")
```

![DTW cost distribution by pair type](docs/distance-histogram.png)

![Precision vs recall (Carlin metrics)](docs/precision-recall.png)

## Acknowledgements

- Same-different metrics and evaluation protocol from Carlin et al. (2011), [Rapid Evaluation of Speech Representations for Spoken Term Discovery](https://www.isca-archive.org/interspeech_2011/carlin11_interspeech.pdf).
- DTW dynamic programming and duration normalization follow [kamperh/speech_dtw](https://github.com/kamperh/speech_dtw) (MIT); the Rust implementation is a port of `speech_dtw/_dtw.pyx`.
- [Camryn Abrahamson](https://github.com/camrynx) for code and inputs
