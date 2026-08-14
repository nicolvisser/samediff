"""Same-different evaluation on bshall HuBERT continuous frames (CUDA).

Prerequisites:
    python example_make_item.py
    python example_extract_hubert_bshall_continuous.py

If VRAM is tight, lower batch_size (see README GPU section).
"""

from pathlib import Path

import torch

from samediff import (
    evaluate_results,
    plot_distance_histogram,
    plot_precision_vs_recall,
    run_tasks,
    setup_tasks,
)

if __name__ == "__main__":
    out_dir = Path("output/eval/continuous-cuda")
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = setup_tasks(
        item_file_path="data/librispeech-samediff-words-dev-clean.item",
        features_dir="output/bshall-hubert-continuous/layer-12/LibriSpeech/dev-clean",
        frequency=50,
        extension=".pt",
        features_maker=lambda path: torch.load(path).float().numpy(),
    )

    results = run_tasks(
        tasks,
        backend="cuda",
        metric="cosine",
        dur_normalize=True,
    )
    evaluated_results = evaluate_results(results)

    print(f"AP: {evaluated_results.average_precision}")
    print(f"PRB SW: {evaluated_results.prb_sw}")
    print(f"PRB SWSP: {evaluated_results.prb_swsp}")
    print(f"PRB SWDP: {evaluated_results.prb_swdp}")
    evaluated_results.save_json(out_dir / "results.json")

    hist_path = out_dir / "distance-histogram.png"
    fig_hist = plot_distance_histogram(results)
    fig_hist.savefig(hist_path, format="png")
    print(f"Saved distance histogram to {hist_path.resolve()}")

    pr_path = out_dir / "precision-recall.png"
    fig_pr = plot_precision_vs_recall(evaluated_results)
    fig_pr.savefig(pr_path, format="png")
    print(f"Saved precision-recall plot to {pr_path.resolve()}")
