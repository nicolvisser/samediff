"""Extract bshall/hubert discrete units (50 Hz) from LibriSpeech.

Uses ``hubert_discrete`` and ``hubert.units()``.

Edit ``WAV_ROOT``, then:

    python example_extract_hubert_bshall_discrete.py
"""

from pathlib import Path

import torch
from rich.progress import track
from torchcodec.decoders import AudioDecoder

# configure
WAV_ROOT = Path("/mnt/data/datasets/waveforms/LibriSpeech/dev-clean")
WAV_TREE_ROOT = WAV_ROOT.parent.parent
FEATURE_ROOT = Path("output/bshall-hubert-discrete")
SKIP_EXISTING = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000

assert WAV_ROOT.exists(), "WAV_ROOT does not exist. Point to LibriSpeech/dev-clean"

hubert = torch.hub.load(
    "bshall/hubert:main",
    "hubert_discrete",
    trust_repo=True,
    source="github",
)
hubert = hubert.eval().to(DEVICE)

out_root = FEATURE_ROOT / "LibriSpeech/dev-clean"
flac_files = sorted(WAV_ROOT.rglob("*.flac"))
print(f"{len(flac_files)} files  →  {out_root}  (device={DEVICE})")

with torch.inference_mode():
    for flac in track(flac_files, description="Extracting units"):
        out_fn = out_root / flac.relative_to(WAV_TREE_ROOT).with_suffix(".pt")
        if SKIP_EXISTING and out_fn.exists():
            continue

        decoder = AudioDecoder(flac, sample_rate=SAMPLE_RATE, num_channels=1)
        wav = decoder.get_all_samples().data.unsqueeze(0).to(DEVICE)

        units = hubert.units(wav)
        out_fn.parent.mkdir(parents=True, exist_ok=True)
        torch.save(units.cpu(), out_fn)
