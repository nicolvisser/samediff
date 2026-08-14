"""Extract bshall/hubert continuous frame features (50 Hz) from LibriSpeech.

Uses ``hubert_discrete`` and ``hubert.encode()`` at ``LAYER`` (768-d frames).

Edit ``WAV_ROOT``, then:

    python example_extract_hubert_bshall_continuous.py
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from rich.progress import track
from torchcodec.decoders import AudioDecoder

# configure
WAV_ROOT = Path("/mnt/data/datasets/waveforms/LibriSpeech/dev-clean")
WAV_TREE_ROOT = WAV_ROOT.parent.parent
FEATURE_ROOT = Path("output/bshall-hubert-continuous")
LAYER = 12
SKIP_EXISTING = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
CENTER_PAD = (400 - 320) // 2

assert WAV_ROOT.exists(), "WAV_ROOT does not exist. Point to LibriSpeech/dev-clean"

hubert = torch.hub.load(
    "bshall/hubert:main",
    "hubert_discrete",
    trust_repo=True,
    source="github",
)
hubert = hubert.eval().to(DEVICE)

layer_dir = FEATURE_ROOT / f"layer-{LAYER}/LibriSpeech/dev-clean"
flac_files = sorted(WAV_ROOT.rglob("*.flac"))
print(f"{len(flac_files)} files  →  {layer_dir}  (device={DEVICE})")

with torch.inference_mode():
    for flac in track(flac_files, description="Extracting frames"):
        out_fn = layer_dir / flac.relative_to(WAV_TREE_ROOT).with_suffix(".pt")
        if SKIP_EXISTING and out_fn.exists():
            continue

        decoder = AudioDecoder(flac, sample_rate=SAMPLE_RATE, num_channels=1)
        wav = decoder.get_all_samples().data.unsqueeze(0).to(DEVICE)
        wav = F.pad(wav, (CENTER_PAD, CENTER_PAD))

        features, _ = hubert.encode(wav, layer=LAYER)
        out_fn.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features.squeeze(0).float().cpu(), out_fn)
