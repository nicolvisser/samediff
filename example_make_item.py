"""Build LibriSpeech same-different `.item` files from word TextGrids.

Edit `TEXTGRID_ROOT` for your machine, then:

    python example_make_item.py
"""

from pathlib import Path

from samediff import make_samediff_item_file

TEXTGRID_ROOT = Path("/mnt/data/alignments/LibriSpeech")


def get_speaker_id(path: Path) -> int:
    # LibriSpeech layout: speaker/chapter/file.TextGrid
    return int(path.parent.parent.name)


assert TEXTGRID_ROOT.exists(), "TEXTGRID_ROOT does not exist. Edit this script."

for subset in ["dev-clean", "dev-other", "test-clean", "test-other"]:
    make_samediff_item_file(
        textgrid_dir=TEXTGRID_ROOT / subset,
        item_file_path=f"data/librispeech-samediff-words-{subset}.item",
        tier_name="words",
        min_chars=5,
        min_dur=0.5,
        min_count=1,
        speaker_fn=get_speaker_id,
    )

print("done")
