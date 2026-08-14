from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import polars as pl
import tgt

SpeakerFn = Callable[[Path], int | str]


@dataclass
class Item:
    file: str
    onset: float
    offset: float
    label: str
    speaker: int | str | None


def get_filename(path: Path) -> str:
    return path.stem


def update_word_counts(item: Item, word_counts: dict) -> None:
    if item.label not in word_counts:
        word_counts[item.label] = 0
    word_counts[item.label] += 1


def char_len_filter(item: Item, min_chars: int = 5) -> bool:
    return len(item.label) >= min_chars


def duration_filter(item: Item, min_dur: float = 0.5) -> bool:
    return item.offset - item.onset >= min_dur


def word_count_filter(item: Item, word_counts: dict, min_count: int = 1) -> bool:
    return word_counts[item.label] >= min_count


def get_item_iter(
    textgrid_dir: Path,
    tier_name: str,
    speaker_fn: SpeakerFn | None = None,
) -> Iterable[Item]:
    textgrid_files = sorted(textgrid_dir.rglob("*.TextGrid"))
    assert len(textgrid_files) > 0, f"No .TextGrid files found in {textgrid_dir}"
    print(f"Found {len(textgrid_files)} .TextGrid files.")
    for textgrid_file in textgrid_files:
        filename = get_filename(textgrid_file)
        speaker_id = speaker_fn(textgrid_file) if speaker_fn is not None else None
        tg = tgt.io.read_textgrid(textgrid_file, include_empty_intervals=False)
        for interval in tg.get_tier_by_name(tier_name):
            yield Item(
                file=filename,
                speaker=speaker_id,
                label=interval.text,
                onset=interval.start_time,
                offset=interval.end_time,
            )


def item_to_dict(item: Item, include_speaker: bool) -> dict:
    row = {
        "#file": item.file,
        "onset": item.onset,
        "offset": item.offset,
        "#word": item.label,
    }
    if include_speaker:
        row["speaker"] = item.speaker
    return row


def make_samediff_item_file(
    textgrid_dir: str | Path,
    item_file_path: str | Path,
    tier_name: str = "words",
    min_chars: int = 5,
    min_dur: float = 0.5,
    min_count: int = 1,
    speaker_fn: SpeakerFn | None = None,
) -> None:
    """Build a space-separated ``.item`` file from Praat TextGrids.

    Scans ``textgrid_dir`` for ``*.TextGrid`` files, reads word intervals from
    ``tier_name``, and applies filters before writing the item file.

    Args:
        textgrid_dir: Directory containing ``.TextGrid`` files (searched
            recursively).
        item_file_path: Output path for the ``.item`` file.
        tier_name: TextGrid tier to read (default ``"words"``).
        min_chars: Drop words shorter than this many characters.
        min_dur: Drop intervals shorter than this many seconds.
        min_count: Drop words that occur fewer than this many times after the
            char-length and duration filters. Use ``min_count >= 2`` so that
            same-word pairs exist for evaluation.
        speaker_fn: Optional callable mapping each TextGrid path to a speaker
            ID. When provided, a ``speaker`` column is included in the output.
    """
    textgrid_dir = Path(textgrid_dir)
    item_file_path = Path(item_file_path)

    items = list(get_item_iter(textgrid_dir, tier_name, speaker_fn=speaker_fn))

    items = filter(partial(char_len_filter, min_chars=min_chars), items)
    items = filter(partial(duration_filter, min_dur=min_dur), items)
    items = list(items)

    word_counts = {}
    for item in items:
        update_word_counts(item, word_counts)
    items = filter(
        partial(word_count_filter, word_counts=word_counts, min_count=min_count), items
    )

    include_speaker = speaker_fn is not None
    items = map(partial(item_to_dict, include_speaker=include_speaker), items)

    df = pl.DataFrame(items)
    sort_cols = ["speaker", "#file", "onset"] if include_speaker else ["#file", "onset"]
    df = df.sort(sort_cols)
    print(df.head(10))

    item_file_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(item_file_path, separator=" ")
    print(f"Saved {len(df)} rows to {item_file_path.absolute()}")
