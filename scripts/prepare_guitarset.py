"""Convert the official GuitarSet annotation ZIP to the symbolic event format."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.extract_events import extract_events_from_row

STYLES = {
    "BN": "Bossa Nova",
    "Funk": "Funk",
    "Jazz": "Jazz",
    "Rock": "Rock",
    "SS": "Singer-Songwriter",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_zip", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/events_all.jsonl")
    args = parser.parse_args()

    events = []
    with ZipFile(args.annotation_zip) as archive:
        members = sorted(
            (name for name in archive.namelist()
             if name.endswith(".jams") and "__MACOSX" not in Path(name).parts),
            key=lambda name: Path(name).stem,
        )
        if len(members) != 360 or len({Path(name).stem for name in members}) != 360:
            parser.error("expected the official GuitarSet ZIP with 360 distinct JAMS files")
        for name in members:
            track_id = Path(name).stem
            player, song, mode = track_id.split("_")
            style_code = song.split("-")[0].rstrip("0123456789")
            jams_text = archive.read(name).decode("utf-8")
            notes, _ = extract_events_from_row({
                "track_id": track_id,
                "player_id": player,
                "mode": mode,
                "style": STYLES[style_code],
                "jams": jams_text,
                "beats": json.loads(jams_text),
            })
            events.extend(notes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for event in events:
            output.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(f"Wrote {len(events):,} events from {len(members)} tracks to {args.output}")


if __name__ == "__main__":
    main()
