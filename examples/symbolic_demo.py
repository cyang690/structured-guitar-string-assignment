"""Print tablature for a synthetic phrase with the cost-only DP baseline."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from baselines.chord_dp import predict_track
from web.export import export_ascii_tab


def main():
    phrase = [(0.0, (52, 59, 64)), (0.55, (55, 59, 67)), (1.1, (57, 60, 64))]
    events = [
        {"pitch": pitch, "onset": onset, "duration": 0.4, "chord_group": group,
         "chord_size": len(pitches), "string": None, "fret": None}
        for group, (onset, pitches) in enumerate(phrase)
        for pitch in pitches
    ]
    output = ROOT / "outputs" / "example_tab.txt"
    output.parent.mkdir(exist_ok=True)
    export_ascii_tab(output, events, predict_track(events))
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
