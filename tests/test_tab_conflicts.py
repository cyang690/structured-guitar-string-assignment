"""Regression: simultaneous same-string predictions must not disappear in TAB."""
import html
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.tab_layout import tab_cells
from web.playback import playback_html
from web.export import export_ascii_tab


@pytest.fixture
def chord():
    events = [dict(pitch=p, onset=14.746+i*.0001, duration=.9, chord_group=28)
              for i, p in enumerate([57, 60, 45])]
    predictions = [dict(pred_string=s, pred_fret=f) for s, f in [(2, 2), (2, 5), (5, 5)]]
    return events, predictions


def test_conflicting_notes_survive_playback_payload(chord):
    events, predictions = chord
    markup = playback_html({"events": events, "predictions": {"soft": predictions}}, "soft")
    cells = json.loads(html.unescape(re.search(r'data-notes="([^"]+)"', markup).group(1)))
    assert sum(len(cell["indices"]) for cell in cells) == 3
    assert cells[0]["label"] == "2/5" and cells[0]["conflict"]
    assert cells[0]["indices"] == [0, 1]
    assert not cells[1]["conflict"]


def test_ascii_preserves_both_conflicting_frets(chord, tmp_path):
    events, predictions = chord
    path = export_ascii_tab(tmp_path / "tab.txt", events, predictions)
    lines = path.read_text().splitlines()
    assert "2/5" in lines[2]
    assert "5" in lines[5]
    assert "conflict" in lines[-1]


def test_repeated_chords_and_valid_assignments_stay_separate(chord):
    events, predictions = chord
    events = events + [{**e, "chord_group": 29, "onset": e["onset"]+.5} for e in events]
    predictions = predictions + [dict(pred_string=s, pred_fret=f) for s, f in [(3, 7), (2, 5), (4, 0)]]
    cells = tab_cells(events, predictions)
    assert sum(len(cell["indices"]) for cell in cells) == 6
    assert len([cell for cell in cells if cell["group"] == 29]) == 3
    assert all(not cell["conflict"] for cell in cells if cell["group"] == 29)
