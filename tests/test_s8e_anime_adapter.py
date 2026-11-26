"""Known-answer MusicXML checks independent of the source corpus."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.s8e_anime_build_events import parse_score


class MusicXMLAdapterTest(unittest.TestCase):
    def test_tempo_backup_duplicate_staff_and_tie(self):
        events, issues, raw_notes, tempo_changes = parse_score(
            ROOT / "tests/fixtures/s8e_musicxml_tempo_tie_backup.xml")
        self.assertEqual(raw_notes, 3)  # staff 1 is not duplicated
        self.assertEqual(len(events), 2)
        self.assertEqual(issues.get("merged_tie_segment"), 1)
        self.assertEqual(tempo_changes, 2)
        self.assertEqual([(e["pitch"], e["string"], e["fret"]) for e in events],
                         [(64, 0, 0), (65, 0, 1)])
        self.assertAlmostEqual(events[0]["onset"], 0)
        self.assertAlmostEqual(events[0]["duration"], 1.5)
        self.assertAlmostEqual(events[1]["onset"], 1.5)
        self.assertAlmostEqual(events[1]["duration"], 1.0)


if __name__ == "__main__":
    unittest.main()
