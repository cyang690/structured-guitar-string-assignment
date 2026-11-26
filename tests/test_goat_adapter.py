import io
import struct
import zipfile
import pytest

from src.data.goat_adapter import adapt_item, align_pitch_sequences, parse_gpif, parse_midi


def _gp(notes):
    note_xml = []
    for i, (pitch, string, fret, extra) in enumerate(notes):
        note_xml.append(f'<Note id="{i}"><Properties><Property name="Midi"><Number>{pitch}</Number></Property>'
                        f'<Property name="String"><String>{string}</String></Property>'
                        f'<Property name="Fret"><Fret>{fret}</Fret></Property>{extra}</Properties></Note>')
    ids = " ".join(str(i) for i in range(len(notes)))
    xml = (f'<GPIF><Tracks><Track><Staves><Staff><Properties>'
           f'<Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>'
           f'<Property name="CapoFret"><Fret>0</Fret></Property></Properties></Staff></Staves></Track></Tracks>'
           f'<MasterBars><MasterBar><Bars>0</Bars></MasterBar></MasterBars>'
           f'<Bars><Bar id="0"><Voices>0</Voices></Bar></Bars>'
           f'<Voices><Voice id="0"><Beats>0</Beats></Voice></Voices>'
           f'<Beats><Beat id="0"><Notes>{ids}</Notes></Beat></Beats>'
           f'<Notes>{"".join(note_xml)}</Notes></GPIF>').encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z: z.writestr("Content/score.gpif", xml)
    return out.getvalue()


def _vlq(v):
    chunks = [v & 127]; v >>= 7
    while v: chunks.append((v & 127) | 128); v >>= 7
    return bytes(reversed(chunks))


def _midi(pitches):
    events = bytearray()
    for pitch in pitches:
        events += _vlq(0) + bytes([0x90, pitch, 80])
        events += _vlq(480) + bytes([0x80, pitch, 0])
    events += b'\x00\xff\x2f\x00'
    return b'MThd' + struct.pack('>IHHH', 6, 0, 1, 480) + b'MTrk' + struct.pack('>I', len(events)) + events


def test_gpif_string_direction_and_labels():
    parsed = parse_gpif(_gp([(40, 0, 0, ''), (64, 5, 0, '')]))
    assert [e['string'] for e in parsed['events']] == [5, 0]
    assert parsed['tunings'] == [[40, 45, 50, 55, 59, 64]]


def test_midi_channel_not_used_as_string():
    events = parse_midi(_midi([40, 64]))
    assert [e['channel'] for e in events] == [0, 0]
    assert events[0]['duration'] == 0.5


def test_real_fast_tempo_overrides_default():
    data = _midi([64])
    track = b'\x00\xff\x51\x03' + (250000).to_bytes(3, 'big') + data[22:]
    data = data[:18] + struct.pack('>I', len(track)) + track
    note = parse_midi(data)[0]
    assert note['duration'] == 0.25
    assert note['duration_quarters'] == 1


def test_unclosed_notes_are_not_silently_discarded():
    track = b'\x00\x90\x40\x50\x00\xff\x2f\x00'
    data = _midi([])[:18] + struct.pack('>I', len(track)) + track
    with pytest.raises(ValueError, match='Unclosed'):
        parse_midi(data)


def test_alignment_does_not_force_pitch_mismatch():
    gp = [{'pitch': 40}, {'pitch': 41}, {'pitch': 43}]
    midi = [{'pitch': 40}, {'pitch': 42}, {'pitch': 43}]
    assert align_pitch_sequences(gp, midi)['pairs'] == [(0, 0), (2, 2)]


def test_adapter_marks_inconsistent_fretboard_and_technique():
    gp = _gp([(40, 0, 0, ''), (64, 5, 3, '<Property name="Bend"/>')])
    result = adapt_item(gp, _midi([40, 64]), 'fixture')
    assert result['alignment']['matched_count'] == 2
    assert result['events'][0]['core_eligible']
    assert result['events'][0]['beat_phase'] == 0.0
    assert result['events'][0]['chord_group'] == 0
    assert result['events'][1]['chord_group'] == 1
    assert 'pitch_string_fret_inconsistent' in result['events'][1]['exclusion_reasons']
    assert any(r.startswith('technique:') for r in result['events'][1]['exclusion_reasons'])
