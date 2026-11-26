"""Conservative GPIF musical-time reader, separate from legacy pitch alignment.

Unsupported notation is reported, never silently interpreted as a plain score.
Times are quarter-note units, not audio seconds.
"""
from fractions import Fraction
import io
import xml.etree.ElementTree as ET
import zipfile

from .goat_adapter import _ints, _property_map

VALUES = dict(zip(('Whole', 'Half', 'Quarter', 'Eighth', '16th', '32nd', '64th', '128th'),
                  (Fraction(4, 2**i) for i in range(8))))


def read_score(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = ET.fromstring(archive.read('Content/score.gpif'))
    tables = {name: {n.get('id'): n for n in root.findall(f'./{name}s/{name}')}
              for name in ('Bar', 'Voice', 'Beat', 'Note', 'Rhythm')}
    events, issues, previous = [], set(), {}
    bar_start = Fraction(0)
    for bar_index, master in enumerate(root.findall('./MasterBars/MasterBar')):
        for tag in ('Repeat', 'AlternateEndings', 'TripletFeel', 'Jump', 'Directions'):
            node = master.find(tag)
            if node is not None and (tag != 'TripletFeel' or node.text not in (None, 'None')):
                issues.add('unsupported_' + tag)
        numerator, denominator = map(int, master.findtext('Time', '4/4').split('/'))
        bar_length = Fraction(numerator * 4, denominator)
        for staff, bar_id in enumerate(_ints(master.findtext('Bars'))):
            bar = tables['Bar'][str(bar_id)]
            for voice_slot, voice_id in enumerate((bar.findtext('Voices') or '').split()):
                if voice_id == '-1':
                    continue
                voice = tables['Voice'][voice_id]
                cursor = bar_start
                for beat_id in _ints(voice.findtext('Beats')):
                    beat = tables['Beat'][str(beat_id)]
                    rhythm = tables['Rhythm'][beat.find('Rhythm').get('ref')]
                    duration = VALUES[rhythm.findtext('NoteValue')]
                    dot = rhythm.find('AugmentationDot')
                    if dot is not None:
                        count = int(dot.get('count', '1'))
                        duration *= 2 - Fraction(1, 2**count)
                    tuplet = rhythm.find('PrimaryTuplet')
                    if tuplet is not None:
                        duration *= Fraction(int(tuplet.get('den')), int(tuplet.get('num')))
                    grace = beat.findtext('GraceNotes')
                    if grace and grace != 'OnBeat':
                        issues.add('unsupported_GraceNotes_' + grace)
                    for tag in ('Arpeggio', 'Whammy', 'Tremolo'):
                        if beat.find(tag) is not None:
                            issues.add('unsupported_' + tag)
                    for note_id in _ints(beat.findtext('Notes')):
                        note = tables['Note'][str(note_id)]
                        props = _property_map(note)
                        if not {'String', 'Fret', 'Midi'} <= props.keys():
                            issues.add('missing_note_label')
                            continue
                        string = 5 - int(props['String'].findtext('String'))
                        pitch = int(props['Midi'].findtext('Number'))
                        fret = int(props['Fret'].findtext('Fret'))
                        techniques = sorted(p for p in props if any(token in p.lower() for token in
                                            ('bend', 'harmonic', 'mute', 'slide', 'trill', 'tapped', 'hopo')))
                        techniques.extend(child for child in ('LetRing', 'Vibrato')
                                          if note.find(child) is not None)
                        techniques.sort()
                        key = (staff, voice_slot, string)
                        tie = note.find('Tie')
                        destination = tie is not None and tie.get('destination') == 'true'
                        if destination:
                            prior = previous.get(key)
                            if prior is None or prior['pitch'] != pitch or prior['_end'] != cursor:
                                issues.add('broken_tie')
                            else:
                                prior['_end'] = cursor + duration
                                prior['tie_segments'] += 1
                                prior['techniques'] = sorted(set(prior['techniques']) | set(techniques))
                        else:
                            event = {'pitch': pitch, 'string': string, 'fret': fret,
                                     'master_bar': bar_index, 'staff': staff,
                                     'voice': voice_slot, 'gp_note_id': note_id,
                                     'techniques': techniques,
                                     '_start': cursor, '_end': cursor + duration,
                                     'tie_segments': 1}
                            events.append(event)
                            previous[key] = event
                    # GPIF OnBeat ornaments occupy sound time but no notated
                    # measure time; the exported MIDI confirms this behavior.
                    if not grace:
                        cursor += duration
                if cursor > bar_start + bar_length:
                    issues.add('voice_exceeds_measure')
        bar_start += bar_length
    for event in events:
        start, end = event.pop('_start'), event.pop('_end')
        event.update(onset_quarters=float(start), duration_quarters=float(end-start),
                     beat_phase=float(start % 1))
    events.sort(key=lambda e: (e['onset_quarters'], e['pitch'], e['string']))
    return {'events': events, 'issues': sorted(issues),
            'status': 'REQUIRES_NOTATION_SUPPORT' if issues else 'PARSED_PENDING_MIDI_VALIDATION'}
