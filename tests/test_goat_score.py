import io
import zipfile

from src.data.goat_score import read_score


def fixture(tie=True, repeat=False):
    xml = '''<GPIF><MasterBars><MasterBar><Time>4/4</Time><Bars>0</Bars>REPEAT</MasterBar></MasterBars>
    <Bars><Bar id="0"><Voices>0 1</Voices></Bar></Bars>
    <Voices><Voice id="0"><Beats>0 1</Beats></Voice><Voice id="1"><Beats>2</Beats></Voice></Voices>
    <Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>
    <Beat id="2"><Rhythm ref="1"/><Notes>2</Notes></Beat></Beats>
    <Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>
    <Rhythm id="1"><NoteValue>Eighth</NoteValue><AugmentationDot count="1"/>
    <PrimaryTuplet num="3" den="2"/></Rhythm></Rhythms><Notes>NOTES</Notes></GPIF>'''
    notes = []
    for i, pitch, string, extra in [(0, 40, 0, '<Tie origin="true" destination="false"/>'),
                                   (1, 40, 0, '<Tie origin="false" destination="true"/>' if tie else ''),
                                   (2, 64, 5, '')]:
        notes.append(f'<Note id="{i}">{extra}<Properties><Property name="String"><String>{string}</String></Property>'
                     f'<Property name="Fret"><Fret>0</Fret></Property><Property name="Midi"><Number>{pitch}</Number></Property></Properties></Note>')
    xml = xml.replace('NOTES', ''.join(notes)).replace('REPEAT', '<Repeat start="true"/>' if repeat else '')
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        archive.writestr('Content/score.gpif', xml)
    return stream.getvalue()


def test_tie_origin_retained_destination_merged_and_voices_simultaneous():
    score = read_score(fixture())
    assert not score['issues']
    assert len(score['events']) == 2
    low, high = score['events']
    assert low['duration_quarters'] == 2
    assert low['tie_segments'] == 2
    assert high['onset_quarters'] == low['onset_quarters'] == 0
    assert high['duration_quarters'] == 0.5


def test_reattack_is_not_merged():
    assert len(read_score(fixture(tie=False))['events']) == 3


def test_unsupported_repeat_is_explicit_not_silently_certified():
    score = read_score(fixture(repeat=True))
    assert 'unsupported_Repeat' in score['issues']
    assert score['status'] == 'REQUIRES_NOTATION_SUPPORT'
