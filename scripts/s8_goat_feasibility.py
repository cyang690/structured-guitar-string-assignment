"""Read-only archive audit; writes derived audit only, never model predictions."""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT / 'data/raw/stage8/GOAT.zip'
out = ROOT / 'outputs/stage8/goat_feasibility.json'

def vlq(data, pos):
    value = 0
    while True:
        b = data[pos]; pos += 1
        value = (value << 7) | (b & 127)
        if b < 128:
            return value, pos

def midi_info(data):
    assert data[:4] == b'MThd'
    header = struct.unpack('>I', data[4:8])[0]
    fmt, nt, ticks = struct.unpack('>HHH', data[8:14])
    pos = 8 + header
    channels = collections.Counter(); names = []; count = 0
    for _ in range(nt):
        assert data[pos:pos+4] == b'MTrk'
        size = struct.unpack('>I', data[pos+4:pos+8])[0]
        track = data[pos+8:pos+8+size]; pos += 8+size
        p = 0; running = None
        while p < len(track):
            _, p = vlq(track, p)
            status = track[p]
            if status >= 128:
                p += 1
                if status < 240: running = status
            else:
                status = running
            if status == 255:
                typ = track[p]; p += 1
                n, p = vlq(track, p)
                if typ == 3: names.append(track[p:p+n].decode('latin1'))
                p += n
            elif status in (240,247):
                n,p = vlq(track,p); p += n
            else:
                kind = status & 240
                n = 1 if kind in (192,208) else 2
                if kind == 144 and track[p+1] > 0:
                    channels[status & 15] += 1; count += 1
                p += n
    return {'tracks': nt, 'note_on_count': count, 'channels': dict(channels), 'names': names}

with zipfile.ZipFile(archive) as z:
    names = set(z.namelist())
    actual = [n for n in names if n.startswith('GOAT/') and not n.endswith('/')]
    rows = list(csv.DictReader(io.StringIO(z.read('GOAT/metadata.csv').decode('utf-8-sig'), newline=None)))
    items = []; missing = []
    for row in rows:
        item = row['item']; base = f'GOAT/data/{item}/{item}'
        paths = {}
        for key,value in row.items():
            if 'path' in key and value:
                resolved = value.replace('GOAT/', 'GOAT/data/', 1)
                paths[key] = resolved
                if resolved not in names: missing.append([item,key,resolved])
        gpbytes = z.read(base+'.gp')
        with zipfile.ZipFile(io.BytesIO(gpbytes)) as gp:
            root = ET.fromstring(gp.read('Content/score.gpif'))
        tunings = [p.findtext('Pitches') for p in root.findall('./Tracks/Track/Staves/Staff/Properties/Property') if p.get('name')=='Tuning']
        capos = [p.findtext('Fret') for p in root.findall('./Tracks/Track/Staves/Staff/Properties/Property') if p.get('name')=='CapoFret']
        notes = root.findall('./Notes/Note'); labelled = 0; fret_out = 0
        props = collections.Counter()
        for note in notes:
            values = {p.get('name'): p for p in note.findall('./Properties/Property')}
            props.update(values.keys())
            if 'String' in values and 'Fret' in values:
                labelled += 1
                f = int(values['Fret'].findtext('Fret'))
                fret_out += not 0 <= f <= 24
        aligned = paths.get('finealigned_midi_path')
        mi = midi_info(z.read(aligned)) if aligned else None
        tokens = paths.get('dadagp_path')
        token_data = z.read(tokens) if tokens and tokens in names else None
        standard = len(tunings)==1 and tunings[0]=='40 45 50 55 59 64' and all(c=='0' for c in capos)
        items.append({'item':item,'official_split':row['split'],'metadata_tuning':row['tuning_class'],
            'player':row['player'],'gp_tunings':tunings,'capos':capos,'standard_six_string_capo0':standard,
            'gp_note_elements':len(notes),'string_fret_note_elements':labelled,'fret_outside_0_24':fret_out,
            'note_properties':dict(props),'finealigned_midi':mi,'alignment_f_measure':row['alignment_f_measure_fine'],
            'token_present':token_data is not None,'token_sha256':hashlib.sha256(token_data).hexdigest() if token_data else None,
            'gp_sha256':hashlib.sha256(gpbytes).hexdigest(),'paths':paths})
    print('Metadata/GP/MIDI inspection completed; checking archive CRC...',flush=True)
    bad = z.testzip()
    audit = {'date':'2026-10-08','archive_bytes':archive.stat().st_size,'archive_entries':len(names),
        'real_file_extensions':dict(collections.Counter(Path(n).suffix for n in actual)),
        'uncompressed_real_bytes':sum(z.getinfo(n).file_size for n in actual),
        'zip_crc_bad_member':bad,'unsafe_paths':[n for n in names if n.startswith(('/', '\\')) or '..' in Path(n).parts],
        'metadata_rows':len(rows),'missing_referenced_files':missing,
        'official_split':dict(collections.Counter(r['split'] for r in rows)),
        'players':dict(collections.Counter(r['player'] for r in rows)),
        'metadata_tuning':dict(collections.Counter(r['tuning_class'] for r in rows)),
        'gp_tuning_counts':dict(collections.Counter('|'.join(i['gp_tunings']) for i in items)),
        'standard_capo0_items':sum(i['standard_six_string_capo0'] for i in items),
        'standard_capo0_with_aligned_midi':sum(i['standard_six_string_capo0'] and i['finealigned_midi'] is not None for i in items),
        'aligned_midi_items':sum(i['finealigned_midi'] is not None for i in items),
        'metadata_standard_but_gp_not_core':[i['item'] for i in items if i['metadata_tuning']=='standard' and not i['standard_six_string_capo0']],
        'items':items,'status':'CONDITIONALLY_FEASIBLE_ADAPTER_AND_GROUPING_PENDING'}
print('Computing archive SHA256...',flush=True)
with archive.open('rb') as f:
    audit['archive_sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
out.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in audit.items() if k!='items'},ensure_ascii=False,indent=2))
