"""Probe the authors' Baidu share with their published extraction code.

Only lists files. Does not log cookies/tokens or download any content.
"""
import re
import json
from urllib.parse import unquote
import requests

SHARE = 'https://pan.baidu.com/s/1PF8EAHkHmFhx7ySVRbWMDA'
SURL = 'PF8EAHkHmFhx7ySVRbWMDA'


def main():
    session = requests.Session()
    page = session.get(SHARE, timeout=25)
    page.raise_for_status()
    verification = session.post(f'https://pan.baidu.com/share/verify?surl={SURL}',
                                data={'pwd': 'gjwq', 'vcode': '', 'vcode_str': ''},
                                headers={'Referer': page.url}, timeout=25)
    verification.raise_for_status()
    code = verification.json().get('errno')
    print('verify_errno:', code)
    if code != 0:
        return
    page = session.get(SHARE, timeout=25)
    page.raise_for_status()
    html = page.text
    for field in ('shareid', 'share_uk'):
        found = re.search(rf'{field}["\']?\s*:\s*["\']?(\d+)', html)
        print(field + ':', found.group(1) if found else 'not_in_page')
    print('page_url:', page.url)
    position = html.find('"file_list":[')
    if position >= 0:
        files, _ = json.JSONDecoder().raw_decode(html[position+12:])
        print('root_files:', [(f.get('server_filename'), f.get('isdir')) for f in files])
    listing = session.get('https://pan.baidu.com/share/list',
                          params={'uk': '205793194', 'shareid': '6769035684',
                                  'dir': '/SynthTab', 'page': 1, 'num': 100},
                          headers={'Referer': SHARE}, timeout=25)
    listing.raise_for_status()
    try:
        payload = listing.json()
        print('list_errno:', payload.get('errno'))
        print('files:', [(entry.get('server_filename'), entry.get('size'), entry.get('isdir'))
                         for entry in payload.get('list', [])])
        symbolic = next((entry for entry in payload.get('list', [])
                         if entry.get('server_filename') == 'all_jams_midi_V2_60000_tracks.zip'), None)
        if symbolic:
            print('symbolic_bytes:', symbolic['size'])
            response = session.post('https://pan.baidu.com/api/sharedownload',
                    params={'clienttype': 0, 'channel': 'chunlei', 'web': 1},
                    data={'encrypt': 0, 'extra': json.dumps({'sekey': unquote(session.cookies.get('BDCLND', ''))}),
                          'uk': '205793194', 'primaryid': '6769035684', 'product': 'share',
                          'fid_list': json.dumps([symbolic['fs_id']]), 'type': 'dlink'},
                    headers={'Referer': SHARE}, timeout=25)
            print('download_api_http:', response.status_code)
            print('download_api_errno:', response.json().get('errno'))
            print('download_link_present:', bool(response.json().get('list', [{}])[0].get('dlink')))
    except ValueError:
        print('list_response_non_json:', listing.status_code)


if __name__ == '__main__':
    main()
