"""Guard the GAPS event boundary against upstream malformed predictions."""
import pytest

from scripts.s6a_smoke_audit import validate_events


def event():
    return dict(pitch=60, onset_sec=0.1, offset_sec=0.3, confidence=0.8)


@pytest.mark.parametrize('field,value', [
    ('pitch', -1), ('pitch', 128), ('pitch', 60.5),
    ('onset_sec', -0.1), ('offset_sec', 0.1), ('offset_sec', -1),
    ('confidence', float('nan')), ('onset_sec', float('inf')),
    ('confidence', 1.1),
])
def test_reject_malformed(field, value):
    row = event()
    row[field] = value
    assert not validate_events([row])['pass']


def test_empty_is_explicit_and_distinct_from_smoke_success():
    assert validate_events([])['empty']
    assert validate_events([])['pass']


def test_duplicates_and_order():
    a = event()
    b = dict(a, onset_sec=0.2)
    assert validate_events([a, b])['pass']
    assert not validate_events([b, a])['pass']
    assert validate_events([a, a])['duplicates'] == 1
    assert not validate_events([a, a])['pass']
