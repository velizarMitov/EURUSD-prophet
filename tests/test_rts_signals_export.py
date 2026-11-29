"""rts-signals task 6.1: the chart file."""

import os

import pandas as pd
import pytest

from src.rts_signals import load_config
from src.rts_signals.export import FIELDS, build, safe_rebuild
from src.rts_signals.ingest import RECS, ingest_bytes, read_csv, rpath

FIX = os.path.join(os.path.dirname(__file__), 'fixtures', 'rts_signals')


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c['paths'] = dict(c['paths'], results=str(tmp_path / 'results'), artifacts=str(tmp_path / 'art'))
    for name in ('spot_112326.txt', 'spot_112526.txt'):
        with open(os.path.join(FIX, name), encoding='utf-8') as fh:
            ingest_bytes(c, name.encode(), 'drop', text=fh.read())
    return c


def rows(text):
    lines = [l for l in text.splitlines() if not l.startswith('#')]
    hdr = lines[0].split('\t')
    assert hdr == FIELDS
    return [dict(zip(hdr, l.split('\t'))) for l in lines[1:]], text


def recs(cfg):
    d = pd.DataFrame(read_csv(rpath(cfg, RECS)))
    return d[d['kind'] == 'spot']


def test_today_rows_for_the_latest_report(cfg):
    before_open = pd.Timestamp('2026-11-25 23:30', tz='UTC')            # label clock, before the session
    r, text = rows(build(cfg, recs(cfg), pd.DataFrame(), pd.DataFrame(), 40, before_open))
    jpy = next(x for x in r if x['symbol'] == 'USDJPY' and x['kind'] == 'today')
    assert (jpy['direction'], jpy['entry'], jpy['stop'], jpy['target']) == ('BUY', '158.98', '158.58', '159.42')
    assert jpy['start'] == '2026.11.26 00:00' and jpy['end'] == '2026.11.27 18:00'   # Thanksgiving extends it
    eur = next(x for x in r if x['symbol'] == 'EURUSD' and x['kind'] == 'today')
    assert eur['label_bg'] == 'RTS: SELL 1.1009 (партизански) · стоп 1.1044 · цел 1.0968 · непроверено'
    assert all(x['label_bg'].startswith('RTS:') and x['label_en'].startswith('RTS:') for x in r if x['kind'] != 'rule')
    assert all(x['label_bg'].endswith('непроверено') for x in r if x['kind'] == 'today')
    assert '40 / 300 · няма присъда' in text
    assert sum(x['kind'] == 'trade' for x in r) == 6                    # the 11/23 report's rows are past
    assert 'lot' not in text.lower() and 'лот' not in text.lower()


def test_after_the_session_rows_are_past_trades(cfg):
    after = pd.Timestamp('2026-11-28 12:00', tz='UTC')
    r, _ = rows(build(cfg, recs(cfg), pd.DataFrame(), pd.DataFrame(), 0, after))
    assert not any(x['kind'] == 'today' for x in r)


def test_failed_write_reports_export_failed(cfg, tmp_path):
    blocker = tmp_path / 'not_a_folder'
    blocker.write_text('x')
    assert safe_rebuild(cfg, env={'MT5_COMMON_FILES': str(blocker)}).startswith('export failed')
    assert len(read_csv(rpath(cfg, RECS))) == 12                         # no stored row changed


def test_rebuild_writes_the_file(cfg, tmp_path):
    common = tmp_path / 'common'
    assert safe_rebuild(cfg, env={'MT5_COMMON_FILES': str(common)},
                        now_label=pd.Timestamp('2026-11-25 23:30', tz='UTC')) == 'exported'
    assert (common / 'EURUSDProphet' / 'rts_signals.tsv').exists()


def test_rts_record_rows_and_all_days(cfg):
    rts = pd.DataFrame([{'entry_date': '2026-11-23', 'pair': 'POUND', 'symbol': 'GBPUSD', 'side': 'sell',
                         'entry': '1.3081', 'rule': '0', 'exit': '1.3024', 'rts_points': '57', 'label': 'confirmed',
                         'entry_time': '2026-11-23 00:00:00+00:00', 'exit_time': '2026-11-23 15:12:00+00:00'},
                        {'entry_date': '2026-11-02', 'pair': 'EURO', 'symbol': 'EURUSD', 'side': 'buy',
                         'entry': '1.2', 'rule': '0', 'exit': '1.21', 'rts_points': '100', 'label': 'not reproducible',
                         'entry_time': '', 'exit_time': ''}])
    r, text = rows(build(cfg, recs(cfg), pd.DataFrame(), pd.DataFrame(), 0,
                         pd.Timestamp('2026-11-28 12:00', tz='UTC'), rts))
    rec = [x for x in r if x['kind'] == 'rts']
    assert len(rec) == 1                                          # an untraded entry has no place on the chart
    g = rec[0]
    assert (g['symbol'], g['direction'], g['entry'], g['exit'], g['entry_time'], g['exit_time']) == \
        ('GBPUSD', 'SELL', '1.3081', '1.3024', '2026.11.23 00:00', '2026.11.23 15:12')
    assert g['label_bg'] == 'RTS отчет: SELL 1.3081 → 1.3024 · +57 т. · правило 0 · потвърдена'
    assert sum(x['kind'] == 'trade' for x in r) == 12              # every received report day, not a window
    assert 'lot' not in text.lower()


def test_rule_rows_preview_before_the_open(cfg):
    before_open = pd.Timestamp('2026-11-25 23:30', tz='UTC')
    r, text = rows(build(cfg, recs(cfg), pd.DataFrame(), pd.DataFrame(), 0, before_open))
    eur = [x for x in r if x['kind'] == 'rule' and x['symbol'] == 'EURUSD']
    got = {(x['entry_type'], x['status']): (x['direction'], x['entry'], x['stop'], x['target']) for x in eur}
    assert got[('rule2', 'armed')] == ('SELL', '1.0935', '1.0975', '1.0875')
    assert got[('rule4', 'armed')] == ('BUY', '1.1055', '1.1011', '1.1103')
    assert got[('rule5', 'gap_against')][:2] == ('BUY', '1.1015')
    assert all(x['start'] == '2026.11.26 00:00' and x['end'] == '2026.11.27 18:00' for x in eur)
    assert 'преди отварянето' in text
    assert all(x['label_bg'].endswith('непроверено') or x['status'] == 'gap_against' for x in eur)
    assert not any(x['kind'] == 'rule' for x in r if x['report_date'] == '2026.11.23')   # past days: none


def test_rule4_gap_and_rule2_after_stop_labels():
    from src.rts_signals.export import _rule_label
    from src.rts_signals.rules import load_rules
    rules = load_rules()
    g = {'rule': 4, 'side': 'BUY', 'level': 1.1055, 'stop': None, 'target': None, 'cond': 'gap_against'}
    bg, en = _rule_label(g, 4, rules)
    assert bg.endswith('стоп 44 т. · цел 48 т. · непроверено') and 'at the open' in en
    a = {'rule': 2, 'side': 'SELL', 'level': 1.0970, 'stop': 1.1010, 'target': 1.0910, 'cond': 'after_stop'}
    assert 'стигне 1.0970' in _rule_label(a, 4, rules)[0]
