"""rts-signals: today's contingency levels (Rules 2-5) for the chart; descriptive, never scored."""

import numpy as np
import pandas as pd
import pytest

from src.rts_signals import load_config
from src.rts_signals.contingency import live_levels, preview
from src.rts_signals.rules import session


@pytest.fixture
def cfg():
    return load_config()


def rec(**kw):
    r = {'report_date': '2026-11-25', 'pair': 'EURO', 'direction': 'SELL', 'npr': 'false', 'entry_type': 'guerilla',
         'close': '1.0975', 'entry': '1.1009', 'stop': '1.1044', 'target': '1.0968'}
    r.update(kw)
    return r


def by(levels):
    return {(l['rule'], l['cond']): l for l in levels}


def bars_path(s, prices):
    t = pd.date_range(s['open'], periods=len(prices), freq='1min')
    p = np.asarray(prices, dtype=float)
    return pd.DataFrame({'open': p, 'high': p + 0.0001, 'low': p - 0.0001, 'close': p, 'spread': 10.0}, index=t)


def test_guerilla_preview_arms_rules_2_and_4_off_the_close(cfg):
    g = by(preview(cfg, rec()))
    assert g[(2, 'armed')]['side'] == 'SELL' and g[(2, 'armed')]['level'] == pytest.approx(1.0935)
    assert (g[(2, 'armed')]['stop'], g[(2, 'armed')]['target']) == pytest.approx((1.0975, 1.0875))
    assert g[(4, 'armed')]['side'] == 'BUY' and g[(4, 'armed')]['level'] == pytest.approx(1.1055)
    assert (g[(4, 'armed')]['stop'], g[(4, 'armed')]['target']) == pytest.approx((1.1011, 1.1103))
    assert g[(5, 'gap_against')]['level'] == pytest.approx(1.1015)


def test_rule0_preview_shows_what_follows_the_target_and_the_stop(cfg):
    r = rec(report_date='2026-11-23', pair='POUND', close='1.3033', entry='1.3033', stop='1.3074', target='1.2985',
            entry_type='rule0')
    g = by(preview(cfg, r))
    assert g[(2, 'after_target')]['level'] == pytest.approx(1.2945)
    assert (g[(2, 'after_target')]['stop'], g[(2, 'after_target')]['target']) == pytest.approx((1.2985, 1.2885))
    assert (g[(3, 'after_stop')]['level'], g[(3, 'after_stop')]['stop']) == pytest.approx((1.3033, 1.3074))
    assert g[(2, 'gap_with')]['level'] == pytest.approx(1.2993)


def test_rule3_falls_back_to_38_44_on_a_short_distance(cfg):
    r = rec(report_date='2026-11-23', close='1.1000', entry='1.1000', stop='1.1010', target='1.0950',
            entry_type='rule0')
    g = by(preview(cfg, r))[(3, 'after_stop')]
    assert (g['stop'], g['target']) == pytest.approx((1.1038, 1.0956))


def test_no_rule2_on_a_friday_and_nothing_under_npr(cfg):
    fri = rec(report_date='2026-11-26')                         # Thursday's report -> Friday's session
    assert session('2026-11-26')['friday_close']
    assert not any(l['rule'] == 2 for l in preview(cfg, fri))
    assert preview(cfg, rec(direction='NPR')) == []


def test_live_state_after_the_guerilla_fills(cfg):
    s = session('2026-11-25')
    b = bars_path(s, np.linspace(1.0975, 1.1009, 30))         # rises to the guerilla entry and fills it
    lv, t = live_levels(cfg, rec(), b, s['open'] + pd.Timedelta(hours=2))
    g = by(lv)
    assert t == b.index[-1]
    assert set(g) == {(2, 'after_target'), (3, 'after_stop')}
    assert g[(2, 'after_target')]['level'] == pytest.approx(1.0928)
    assert g[(3, 'after_stop')]['level'] == pytest.approx(1.1009)


def test_live_state_after_a_rule4_reversal_shows_the_open_position(cfg):
    s = session('2026-11-25')
    b = bars_path(s, np.linspace(1.0975, 1.1056, 60))          # the guerilla at 1.1100 is never reached
    lv, _ = live_levels(cfg, rec(entry_type='guerilla', entry='1.1100', stop='1.1140', target='1.1060'), b,
                        s['open'] + pd.Timedelta(hours=2))
    g = by(lv)
    assert g[(4, 'open')]['side'] == 'BUY' and g[(4, 'open')]['level'] == pytest.approx(1.1055)


def test_before_the_open_or_without_bars_is_the_preview(cfg):
    s = session('2026-11-25')
    lv, t = live_levels(cfg, rec(), None, s['open'] + pd.Timedelta(hours=2))
    assert t is None and lv == preview(cfg, rec())


def test_npr_in_the_entry_allows_only_rules_2_and_4(cfg):
    lv = preview(cfg, rec(npr='true', entry_type='', entry='', stop='', target=''))
    assert {l['rule'] for l in lv} == {2, 4}


def test_preview_shows_the_rule4_gap_and_a_far_guerilla_blocks_rule2(cfg):
    r0 = by(preview(cfg, rec(entry_type='rule0', entry='1.0975', stop='1.1010', target='1.0900')))
    assert r0[(4, 'gap_against')]['side'] == 'BUY' and r0[(4, 'gap_against')]['level'] == pytest.approx(1.1055)
    g = by(preview(cfg, rec()))                    # off the close Rule 4 is armed at that level already
    assert (4, 'gap_against') not in g and g[(4, 'armed')]['level'] == pytest.approx(1.1055)
    far = by(preview(cfg, rec(entry='1.1030', stop='1.1065', target='1.0990')))   # 55 points from the close
    assert (2, 'armed') not in far and (4, 'armed') in far


def test_after_a_rule3_entry_a_stop_arms_rule2_not_rule3(cfg):
    s = session('2026-11-24')
    r = rec(report_date='2026-11-24', entry_type='rule0', entry='1.0975', stop='1.1010', target='1.0900')
    b = bars_path(s, np.r_[np.linspace(1.0975, 1.1012, 30), np.linspace(1.1012, 1.0975, 30)])
    g = by(live_levels(cfg, r, b, s['open'] + pd.Timedelta(hours=2))[0])
    assert g[(3, 'open')]['level'] == pytest.approx(1.0975)
    assert (3, 'after_stop') not in g
    assert g[(2, 'after_stop')]['side'] == 'SELL' and g[(2, 'after_stop')]['level'] == pytest.approx(1.0970)
