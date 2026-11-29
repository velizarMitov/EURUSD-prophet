"""Today's contingency levels, Rules 2-5, for the chart (spec rts-signals/chart-display "Contingency levels").

DESCRIPTIVE ONLY. The levels are RTS's rule book applied to the latest spot report; they are never scored and
never counted in the forward cell (only the base trade is). Every number comes from rules.json, and the live
state comes from the same engine as the full-rules replay (replay.replay_session), so the chart and the replay
cannot disagree about what a rule says.

Before the session opens the levels are a preview built from the report alone. Once bars exist, the session so
far is replayed up to the last cached bar, and the levels armed at that bar are returned. The task runs hourly at
:20, so a level can lag the market by up to an hour; the chart says at what time the state was taken.

Each level is a dict: rule (2-5), side ('BUY'/'SELL'), level, stop, target (None when they depend on the open)
and cond, one of
  armed         the rule fires when the price touches `level`
  open          a rule-based position RTS's rules hold now (entry `level`, with its stop and target)
  after_target  Rule 2 if the open position reaches its target and then runs on to `level`
  after_stop    Rule 3 if the open position is stopped and the price comes back to `level`, or Rule 2 if it
                is stopped where Rule 3 is not available (or the stop is a gain) and the price runs on to `level`
  gap_against   Rule 5: an open beyond `level`, against the direction, voids the advice; Rule 4: an open
                beyond `level` reverses at the open (stop/target from the open)
  gap_with      Rule 2: an open beyond `level`, in the direction, enters at the open (stop/target from the open)
"""

from __future__ import annotations

import pandas as pd

from .replay import replay_session
from .rules import load_rules, session

CONDS = ('armed', 'open', 'after_target', 'after_stop', 'gap_against', 'gap_with')


def _side(x: int) -> str:
    return 'BUY' if x > 0 else 'SELL'


def _lv(rule, side, level, stop, target, cond) -> dict:
    return {'rule': rule, 'side': _side(side), 'level': float(level),
            'stop': None if stop is None else float(stop), 'target': None if target is None else float(target),
            'cond': cond}


def _r3_levels(side, e, sp, tg, pip, r3) -> tuple:
    ds, dt = side * (e - sp) / pip, side * (tg - e) / pip
    if ds <= r3['min_distance_points'] or dt <= r3['min_distance_points']:
        return e - side * r3['fallback_stop_points'] * pip, e + side * r3['fallback_target_points'] * pip
    return sp, tg


def from_state(pos, st: dict, d: int, pip: float, rules: dict, friday: bool, npr_entry: bool) -> list:
    """The levels armed for a replay state (a position or none, anchors, the last loss)."""
    r2, r3, r4 = rules['rule2'], rules['rule3'], rules['rule4']
    r3_after = (0, 1, 3) if r3.get('consecutive', True) else (0, 1)
    no2 = friday and not r2['friday_spot']
    out = []

    def r2_at(base, cond):
        lv = base + sd * r2['trigger_points'] * pip
        out.append(_lv(2, sd, lv, lv - sd * r2['stop_points'] * pip, lv + sd * r2['target_points'] * pip, cond))

    if pos is not None:
        sd = pos['side']
        if pos['rule'] >= 2:
            out.append(_lv(pos['rule'], sd, pos['entry'], pos['stop'], pos['target'], 'open'))
        if not no2:
            r2_at(pos['target'], 'after_target')
        stop_gain = sd * (pos['stop'] - pos['entry']) > 0
        if not stop_gain and pos['rule'] in r3_after and not npr_entry and st['losses'] + 1 < r3['max_losses_spot']:
            e, sp, tg = pos['orig']
            sp, tg = _r3_levels(sd, e, sp, tg, pip, r3)
            out.append(_lv(3, sd, e, sp, tg, 'after_stop'))
        elif not no2:                                       # no Rule 3 after this stop: Rule 2 off the stop exit
            r2_at(pos['stop'], 'after_stop')
        return out
    if st.get('r5_level') is not None:
        lv = st['r5_level']
        out.append(_lv(5, -d, lv, lv + d * r4['stop_points'] * pip, lv - d * r4['target_points'] * pip, 'armed'))
    if st.get('last_loss') is not None:
        L = st['last_loss']
        e, sp, tg = L['orig']
        sp, tg = _r3_levels(L['side'], e, sp, tg, pip, r3)
        out.append(_lv(3, L['side'], e, sp, tg, 'armed'))
    if st.get('anchor2') is not None and not no2:
        lv = st['anchor2'] + d * r2['trigger_points'] * pip
        out.append(_lv(2, d, lv, lv - d * r2['stop_points'] * pip, lv + d * r2['target_points'] * pip, 'armed'))
    if st.get('anchor4') is not None:
        lv = st['anchor4'] - d * r4['trigger_points'] * pip
        out.append(_lv(4, -d, lv, lv + d * r4['stop_points'] * pip, lv - d * r4['target_points'] * pip, 'armed'))
    return out


def preview(cfg: dict, rec: dict, rules: dict | None = None) -> list:
    """Before the open: the levels the report alone implies."""
    rules = rules or load_rules()
    if rec['direction'] == 'NPR':
        return []
    pip = cfg['pairs'][rec['pair']]['pip']
    s = session(rec['report_date'], rules)
    friday = s['rule2_off_from'] is not None and s['open'] >= s['rule2_off_from']   # Rule 2 off at the open
    r2, r5 = rules['rule2'], rules['rule5']
    no2 = friday and not r2['friday_spot']
    d = 1 if rec['direction'] == 'BUY' else -1
    close = float(rec['close'])
    npr_entry = str(rec.get('npr')).lower() in ('true', '1')
    out = [] if npr_entry else [_lv(5, -d, close - d * r5['gap_points'] * pip, None, None, 'gap_against')]
    if npr_entry or rec.get('entry_type') != 'rule0':          # Rule 4 is armed off the close at the same level
        far = not npr_entry and abs(float(rec['entry']) - close) / pip > rules['rule1']['precedence_over_rule2_points']
        st = {'anchor2': None if far else close, 'anchor4': close, 'losses': 0}
        return out + from_state(None, st, d, pip, rules, friday, npr_entry)
    out.append(_lv(4, -d, close - d * rules['rule4']['gap_opposite_points'] * pip, None, None, 'gap_against'))
    if not no2:
        out.append(_lv(2, d, close + d * r2['gap_same_direction_points'] * pip, None, None, 'gap_with'))
    e0, s0, g0 = (float(rec[k]) for k in ('entry', 'stop', 'target'))
    pos = {'side': d, 'entry': e0, 'stop': s0, 'target': g0, 'rule': 0, 'orig': (e0, s0, g0)}
    return out + from_state(pos, {'losses': 0}, d, pip, rules, friday, npr_entry)


def live_levels(cfg: dict, rec: dict, bars: pd.DataFrame | None, now: pd.Timestamp,
                rules: dict | None = None) -> tuple:
    """(levels, state_time): the preview before the open or without bars, else the replayed state at the last
    bar before `now`. state_time is that bar's label, or None for a preview."""
    rules = rules or load_rules()
    if rec['direction'] == 'NPR':
        return [], None
    s = session(rec['report_date'], rules)
    if bars is None or now < s['open']:
        return preview(cfg, rec, rules), None
    w = bars[(bars.index >= s['open']) & (bars.index < min(now, s['end']))]
    if not len(w):
        return preview(cfg, rec, rules), None
    so: dict = {}
    replay_session(cfg, rec, w, rules, check=False, state_out=so)
    if not so:
        return preview(cfg, rec, rules), None
    return from_state(so['pos'], so['st'], so['d'], so['pip'], rules, so['friday'], so['npr_entry']), w.index[-1]
