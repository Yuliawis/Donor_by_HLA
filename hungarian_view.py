"""
HTML view of one step of matching/hungarian_trace.py for the Streamlit app:
the cost table with potentials u, v and the arrays of the code
(dist, prev, settled, row_of_col, col_of_row).
"""

import html

import numpy as np

from matching.hungarian_trace import column_label, describe

CSS = """
<style>
.hv{font-family:'Segoe UI',system-ui,sans-serif;color:#191919;background:#fff;border-radius:14px;
    padding:18px 20px 20px;border:1px solid #e5e7eb;box-shadow:0 1px 2px rgba(0,0,0,.04)}
.hv-head{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:4px}
.hv-chip{font-size:12px;font-weight:600;letter-spacing:.02em;padding:2px 9px;border-radius:999px;
    background:#eef4fd;color:#1d5fb0}
.hv-title{font-size:19px;font-weight:650}
.hv-text{color:#444;font-size:14.5px;line-height:1.5;margin:4px 0 14px;max-width:1100px}
.hv-left{overflow-x:auto}
.hv-cap{font-size:12px;font-weight:600;color:#666;text-transform:uppercase;letter-spacing:.06em;margin:0 0 6px}
table.hv-t{border-collapse:separate;border-spacing:2px;font-variant-numeric:tabular-nums;margin-bottom:12px}
.hv-t th{font-size:12.5px;font-weight:600;color:#555;padding:3px 6px;text-align:center;white-space:nowrap}
.hv-t th.rl{text-align:right;color:#191919}
.hv-t th.dummy{color:#9a9a9a;font-style:italic;font-weight:500}
.hv-t th.dcol{color:#c2410c}
.hv-t th.rcur{color:#1d5fb0}
.hv-t td{min-width:34px;height:38px;text-align:center;border-radius:8px;background:#f6f7f9;
    font-size:14px;position:relative;padding:2px 3px}
.hv-t td small{display:block;font-size:10.5px;color:#8a8a8a;line-height:1}
.hv-t td small.tight{color:#15803d;font-weight:700}
.hv-t td.inf{color:#b8b8b8;background:#fafafa}
.hv-t td.dummy{background:#f3f3f3}
.hv-t tr.rcur td{background:#e6f0fc}
.hv-t td.better{background:#fff1a8 !important}
.hv-t td.asg{background:#c9f0d6 !important;color:#14532d;font-weight:700;box-shadow:inset 0 0 0 2px #15803d}
.hv-t td.chain{box-shadow:inset 0 0 0 3px #f47230 !important}
.hv-t td.dcell{box-shadow:inset 0 0 0 2px #f47230}
.hv-t td.pot{background:#fbfbfc;font-size:13.5px;color:#333;min-width:40px}
.hv-t td.arr{background:#fbfbfc;font-size:13.5px;height:30px}
.hv-t td.arr.on{background:#ffe7d6;color:#9a3412;font-weight:700}
.hv-t td.arr.fin{background:#f47230;color:#fff;font-weight:700}
.hv-t td.chg{background:#fff1a8 !important;font-weight:700}
.hv-t td.muted{color:#b8b8b8}
.hv-t tr.sep td{height:6px;background:none}
.hv-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:#555;margin-top:2px}
.hv-legend span{display:inline-flex;align-items:center;gap:6px}
.hv-legend i{display:inline-block;width:14px;height:14px;border-radius:4px}
.hv-vals{font-size:13px;color:#444;margin:-4px 0 10px}
.hv-vals code{background:#f1f3f6;border-radius:5px;padding:1px 6px;font-size:12.5px}
</style>
"""

def _num(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if np.isinf(value):
        return "∞"
    value = float(value)
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}"


def _changed(state, before, key, index):
    if before is None or key not in state or key not in before:
        return False
    old, new = before[key][index], state[key][index]
    if isinstance(new, (bool, np.bool_)):
        return bool(old) != bool(new)
    if np.isinf(old) and np.isinf(new):
        return False
    return abs(float(old) - float(new)) > 1e-9


def _similarity_table(similarity, recipient_ids, donor_ids, threshold, pairs=None):
    rows = ['<table class="hv-t"><tr><th></th>']
    rows += [f"<th>{html.escape(d)}</th>" for d in donor_ids]
    rows.append("</tr>")
    for i, rid in enumerate(recipient_ids):
        rows.append(f'<tr><th class="rl">{html.escape(rid)}</th>')
        for j in range(len(donor_ids)):
            value = similarity[i, j]
            cls = []
            if pairs is not None and pairs[i] == j:
                cls.append("asg")
            elif value < threshold:
                cls.append("inf")
            text = "✗" if value < 0 else _num(value)
            rows.append(f'<td class="{" ".join(cls)}">{text}</td>')
        rows.append("</tr>")
    rows.append("</table>")
    return "".join(rows)


def _cost_table(cost, state, before, recipient_ids, donor_ids, kind):
    n, width = cost.shape
    m = width - n
    u, v = state["u"], state["v"]
    r = state.get("r")
    d = state.get("d")
    r_old = state.get("r_old")
    better = state.get("better")
    chain = set(map(tuple, state.get("chain", [])))
    col_of_row = state["col_of_row"]
    labels = list(donor_ids) + [f"∅{recipient_ids[i]}" for i in range(n)]

    head = ['<tr><th></th><th>u</th>']
    for j, label in enumerate(labels):
        cls = "dummy" if j >= m else ""
        if d is not None and j == d and kind in ("pick", "relax", "found"):
            cls += " dcol"
        head.append(f'<th class="{cls}">{html.escape(label)}</th>')
    head.append("<th>col_of_row</th></tr>")

    v_row = ['<tr><th class="rl">v</th><td class="muted pot"></td>']
    for j in range(width):
        chg = " chg" if _changed(state, before, "v", j) else ""
        v_row.append(f'<td class="pot{chg}">{_num(v[j])}</td>')
    v_row.append("<td class='muted pot'></td></tr>")

    body = []
    for i in range(n):
        row_cls = "rcur" if i == r and kind not in ("flip",) else ""
        th_cls = "rl rcur" if i == r else "rl"
        chg_u = " chg" if _changed(state, before, "u", i) else ""
        cells = [f'<tr class="{row_cls}"><th class="{th_cls}">{html.escape(recipient_ids[i])}</th>',
                 f'<td class="pot{chg_u}">{_num(u[i])}</td>']
        for j in range(width):
            value = cost[i, j]
            cls = []
            if j >= m:
                cls.append("dummy")
            if np.isinf(value):
                cls.append("inf")
                inner = "∞"
            else:
                reduced = value - u[i] - v[j]
                tight = abs(reduced) < 1e-9
                inner = (f"{_num(value)}<small class='{'tight' if tight else ''}'>"
                         f"{_num(reduced)}</small>")
            if col_of_row[i] == j:
                cls.append("asg")
            if better is not None and r_old is not None and i == r_old and better[j]:
                cls.append("better")
            if (i, j) in chain:
                cls.append("chain")
            if d is not None and kind in ("pick", "found") and i == r and j == d:
                cls.append("dcell")
            cells.append(f'<td class="{" ".join(cls)}">{inner}</td>')
        target = col_of_row[i]
        target_text = "—" if target == -1 else labels[target]
        chg = " chg" if _changed(state, before, "col_of_row", i) else ""
        cells.append(f'<td class="arr{chg}">{html.escape(target_text)}</td></tr>')
        body.append("".join(cells))

    arrays = ['<tr class="sep"><td colspan="99"></td></tr>']

    def array_row(name, values, fmt, on=None, fin=None, key=None):
        out = [f'<tr><th class="rl">{name}</th><td class="muted pot"></td>']
        for j in range(width):
            cls = ["arr"]
            if on is not None and on[j]:
                cls.append("on")
            if fin is not None and j == fin:
                cls.append("fin")
            if key and _changed(state, before, key, j):
                cls.append("chg")
            out.append(f'<td class="{" ".join(cls)}">{fmt(values[j], j)}</td>')
        out.append("<td></td></tr>")
        arrays.append("".join(out))

    settled = state.get("settled")
    fin = d if kind == "found" or kind == "potentials" else None
    if "dist" in state:
        same_phase = before is not None and before.get("r") == r and "dist" in before
        array_row("dist", state["dist"], lambda x, j: _num(x), on=settled, fin=fin,
                  key="dist" if same_phase else None)
    if "new_dist" in state:
        array_row("new_dist", state["new_dist"], lambda x, j: _num(x), on=better)
    if "prev" in state:
        same_phase = before is not None and before.get("r") == r and "prev" in before
        array_row("prev", state["prev"], lambda x, j: html.escape(recipient_ids[int(x)]),
                  key="prev" if same_phase else None)
    if settled is not None:
        array_row("settled", settled, lambda x, j: "●" if x else "·", on=settled, fin=fin)
    array_row("row_of_col", state["row_of_col"],
              lambda x, j: "—" if x == -1 else html.escape(recipient_ids[int(x)]),
              key="row_of_col")

    return ('<table class="hv-t">' + "".join(head) + "".join(v_row) + "".join(body)
            + "".join(arrays) + "</table>")


LEGEND = (
    '<div class="hv-legend">'
    '<span><i style="background:#e6f0fc"></i>поточний рядок r</span>'
    '<span><i style="background:#c9f0d6;box-shadow:inset 0 0 0 2px #15803d"></i>пара (col_of_row)</span>'
    '<span><i style="background:#ffe7d6"></i>settled - відвіданий донор</span>'
    '<span><i style="background:#f47230"></i>вільний фініш</span>'
    '<span><i style="background:#fff1a8"></i>змінилося на цьому кроці</span>'
    '<span><i style="box-shadow:inset 0 0 0 3px #f47230"></i>ланцюжок</span>'
    "</div>"
)


def step_html(steps, index, similarity, threshold, recipient_ids, donor_ids, cost):
    "Whole card for steps[index]"
    step = steps[index]
    state = step["state"]
    before = steps[index - 1]["state"] if index > 0 else None
    kind = step["kind"]
    phase = state.get("r")
    chip = f"фаза {phase + 1} з {len(recipient_ids)}" if phase is not None else (
        "підготовка" if kind == "build" else "відповідь")

    left = []
    if kind in ("build", "decode"):
        pairs = state.get("pairs") if kind == "decode" else None
        left.append('<div class="hv-cap">similarity, %</div>')
        left.append(_similarity_table(similarity, recipient_ids, donor_ids, threshold, pairs))
    if kind != "decode":
        left.append('<div class="hv-cap">cost (мале число - cost − u − v)</div>')
    else:
        left.append('<div class="hv-cap">cost після всіх фаз</div>')
    vals = []
    if "max_dist" in state:
        vals.append(f"<code>max_dist = {_num(state['max_dist'])}</code>")
    if state.get("r_old") is not None and kind in ("pick", "relax"):
        r_old = state["r_old"]
        vals.append(f"<code>r_old = {'-1 (вільний)' if r_old == -1 else recipient_ids[r_old]}</code>")
    if state.get("d") is not None and kind in ("pick", "relax", "found"):
        vals.append(f"<code>d = {column_label(state['d'], recipient_ids, donor_ids)}</code>")
    if vals:
        left.append(f'<div class="hv-vals">{" ".join(vals)}</div>')
    left.append(_cost_table(cost, state, before, recipient_ids, donor_ids, kind))
    left.append(LEGEND)

    title, text = describe(step, recipient_ids, donor_ids)
    return (
        CSS
        + '<div class="hv">'
        + f'<div class="hv-head"><span class="hv-chip">крок {index + 1} / {len(steps)} · {chip}</span>'
        + f'<span class="hv-title">{html.escape(title)}</span></div>'
        + f'<div class="hv-text">{html.escape(text)}</div>'
        + f'<div class="hv-left">{"".join(left)}</div>'
        + "</div>"
    )
