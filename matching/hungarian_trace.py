"""
Step-by-step trace of matching/hungarian_algorithm.py for the GUI and CLI demo.

`trace()` repeats hungarian() line by line (same variables, same order of
operations) and after every important line saves a snapshot of the state:
cost, u, v, col_of_row, row_of_col and, inside a phase, dist, prev, settled.
tests/test_hungarian_trace.py checks that the traced answer is exactly the
answer of hungarian(), so the demo shows what the real code does.
"""

import numpy as np

from matching.common import build_cost


def trace(similarity, threshold):
    """
    similarity: n x m similarity matrix, threshold: minimal similarity.

    Returns (steps, col_of_row). Each step is a dict:
      kind  - build | init | pick | relax | found | potentials | flip | decode
      title, text - short description; {R}, {D}, {R_OLD}, {CHAIN} are filled by describe()
      state - copies of the arrays at this moment
    """
    similarity = np.asarray(similarity, dtype=float)
    n, m = similarity.shape
    cost = build_cost(similarity, threshold)
    r_n, d_n = cost.shape

    u, v = np.zeros(r_n), np.zeros(d_n)
    col_of_row = np.full(r_n, -1)
    row_of_col = np.full(d_n, -1)
    steps = []

    def snap(kind, title, text, **extra):
        state = {
            "u": u.copy(),
            "v": v.copy(),
            "col_of_row": col_of_row.copy(),
            "row_of_col": row_of_col.copy(),
        }
        for key, value in extra.items():
            state[key] = value.copy() if isinstance(value, np.ndarray) else value
        steps.append({"kind": kind, "title": title, "text": text, "state": state})

    snap(
        "build",
        "Матриця вартостей",
        f"cost = 100 − схожість; нижче порогу {threshold:g}% - ∞; стовпці ∅ - «без донора» (100).",
    )

    for r in range(r_n):
        settled = np.full(d_n, False)
        dist = cost[r] - u[r] - v
        prev = np.full(d_n, r)
        snap(
            "init",
            "Фаза {PHASE}: додаємо {R}",
            "dist = cost[r] − u[r] − v.",
            r=r, dist=dist, prev=prev, settled=settled,
        )

        d = int(np.argmin(dist))
        if np.isinf(dist[d]):
            raise ValueError("No valid assignment exists")
        settled[d] = True
        r_old = int(row_of_col[d])
        snap(
            "pick",
            "Найближчий: {D}",
            "Вільний - ланцюжок знайдено." if r_old == -1 else "Зайнятий {R_OLD} - шукаємо далі.",
            r=r, dist=dist, prev=prev, settled=settled, d=d, r_old=r_old,
        )

        while r_old != -1:
            new_dist = dist[d] + cost[r_old] - u[r_old] - v
            better = ~settled & (new_dist < dist)
            dist[better] = new_dist[better]
            prev[better] = r_old
            snap(
                "relax",
                "Через {R_OLD}",
                f"Шлях через {{R_OLD}} коротший для {int(better.sum())} донор(ів).",
                r=r, dist=dist, prev=prev, settled=settled, d=d, r_old=r_old,
                better=better, new_dist=new_dist,
            )

            masked = np.where(settled, np.inf, dist)
            d = int(np.argmin(masked))
            if np.isinf(masked[d]):
                raise ValueError("No valid assignment exists")
            settled[d] = True
            r_old = int(row_of_col[d])
            snap(
                "pick",
                "Найближчий: {D}",
                "Вільний - ланцюжок знайдено." if r_old == -1 else "Зайнятий {R_OLD} - шукаємо далі.",
                r=r, dist=dist, prev=prev, settled=settled, d=d, r_old=r_old,
            )

        max_dist = dist[d]
        settled[d] = False
        snap(
            "found",
            f"Ціна ланцюжка: {max_dist:.4g}",
            "max_dist = dist[{D}].",
            r=r, dist=dist, prev=prev, settled=settled, d=d, max_dist=max_dist,
        )

        u[r] += max_dist
        v[settled] -= max_dist - dist[settled]
        u[row_of_col[settled]] += max_dist - dist[settled]
        snap(
            "potentials",
            "Оновлення u, v",
            "Зведені вартості пар лишаються 0.",
            r=r, dist=dist, prev=prev, settled=settled, d=d, max_dist=max_dist,
        )

        chain = []
        d_curr = d
        while d_curr != -1:
            r_curr = prev[d_curr]
            chain.append((int(r_curr), int(d_curr)))
            row_of_col[d_curr] = r_curr
            col_of_row[r_curr], d_curr = d_curr, col_of_row[r_curr]
        snap("flip", "Перевертаємо ланцюжок", "{CHAIN}.", r=r, prev=prev, chain=chain)

    pairs = [int(col) if col < m else None for col in col_of_row]
    total = sum(similarity[row, col] for row, col in enumerate(pairs) if col is not None)
    snap(
        "decode",
        "Результат",
        f"Пар: {sum(p is not None for p in pairs)} з {n}, сума схожості {total:g}.",
        pairs=np.array([-1 if p is None else p for p in pairs]),
    )
    return steps, col_of_row


def column_label(col, recipient_ids, donor_ids):
    "Cost matrix column: a donor id, or ∅<recipient> for the 'no donor' columns"
    m = len(donor_ids)
    return donor_ids[col] if col < m else f"∅{recipient_ids[col - m]}"


def describe(step, recipient_ids, donor_ids):
    "(title, text) of a step with real ids put in place of {R}, {D}, {R_OLD}, {CHAIN}"
    state = step["state"]
    phase = state.get("r")
    names = {"PHASE": str(phase + 1) if phase is not None else ""}
    if phase is not None:
        names["R"] = recipient_ids[phase]
    if state.get("d") is not None:
        names["D"] = column_label(state["d"], recipient_ids, donor_ids)
    if state.get("r_old") is not None and state["r_old"] >= 0:
        names["R_OLD"] = recipient_ids[state["r_old"]]
    if state.get("chain"):
        names["CHAIN"] = ", ".join(
            f"{recipient_ids[row]} → {column_label(col, recipient_ids, donor_ids)}"
            for row, col in reversed(state["chain"])
        )
    return step["title"].format(**names), step["text"].format(**names)
