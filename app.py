"""
HLA donor matching for recipients Team project;
Streamlit interface

File includes mainly streamlit methods for web interface itself
Algorthims imports and othet funcs are located in backend.py
"""

import time

import numpy as np
import pandas as pd
import streamlit as st

import backend
from backend import METHODS, total
from data_prep.generator import FrequencyError
from matching.common import build_cost, get_random_similarity_matrix
from matching.hungarian_trace import trace as hungarian_trace
import hungarian_view

st.set_page_config(page_title="HLA-підбір донорів", page_icon="🧬", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2rem;} [data-testid='stMetricValue']{font-size:1.6rem;}</style>",
    unsafe_allow_html=True,
)

TOLERANCE = backend.TOLERANCE
MAX_CELLS = 250_000
HEATMAP_WINDOW = 120


# ---------------------------------------------------------------- side panel + title
recipients = donors = None
data_signature = None
missing_rate = 0.0
presets = backend.available_presets()
sources = (
    ["Згенерувати"] + (["Готові набори"] if presets else []) + ["Завантажити файл"]
)
with st.sidebar:
    st.title("🧬 HLA-підбір")
    data_source = st.radio("Джерело даних", sources)
    if data_source == "Згенерувати":
        n_recipients_input = st.slider("Реципієнтів (N)", 1, 200, 12)
        n_donors_input = st.slider("Донорів (M)", 1, 300, 15)
        seed = st.number_input("Seed", 0, 100000, 42)
        missing_rate = st.slider("Ймовірність відсутнього локуса", 0.0, 0.5, 0.0, 0.05)
        st.button(
            "Згенерувати наново",
            on_click=lambda: st.session_state.update(
                gen=st.session_state.get("gen", 0) + 1
            ),
        )
        gen_no = st.session_state.get("gen", 0)
        try:
            recipients, donors = backend.generate_data(
                n_recipients_input,
                n_donors_input,
                int(seed) + gen_no * 7919,
                missing_rate,
            )
            data_signature = (
                "gen",
                n_recipients_input,
                n_donors_input,
                int(seed),
                gen_no,
                missing_rate,
            )
        except FrequencyError as error:
            st.error(f"Таблиці частот: {error}")
    elif data_source == "Готові набори":
        preset_name = st.selectbox(
            "Набір",
            list(presets),
            format_func=lambda preset_key: f"{preset_key} ({presets[preset_key][0]} реципієнтів × "
            f"{presets[preset_key][1]} донорів)",
        )
        try:
            recipients, donors = backend.preset_data(preset_name)
            data_signature = ("preset", preset_name)
        except (ValueError, OSError) as error:
            st.error(f"Набір {preset_name}:\n\n{error}")
    else:
        st.caption(
            'JSON-список людей: {"id": "R1", "blood_type": "A", "hla": {"A": [...], '
            "...}}. Реципієнти мають id на R, донори на D. Відсутній локус - просто "
            "немає ключа; гомозигота - дві однакові алелі."
        )
        uploaded_file = st.file_uploader("Люди (JSON)", type="json", key="up_people")
        example = backend.DATASETS_FOLDER / "small.json"
        if example.exists():
            st.download_button(
                "Приклад: small.json",
                example.read_bytes(),
                "people_example.json",
                "application/json",
            )
        if uploaded_file is not None:
            try:
                recipients, donors = backend.people_from_bytes(uploaded_file.getvalue())
                data_signature = ("file", uploaded_file.name, uploaded_file.size)
            except ValueError as error:
                st.error(f"{uploaded_file.name}:\n\n{error}")

    if (
        recipients is not None
        and data_source != "Згенерувати"
        and len(recipients) * len(donors) > MAX_CELLS
    ):
        shrink_factor = (MAX_CELLS / (len(recipients) * len(donors))) ** 0.5
        st.warning(
            f"Набір {len(recipients)}×{len(donors)} завеликий для інтерфейсу. "
            "Оберіть підмножину (перші N і M людей)."
        )
        n_recipients_used = st.slider(
            "Реципієнтів у вибірці",
            1,
            len(recipients),
            max(1, int(len(recipients) * shrink_factor)),
            key=f"nuse_{data_signature}",
        )
        n_donors_used = st.slider(
            "Донорів у вибірці",
            1,
            len(donors),
            max(1, int(len(donors) * shrink_factor)),
            key=f"muse_{data_signature}",
        )
        recipients, donors = recipients[:n_recipients_used], donors[:n_donors_used]
        data_signature = data_signature + (n_recipients_used, n_donors_used)
    if recipients is not None:
        st.download_button(
            "⬇ Поточні дані (JSON)",
            backend.people_to_json(recipients + donors),
            "people.json",
            "application/json",
        )
    st.divider()
    method = st.selectbox("Метод", list(METHODS), format_func=METHODS.get)
    # 50% = половина балів (12 з 24); 60% не лягає на шкалу з кроком 100/24 і фактично означало 62.5%
    threshold = st.slider("Мінімальний поріг схожості, %", 0, 100, 50)
    check_blood = st.checkbox(
        "Враховувати групу крові",
        value=True,
        help="Несумісна пара отримує схожість -1 і ніколи не обирається. Невідома група крові не перевіряється.",
    )
    st.caption("Ваги локусів (DRB1 > B > A)")
    weight_col_a, weight_col_b, weight_col_drb1 = st.columns(3)
    weight_a = weight_col_a.number_input("A", 0.0, 10.0, 1.0, 0.5)
    weight_b = weight_col_b.number_input("B", 0.0, 10.0, 2.0, 0.5)
    weight_drb1 = weight_col_drb1.number_input("DR", 0.0, 10.0, 3.0, 0.5)
    if not weight_drb1 > weight_b > weight_a:
        st.caption("Ваги не відповідають порядку DR > B > A.")
    murty_k = st.slider("k для алгоритму Мерті (кількість розподілів)", 1, 20, 5)
    n_backups = st.slider("Резервних донорів на реципієнта", 0, 5, 3)

st.title("Підбір донорів за HLA-алелями")

if recipients is None or donors is None:
    st.info(
        "Завантажте файл у бічній панелі, оберіть готовий набір або згенеруйте дані."
    )
    st.stop()

n_recipients, n_donors = len(recipients), len(donors)
if n_recipients * n_donors > MAX_CELLS:
    st.error(
        f"Матриця {n_recipients}×{n_donors} завелика для інтерфейсу (ліміт {MAX_CELLS:,} клітинок)."
    )
    st.stop()
if n_recipients > n_donors:
    st.warning(
        f"Реципієнтів ({n_recipients}) більше, ніж донорів ({n_donors}): щонайменше {n_recipients - n_donors} "
        "реципієнтів лишаться без донора."
    )

if st.session_state.get("sig") != data_signature:
    st.session_state["sig"] = data_signature
    st.session_state.pop("removed_sel", None)
    st.session_state["extra"] = []

weights = {"A": float(weight_a), "B": float(weight_b), "DRB1": float(weight_drb1)}
similarity = backend.sim_matrix(recipients, donors, weights, check_blood)
hla_similarity = (
    backend.sim_matrix(recipients, donors, weights, False)
    if (similarity < 0).any()
    else similarity
)
blood = backend.blood_context(recipients, donors, similarity, hla_similarity)
try:
    pairs, elapsed = backend.solve_pairs(similarity, method, threshold)
except Exception as error:
    st.error(f"Метод «{METHODS[method]}» не зміг побудувати розподіл: {error}")
    st.stop()
donor_of_recipient = dict(pairs)
recipient_of_donor = {
    donor_index: recipient_index for recipient_index, donor_index in pairs
}
recipient_ids, donor_ids = [person["id"] for person in recipients], [
    person["id"] for person in donors
]

counts_col, pairs_col, total_col, average_col, time_col = st.columns(5)
counts_col.metric("Реципієнтів / донорів", f"{n_recipients} / {n_donors}")
pairs_col.metric(f"Пар із схожістю ≥ {threshold}%", f"{len(pairs)} з {n_recipients}")
total_col.metric("Сума схожості", f"{total(similarity, pairs):.0f}")
average_col.metric(
    "Середня схожість",
    f"{total(similarity, pairs) / len(pairs):.1f}%" if pairs else "—",
)
time_col.metric(f"Час ({METHODS[method]})", f"{elapsed * 1000:.2f} мс")

if check_blood:
    st.caption(
        f"Група крові: несумісних пар {(similarity < 0).sum():,} з {similarity.size:,} "
        f"({100 * (similarity < 0).mean():.0f}%), вони позначені {backend.FORBIDDEN}. "
    )

tabs = st.tabs(
    [
        "Результати",
        "Теплова карта",
        "Пояснення пари",
        "Без донора",
        "Альтернативи (Мерті)",
        "Порівняння методів",
        "Сценарії",
        "Анімація угорського",
        "Дані",
    ]
)

# ---------------------------------------------------------------- 1. Result tab
with tabs[0]:
    if n_backups > 0:
        backups_by_recipient = backend.murty_backups(
            similarity, murty_k, threshold, n_backups + 1
        )
    else:
        backups_by_recipient = [[] for _ in range(n_recipients)]
    results_df = backend.results_table(
        similarity, recipients, donors, pairs, backups_by_recipient, n_backups
    )
    if results_df.empty:
        st.warning("Жодна пара не пройшла поріг. Зменште поріг у бічній панелі.")
    else:
        st.dataframe(
            results_df,
            hide_index=True,
            column_config={
                "Схожість, %": st.column_config.ProgressColumn(
                    "Схожість, %", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
        st.download_button(
            "Завантажити CSV",
            results_df.to_csv(index=False).encode("utf-8-sig"),
            "hla_results.csv",
            "text/csv",
        )

    if pairs and len(pairs) < n_recipients:
        st.info(
            f"{n_recipients - len(pairs)} реципієнт(ів) без донора: причини - у вкладці «Без донора»."
        )

# ---------------------------------------------------------------- 2. Heatmap tab
with tabs[1]:
    window_row_start = window_col_start = 0
    if n_recipients > HEATMAP_WINDOW or n_donors > HEATMAP_WINDOW:
        st.info(
            f"Матриця велика ({n_recipients}×{n_donors}); показано вікно до {HEATMAP_WINDOW}×{HEATMAP_WINDOW}."
        )
        row_slider_col, col_slider_col = st.columns(2)
        if n_recipients > HEATMAP_WINDOW:
            window_row_start = row_slider_col.slider(
                "Перший рядок вікна", 0, n_recipients - HEATMAP_WINDOW, 0
            )
        if n_donors > HEATMAP_WINDOW:
            window_col_start = col_slider_col.slider(
                "Перший стовпець вікна", 0, n_donors - HEATMAP_WINDOW, 0
            )
    window_row_end, window_col_end = min(
        window_row_start + HEATMAP_WINDOW, n_recipients
    ), min(window_col_start + HEATMAP_WINDOW, n_donors)
    window = similarity[
        window_row_start:window_row_end, window_col_start:window_col_end
    ]
    win_pairs = [
        (recipient_index - window_row_start, donor_index - window_col_start)
        for recipient_index, donor_index in pairs
        if window_row_start <= recipient_index < window_row_end
        and window_col_start <= donor_index < window_col_end
    ]
    y_labels = [
        (
            f"{recipient_ids[recipient_index]} ⚠"
            if recipient_index not in donor_of_recipient
            else recipient_ids[recipient_index]
        )
        for recipient_index in range(window_row_start, window_row_end)
    ]
    show_numbers = st.checkbox("Показувати числа в клітинках", value=window.size <= 400)
    st.plotly_chart(
        backend.heatmap_figure(
            window,
            y_labels,
            donor_ids[window_col_start:window_col_end],
            win_pairs,
            show_numbers,
        )
    )
    st.caption(
        "Червоні рамки - обрані пари. Колір - схожість у відсотках. "
        "Сірі клітинки ✗ - несумісні групи крові. "
        "⚠ біля реципієнта - донора не знайдено."
    )

# ---------------------------------------------------------------- 3. explanation tab
with tabs[2]:
    explained_recipient_index = st.selectbox(
        "Реципієнт",
        list(range(n_recipients)),
        format_func=lambda index: f"{recipient_ids[index]} (кров {backend.blood_label(recipients[index])})",
    )
    default_donor_index = int(
        donor_of_recipient.get(
            explained_recipient_index,
            int(np.argmax(similarity[explained_recipient_index])),
        )
    )
    explained_donor_index = st.selectbox(
        "Донор",
        list(range(n_donors)),
        index=default_donor_index,
        format_func=lambda index: (
            f"{donor_ids[index]} (кров {backend.blood_label(donors[index])}) - "
            + (
                f"{similarity[explained_recipient_index, index]:.1f}%"
                if similarity[explained_recipient_index, index] >= 0
                else "✗ несумісна кров"
            )
        ),
    )
    similarity_col, hla_similarity_col = st.columns(2)
    similarity_col.metric(
        "Схожість пари",
        (
            f"{similarity[explained_recipient_index, explained_donor_index]:.1f}%"
            if similarity[explained_recipient_index, explained_donor_index] >= 0
            else f"{backend.FORBIDDEN} (кров)"
        ),
    )
    hla_similarity_col.metric(
        "HLA-схожість без урахування крові",
        f"{hla_similarity[explained_recipient_index, explained_donor_index]:.1f}%",
    )
    if similarity[explained_recipient_index, explained_donor_index] < 0:
        st.error(
            f"Донор групи {backend.blood_label(donors[explained_donor_index])} не може віддати орган реципієнту "
            f"групи {backend.blood_label(recipients[explained_recipient_index])}: пара отримує {backend.FORBIDDEN} і "
            "ніколи не обирається."
        )
    elif check_blood:
        st.success(
            f"Групи крові сумісні: {backend.blood_label(donors[explained_donor_index])} → {backend.blood_label(recipients[explained_recipient_index])}"
            + (
                " (одну з груп не вказано, перевірку пропущено)"
                if not (
                    recipients[explained_recipient_index].get("blood_type")
                    and donors[explained_donor_index].get("blood_type")
                )
                else ""
            )
            + "."
        )
    st.dataframe(
        pd.DataFrame(
            backend.breakdown(
                recipients[explained_recipient_index],
                donors[explained_donor_index],
                weights,
            )
        ),
        hide_index=True,
    )
    st.caption(
        "Бали за алель: ✓✓ = 2 (збіг двох полів), ✓ = 1 (збіг групи), ✗ = 0. "
        "Для кожного локуса береться краще з двох зіставлень (пряме або навхрест). "
        "Відсутній локус дає 0 балів."
    )
    st.markdown("**Чому саме цей донор?**")
    level, text = backend.explain_pair(
        explained_recipient_index,
        explained_donor_index,
        similarity,
        threshold,
        pairs,
        method,
        recipient_ids,
        donor_ids,
        blood,
    )
    {"success": st.success, "info": st.info, "warning": st.warning}[level](text)

# -------------------------------------- 4. tab that displays recepients with lack of donor
with tabs[3]:
    unmatched = [
        recipient_index
        for recipient_index in range(n_recipients)
        if recipient_index not in donor_of_recipient
    ]
    if not unmatched:
        st.success("Усі реципієнти отримали донорів.")
    else:
        reasons = {
            recipient_index: backend.unmatched_reason(
                recipient_index,
                similarity,
                threshold,
                recipient_of_donor,
                recipient_ids,
                donor_ids,
                blood,
            )
            for recipient_index in unmatched
        }
        kind_names = {
            "blood": "несумісна кров",
            "threshold": "нижче порогу",
            "taken": "донори зайняті",
            "inconsistent": "збій методу",
            "no_donors": "немає донорів",
        }
        kind_counts = pd.Series(
            [reason["kind"] for reason in reasons.values()]
        ).value_counts()
        metric_cols = st.columns(max(len(kind_counts), 1))
        for metric_col, (kind, count) in zip(metric_cols, kind_counts.items()):
            metric_col.metric(kind_names[kind].capitalize(), int(count))
        rows = []
        for recipient_index in unmatched:
            reason = reasons[recipient_index]
            best_index = reason["best"]
            best_hla_index, best_hla_score, blocked = backend.best_by_hla(
                recipient_index, similarity, blood
            )
            rows.append(
                {
                    "Реципієнт": recipient_ids[recipient_index],
                    "Кров": backend.blood_label(recipients[recipient_index]),
                    "HLA (A·B·DR)": backend.short_hla(recipients[recipient_index]),
                    "Найкращий донор": (
                        donor_ids[best_index] if best_index is not None else "—"
                    ),
                    "Найкраща схожість, %": (
                        round(float(similarity[recipient_index, best_index]), 1)
                        if best_index is not None
                        else None
                    ),
                    "Найкращий за HLA без урахування крові": (
                        f"{donor_ids[best_hla_index]} ({best_hla_score:.1f}%, кров ✗)"
                        if blocked
                        else "—"
                    ),
                    "Тип причини": kind_names[reason["kind"]],
                    "Причина": reason["short"],
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        selected_recipient = st.selectbox(
            "Детальне пояснення для реципієнта",
            unmatched,
            format_func=lambda recipient_index: recipient_ids[recipient_index],
        )
        for line in backend.unmatched_details(
            selected_recipient,
            similarity,
            threshold,
            pairs,
            method,
            recipient_ids,
            donor_ids,
            blood,
        ):
            st.markdown(line)

# ---------------------------------------------------------------- 5. Murty tab
with tabs[4]:
    murty_distributions = backend.murty_k_best(similarity, murty_k, threshold)
    st.write(
        f"Запитано k = {murty_k} найкращих розподілів, модуль Мерті повернув {len(murty_distributions)}."
    )
    if len(murty_distributions) < murty_k:
        st.info("Розподілів менше, ніж запитано")
    best_total = murty_distributions[0]["total"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "№": number + 1,
                    "Сума схожості": round(distribution["total"], 1),
                    "Пар": distribution["n_matched"],
                    "Δ до найкращого": round(distribution["total"] - best_total, 1),
                }
                for number, distribution in enumerate(murty_distributions)
            ]
        ),
        hide_index=True,
    )
    opt_pairs, _ = backend.solve_pairs(similarity, "hungarian", threshold)
    if abs(best_total - total(similarity, opt_pairs)) > TOLERANCE:
        st.warning(
            "Перший розподіл Мерті не збігається з оптимумом угорського алгоритму."
        )
    if any(
        murty_distributions[position]["total"]
        < murty_distributions[position + 1]["total"] - TOLERANCE
        for position in range(len(murty_distributions) - 1)
    ):
        st.warning("Розподіли Мерті не впорядковані від кращого до гіршого.")
    if len(murty_distributions) > 1:
        chosen_distribution = st.selectbox(
            "Показати відмінності розподілу №",
            list(range(2, len(murty_distributions) + 1)),
        )
        base_assignment, alternative_assignment = (
            murty_distributions[0]["pairs"],
            murty_distributions[chosen_distribution - 1]["pairs"],
        )
        difference_rows = [
            {
                "Реципієнт": recipient_ids[recipient_index],
                "У розподілі №1": (
                    donor_ids[base_assignment[recipient_index]]
                    if base_assignment[recipient_index] is not None
                    else "—"
                ),
                f"У розподілі №{chosen_distribution}": (
                    donor_ids[alternative_assignment[recipient_index]]
                    if alternative_assignment[recipient_index] is not None
                    else "—"
                ),
            }
            for recipient_index in range(n_recipients)
            if base_assignment[recipient_index]
            != alternative_assignment[recipient_index]
        ]
        st.dataframe(pd.DataFrame(difference_rows), hide_index=True)

# ---------------------------------------------------------------- 6. Methods comparison
with tabs[5]:
    comparison_df = backend.methods_benchmark(similarity, threshold)
    st.dataframe(comparison_df, hide_index=True)
    comparison_charts = backend.comparison_figures(comparison_df)
    st.plotly_chart(comparison_charts["loss"], theme=None, key="cmp_loss")
    pairs_chart_col, time_chart_col = st.columns(2)
    pairs_chart_col.plotly_chart(comparison_charts["pairs"], theme=None, key="cmp_pairs")
    time_chart_col.plotly_chart(comparison_charts["time"], theme=None, key="cmp_time")
    st.caption(
        "Втрата - на скільки відсотків сума схожості методу менша за найкращу. "
        "Час - найкращий із трьох запусків, логарифмічна шкала. Кольори методів ті самі, що у звіті."
    )
    report_chart = backend.report_time_figure()
    if report_chart is not None:
        st.markdown("**Масштабування (з `report/figures/time.csv`)**")
        st.plotly_chart(report_chart, theme=None, key="cmp_report_time")
        st.caption("Випадкові матриці n × 1.5n; оновити: `python -m matching.report_plots`.")

# ---------------------------------------------------------------- 7. Donor scenarios
with tabs[6]:
    st.write("Можливість інтерактивно змінити кількість донорів та побачити наслідки для розподілу")
    st.session_state.setdefault("extra", [])
    ids_all = [person["id"] for person in donors] + [
        extra_donor["id"] for extra_donor in st.session_state["extra"]
    ]

    def _add():
        "Додати до сценарію нового згенерованого донора."
        extra = st.session_state["extra"]
        try:
            extra.append(
                backend.new_donor(
                    len(extra) + 1,
                    5000 + len(extra) * 17 + int(time.time()) % 1000,
                    missing_rate,
                )
            )
        except FrequencyError as error:
            st.session_state["extra_err"] = str(error)

    def _drop_random():
        "Випадково вилучити одного з призначених донорів."
        current_removed = list(st.session_state.get("removed_sel", []))
        assigned_donor_ids = [
            donors[donor_index]["id"]
            for _, donor_index in pairs
            if donors[donor_index]["id"] not in current_removed
        ]
        if assigned_donor_ids:
            current_removed.append(
                str(np.random.default_rng().choice(assigned_donor_ids))
            )
            st.session_state["removed_sel"] = current_removed

    def _reset():
        "Скинути зміни сценарію та список вилучених донорів."
        st.session_state["extra"] = []
        st.session_state["removed_sel"] = []

    removed = st.multiselect("Донори, що випали", ids_all, key="removed_sel")
    drop_col, add_col, reset_col, _spacer = st.columns([1, 1, 1, 3])
    drop_col.button("Випав випадковий", on_click=_drop_random)
    add_col.button("Прийшов новий донор", on_click=_add)
    reset_col.button("Скинути", on_click=_reset)

    if st.session_state.pop("extra_err", None):
        st.error(
            "Не вдалося створити донора: перевірте таблиці частот (data_prep/frequencies)."
        )
    scenario_donors = [
        person
        for person in donors + st.session_state["extra"]
        if person["id"] not in removed
    ]

    if len(scenario_donors) == 0:
        st.error("Після змін не залишилось жодного донора.")
    else:
        if len(scenario_donors) < n_recipients:
            st.warning(
                f"Після змін донорів ({len(scenario_donors)}) менше, ніж реципієнтів ({n_recipients})."
            )
        new_similarity = backend.sim_matrix(
            recipients, scenario_donors, weights, check_blood
        )
        new_pairs, _ = backend.solve_pairs(new_similarity, method, threshold)
        before = {
            recipient_ids[recipient_index]: (
                donor_ids[donor_index],
                similarity[recipient_index, donor_index],
            )
            for recipient_index, donor_index in pairs
        }
        after = {
            recipient_ids[recipient_index]: (
                scenario_donors[donor_index]["id"],
                new_similarity[recipient_index, donor_index],
            )
            for recipient_index, donor_index in new_pairs
        }
        difference_rows = []
        for recipient_id in recipient_ids:
            before_entry, after_entry = before.get(recipient_id), after.get(
                recipient_id
            )
            if before_entry and after_entry:
                change = (
                    "без змін"
                    if before_entry[0] == after_entry[0]
                    else "інший донор"
                )
            elif after_entry:
                change = "отримав донора"
            elif before_entry:
                change = "втратив донора"
            else:
                change = "без змін"
            difference_rows.append(
                {
                    "Реципієнт": recipient_id,
                    "Було": (
                        f"{before_entry[0]} ({before_entry[1]:.0f}%)"
                        if before_entry
                        else "—"
                    ),
                    "Стало": (
                        f"{after_entry[0]} ({after_entry[1]:.0f}%)"
                        if after_entry
                        else "—"
                    ),
                    "Зміна": change,
                }
            )
        diff_df = pd.DataFrame(difference_rows)
        changed = int((diff_df["Зміна"] != "без змін").sum())
        changed_col, total_delta_col, pairs_delta_col = st.columns(3)
        changed_col.metric("Змінилось пар", changed)
        total_delta_col.metric(
            "Сума схожості",
            f"{total(new_similarity, new_pairs):.0f}",
            delta=f"{total(new_similarity, new_pairs) - total(similarity, pairs):+.0f}",
        )
        pairs_delta_col.metric(
            "Пар після змін", len(new_pairs), delta=len(new_pairs) - len(pairs)
        )

        def _highlight_changed(row):
            """Повернути стилі для виділення змінених рядків таблиці."""
            if row["Зміна"] == "без змін":
                return [""] * len(row)
            return ["background-color:#fff3b0;color:#111"] * len(row)

        st.dataframe(diff_df.style.apply(_highlight_changed, axis=1), hide_index=True)
        if st.session_state["extra"]:
            with st.expander("Нові донори"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": extra_donor["id"],
                                "Кров": backend.blood_label(extra_donor),
                                "HLA (A·B·DR)": backend.short_hla(extra_donor),
                            }
                            for extra_donor in st.session_state["extra"]
                        ]
                    ),
                    hide_index=True,
                )

# ---------------------------------------------------------------- 8. Hungarian animation
with tabs[7]:
    st.write(
        "Покрокова робота нашого угорського алгоритму (`matching/hungarian_algorithm.py`): "
        "потенціали `u`, `v` і пошук найдешевшого ланцюжка для кожного нового реципієнта."
    )
    source_col, rows_col, cols_col, seed_col = st.columns([2, 1, 1, 1])
    demo_source = source_col.radio(
        "Матриця", ["Випадкова", "З поточних даних"], horizontal=True
    )
    demo_n = rows_col.number_input("Реципієнтів", 1, 6, min(4, n_recipients) or 1)
    demo_m = cols_col.number_input("Донорів", 1, 8, min(5, n_donors) or 1)
    demo_seed = seed_col.number_input("Seed", 0, 9999, 7, disabled=demo_source != "Випадкова")
    if demo_source == "З поточних даних" and (demo_n > n_recipients or demo_m > n_donors):
        st.info("У поточних даних менше людей - матрицю обрізано.")
    if demo_source == "З поточних даних":
        demo_n, demo_m = min(demo_n, n_recipients), min(demo_m, n_donors)
        demo_similarity = similarity[:demo_n, :demo_m]
        demo_recipients, demo_donors = recipient_ids[:demo_n], donor_ids[:demo_m]
    else:
        demo_similarity = get_random_similarity_matrix(int(demo_n), int(demo_m), int(demo_seed))
        demo_recipients = [f"R{index + 1}" for index in range(int(demo_n))]
        demo_donors = [f"D{index + 1}" for index in range(int(demo_m))]
    st.caption(f"Поріг схожості - з бічної панелі: {threshold}%.")

    animation_steps, _ = hungarian_trace(demo_similarity, threshold)
    demo_cost = build_cost(demo_similarity, threshold)
    last_step = len(animation_steps) - 1
    demo_key = (demo_source, int(demo_n), int(demo_m), int(demo_seed), threshold, data_signature)
    if st.session_state.get("hu_key") != demo_key:
        st.session_state["hu_key"] = demo_key
        st.session_state["hu_step"] = 0
    st.session_state["hu_step"] = int(min(max(st.session_state.get("hu_step", 0), 0), last_step))

    def _go(delta):
        """Перемістити індекс демонстраційного кроку на задану кількість позицій."""
        st.session_state["hu_step"] = int(
            min(max(st.session_state["hu_step"] + delta, 0), last_step)
        )

    def _jump(kind):
        """Перейти до наступного кроку заданого типу (наприклад, нової фази)."""
        for index in range(st.session_state["hu_step"] + 1, last_step + 1):
            if animation_steps[index]["kind"] == kind:
                st.session_state["hu_step"] = index
                return
        st.session_state["hu_step"] = last_step

    back_col, forward_col, phase_col, play_col, speed_col = st.columns([1, 1, 1.3, 1, 1.4])
    back_col.button("◀ Назад", on_click=_go, args=(-1,), use_container_width=True)
    forward_col.button("Вперед ▶", on_click=_go, args=(1,), use_container_width=True)
    phase_col.button("⏭ Наступна фаза", on_click=_jump, args=("init",), use_container_width=True)
    play = play_col.button("▶ Автоплей", use_container_width=True)
    delay = speed_col.select_slider("Пауза, с", [0.5, 1.0, 1.5, 2.0, 3.0], value=1.5)
    st.slider("Крок", 0, last_step, key="hu_step")

    def _render(index):
        return hungarian_view.step_html(
            animation_steps, index, demo_similarity, threshold,
            demo_recipients, demo_donors, demo_cost,
        )

    holder = st.empty()
    if play:
        for step_index in range(st.session_state["hu_step"], last_step + 1):
            holder.html(_render(step_index))
            time.sleep(delay)
    else:
        holder.html(_render(st.session_state["hu_step"]))

# ---------------------------------------------------------------- 9. Data analysis
with tabs[8]:
    st.write("Огляд поточного набору даних.")
    blood_df = backend.blood_table(recipients, donors)
    table_col, chart_col = st.columns([1, 1])
    table_col.markdown("**Групи крові**")
    table_col.dataframe(blood_df, hide_index=True)
    chart_col.plotly_chart(backend.blood_figure(blood_df), theme=None, key="blood_chart")
