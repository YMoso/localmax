import io
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def calculate_matrix_and_best(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    energy = values ** 2
    cumulative = np.concatenate(([0.0], np.cumsum(energy)))
    total_energy = float(cumulative[-1])

    score_matrix = np.full((n - 1, n), np.nan)

    best = None
    for width in range(1, n):
        inside_sums = cumulative[width:] - cumulative[:-width]
        outside_sums = np.maximum(0.0, total_energy - inside_sums)

        inside_avg = inside_sums / width
        outside_avg = outside_sums / (n - width)
        scores = (inside_avg - outside_avg) * np.sqrt(width * (n - width) / n)

        score_matrix[width - 1, :len(scores)] = scores

        start = int(np.argmax(scores))
        score = float(scores[start])
        if best is None or score > best["score"]:
            best = {
                "start": start,
                "end": start + width - 1,
                "width": width,
                "score": score,
            }

    tolerance = 32 * np.finfo(float).eps * np.sqrt(n) * max(energy.max(), 1.0)
    if not (best and best["score"] > tolerance):
        best = None

    return score_matrix, best


def default_100():
    x = np.linspace(0, 1, 100)
    y = (
        5 + 0.5 * np.sin(6 * np.pi * x)
        + 12 * np.exp(-((x - 0.55) ** 2) / (2 * 0.06 ** 2))
    )
    return np.round(y, 2).tolist()


def render_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    st.image(buf, use_container_width=True)


st.set_page_config(page_title="LocalMax", layout="wide")

col_data, col_main = st.columns([1, 2.8], gap="large")

with col_data:
    uploaded = st.file_uploader("Excel", type=["xlsx", "xls"], label_visibility="collapsed")
    initial_values = default_100()

    if uploaded is not None:
        df_excel = pd.read_excel(uploaded)
        num_cols = df_excel.select_dtypes(include=["number"]).columns.tolist()
        if num_cols:
            col = num_cols[0] if len(num_cols) == 1 else st.selectbox("Kolumna", num_cols, label_visibility="collapsed")
            initial_values = df_excel[col].dropna().astype(float).tolist()

    edited = st.data_editor(
        pd.DataFrame({"wartość": initial_values}),
        num_rows="dynamic",
        height=760,
        hide_index=True,
        use_container_width=True,
    )
    values = edited["wartość"].dropna().astype(float).to_numpy()

with col_main:
    if len(values) < 2:
        st.stop()

    score_matrix, best = calculate_matrix_and_best(values)
    x = np.arange(len(values))

    # --- 1. WYKRES SYGNAŁU ---
    fig_sig, ax_sig = plt.subplots(figsize=(10, 3.4))
    ax_sig.plot(x, values, color="#4472C4", linewidth=1.5)

    if best:
        s, e = best["start"], best["end"]
        ax_sig.axvspan(s - 0.5, e + 0.5, color="#ED7D31", alpha=0.22)
        ax_sig.plot(x[s:e + 1], values[s:e + 1], color="#ED7D31", linewidth=2.2)

    ax_sig.set_xlim(-0.5, len(values) - 0.5)
    ax_sig.grid(True, alpha=0.25)
    ax_sig.spines[["top", "right"]].set_visible(False)
    render_fig(fig_sig)

    # --- 2. MAPA CIEPŁA MACIERZY ---
    fig_mat, ax_mat = plt.subplots(figsize=(10, 4.4))
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#F4F5F7")

    im = ax_mat.imshow(
        score_matrix,
        aspect="auto",
        origin="upper",
        cmap=cmap,
        interpolation="nearest",
    )
    fig_mat.colorbar(im, ax=ax_mat, pad=0.02)

    if best:
        win_row = best["width"] - 1
        win_col = best["start"]
        ax_mat.axhline(win_row, color="#1F4E79", linestyle="--", linewidth=1, alpha=0.75)
        ax_mat.axvline(win_col, color="#1F4E79", linestyle="--", linewidth=1, alpha=0.75)
        ax_mat.scatter(
            [win_col], [win_row],
            s=110, facecolors="none", edgecolors="#1F4E79", linewidths=2.2, zorder=5,
        )

    yticks = np.linspace(0, len(values) - 2, min(6, len(values) - 1), dtype=int)
    ax_mat.set_yticks(yticks)
    ax_mat.set_yticklabels(yticks + 1)
    render_fig(fig_mat)

    # --- 3. TABELA LICZBOWA ---
    with st.expander("Tabela"):
        df_mat = pd.DataFrame(
            score_matrix,
            index=[f"Szer. {w}" for w in range(1, len(values))],
            columns=[f"Pos {i}" for i in range(len(values))],
        )

        def highlight_winner(df):
            styles = pd.DataFrame("", index=df.index, columns=df.columns)
            if best:
                r = f"Szer. {best['width']}"
                c = f"Pos {best['start']}"
                styles.loc[r, :] = "background-color: rgba(237, 125, 49, 0.12);"
                styles.loc[:, c] = "background-color: rgba(237, 125, 49, 0.12);"
                styles.loc[r, c] = (
                    "background-color: #ED7D31; color: white; font-weight: bold;"
                )
            return styles

        st.dataframe(
            df_mat.style.apply(highlight_winner, axis=None).format("{:.2f}", na_rep="—"),
            height=350,
            use_container_width=True,
        )