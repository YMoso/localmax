import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
        width="stretch",
    )
    values = edited["wartość"].dropna().astype(float).to_numpy()

with col_main:
    if len(values) < 2:
        st.stop()

    score_matrix, best = calculate_matrix_and_best(values)
    n = len(values)
    x = np.arange(n)

    # --- 1. WYKRES SYGNAŁU (PLOTLY) ---
    fig_sig = go.Figure()
    fig_sig.add_trace(
        go.Scatter(
            x=x,
            y=values,
            mode="lines",
            line=dict(color="#4472C4", width=2),
            hovertemplate="Indeks: %{x}<br>Wartość: %{y:.2f}<extra></extra>",
        )
    )

    if best:
        s, e = best["start"], best["end"]
        fig_sig.add_vrect(
            x0=s - 0.5,
            x1=e + 0.5,
            fillcolor="#ED7D31",
            opacity=0.22,
            line_width=0,
        )
        fig_sig.add_trace(
            go.Scatter(
                x=x[s:e + 1],
                y=values[s:e + 1],
                mode="lines",
                line=dict(color="#ED7D31", width=3),
                hovertemplate="Indeks: %{x}<br>Wartość: %{y:.2f}<extra></extra>",
            )
        )

    fig_sig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        xaxis=dict(range=[-0.5, n - 0.5], showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
    )
    st.plotly_chart(fig_sig, width="stretch", config={"displayModeBar": False})

    # --- 2. MAPA CIEPŁA MACIERZY (PLOTLY) ---
    widths = np.arange(1, n)
    fig_mat = go.Figure(
        data=go.Heatmap(
            z=score_matrix,
            x=x,
            y=widths,
            colorscale="YlOrRd",
            hoverongaps=False,
            hovertemplate="Start: %{x}<br>Szerokość: %{y}<br>Score: %{z:.2f}<extra></extra>",
        )
    )

    if best:
        win_row = best["width"]
        win_col = best["start"]
        fig_mat.add_hline(y=win_row, line_dash="dash", line_color="#1F4E79", line_width=1.2)
        fig_mat.add_vline(x=win_col, line_dash="dash", line_color="#1F4E79", line_width=1.2)
        fig_mat.add_trace(
            go.Scatter(
                x=[win_col],
                y=[win_row],
                mode="markers",
                marker=dict(
                    size=14,
                    color="rgba(0,0,0,0)",
                    line=dict(color="#1F4E79", width=2.5),
                ),
                hovertemplate=f"Zwycięzca<br>Start: {win_col}<br>Szerokość: {win_row}<br>Score: {best['score']:.2f}<extra></extra>",
            )
        )

    fig_mat.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_mat, width="stretch", config={"displayModeBar": False})

    # --- 3. TABELA LICZBOWA ---
    with st.expander("Tabela"):
        df_mat = pd.DataFrame(
            score_matrix,
            index=[f"Szer. {w}" for w in range(1, n)],
            columns=[f"Pos {i}" for i in range(n)],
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
            width="stretch",
        )