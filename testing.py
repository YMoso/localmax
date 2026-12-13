import matplotlib
import io
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False, max_entries=3)
def calculate_results(numbers_tuple):
    values = np.asarray(numbers_tuple, dtype=float)
    n = len(values)
    if n == 0:
        return pd.DataFrame(), [], None

    energy = values ** 2
    cumulative = np.concatenate(([0.0], np.cumsum(energy)))
    total_energy = float(cumulative[-1])
    matrix = np.full((n, n), np.nan)
    winners = []

    for width in range(1, n + 1):
        inside_sums = cumulative[width:] - cumulative[:-width]
        matrix[width - 1, :len(inside_sums)] = inside_sums
        outside_sums = np.maximum(0.0, total_energy - inside_sums)
        inside_averages = inside_sums / width
        outside_count = n - width

        if outside_count:
            outside_averages = outside_sums / outside_count
            weight = np.sqrt(width * outside_count / n)
            scores = (inside_averages - outside_averages) * weight
        else:
            # The full signal has no outside region to compare against.
            outside_averages = np.full(len(inside_sums), np.nan)
            scores = np.zeros(len(inside_sums))

        start = int(np.argmax(scores))
        winners.append({
            "Window size": width,
            "Input start": start,
            "Input end": start + width - 1,
            "Window energy": float(inside_sums[start]),
            "Inside average": float(inside_averages[start]),
            "Outside total": float(outside_sums[start]),
            "Outside average": float(outside_averages[start]),
            "Score": float(scores[start]),
        })

    table = pd.DataFrame(
        matrix,
        columns=[f"Position {i}" for i in range(n)],
    )
    table.insert(0, "Window size", np.arange(1, n + 1))
    table["Outside total for best window"] = [
        row["Outside total"] for row in winners
    ]
    ranked = sorted(winners, key=lambda row: (
        -row["Score"], row["Window size"], row["Input start"]
    ))
    # A constant squared signal has no distinct high-energy interval.
    tolerance = 32 * np.finfo(float).eps * np.sqrt(n) * max(energy.max(), 1.0)
    best = ranked[0] if ranked[0]["Score"] > tolerance else None
    return table, ranked, best


def plot_signal(values, title, winner=None):
    values = np.asarray(values, dtype=float)
    x = np.arange(len(values))
    step = max(1, int(np.ceil(len(values) / 1500)))
    fig, ax = plt.subplots(figsize=(12, 4), dpi=120)
    ax.plot(x[::step], values[::step], color="#4472C4", linewidth=1.5)

    if winner is not None:
        start = winner["Input start"]
        end = winner["Input end"]
        ax.axvspan(start - 0.5, end + 0.5, color="#ED7D31", alpha=0.2)
        ax.plot(
            x[start:end + 1], values[start:end + 1],
            color="#ED7D31", linewidth=2,
            marker="o" if start == end else None,
        )
        for boundary in (start - 0.5, end + 0.5):
            ax.axvline(boundary, color="#888888", linestyle="--", linewidth=0.8)

    ax.set(title=title, xlabel="Sample index", ylabel="Amplitude")
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)


def show_analysis(numbers):
    if len(numbers) == 0:
        st.info("Enter at least one number.")
        return
    if not np.all(np.isfinite(numbers)):
        st.error("Use finite numbers only.")
        return

    with st.spinner("Calculating matrix and window scores..."):
        matrix, winners, best = calculate_results(tuple(numbers))

    st.subheader("Calculated matrix")
    st.caption(
        "Each row uses one window size. Each cell is the sum of squared "
        "input values in that window. Positions are zero-based. Blank cells "
        "have no valid window. The last column gives the outside row total "
        "for that row's winning window."
    )
    st.dataframe(matrix, hide_index=True, width="stretch")

    st.subheader("Selected window")
    st.caption(
        "Outside means all original signal samples before and after the window. "
        "Score = (inside mean square − outside mean square) × "
        "sqrt(window size × outside size / signal length)."
    )
    if best is None:
        st.info("No distinct high-energy interval was found.")
        plot_signal(numbers, "Signal")
    else:
        st.write(
            f"Start: {best['Input start']} · End: {best['Input end']} "
            f"(inclusive) · Size: {best['Window size']} · "
            f"Score: {best['Score']:.6f}"
        )
        plot_signal(numbers, "Signal and selected window", best)

    results = pd.DataFrame(winners)
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    with st.expander("Best window in each row", expanded=True):
        st.dataframe(
            results.sort_values("Window size"),
            hide_index=True, width="stretch",
        )
    with st.expander("Top 10 row winners"):
        st.dataframe(results.head(10), hide_index=True, width="stretch")


def edit_numbers(numbers, key):
    if len(numbers) >= 500:
        st.info(f"{len(numbers)} values loaded. Editing is disabled at 500 rows.")
        return numbers
    edited = st.data_editor(
        pd.DataFrame({"number": numbers}),
        num_rows="dynamic", key=key,
        column_config={
            "number": st.column_config.NumberColumn("Number", format="%.8f")
        },
    )
    return edited["number"].dropna().astype(float).tolist()


def parse_numbers(text):
    numbers = []
    for part in text.replace(",", " ").replace(";", " ").split():
        try:
            numbers.append(float(part))
        except ValueError:
            pass
    return numbers


def example_200():
    x = np.linspace(0, 1, 200)
    y = (
        8 + 0.8 * np.sin(8 * np.pi * x)
        + 10 * np.exp(-((x - 0.20) ** 2) / (2 * 0.035 ** 2))
        + 16 * np.exp(-((x - 0.52) ** 2) / (2 * 0.055 ** 2))
        + 12 * np.exp(-((x - 0.82) ** 2) / (2 * 0.040 ** 2))
    )
    return np.round(y, 3).tolist()


def create_pulse(length, start, width, amplitude, edge_fraction,
                 signal_type, notch_width_fraction, notch_depth_fraction,
                 spike_count, spike_height_fraction):
    signal = np.zeros(length)
    edge = min(max(1, round(width * edge_fraction)), max(1, (width - 1) // 2))
    plateau_start = start + edge
    fall_start = start + width - edge
    signal[start:plateau_start] = np.linspace(0, amplitude, edge, endpoint=False)
    signal[plateau_start:fall_start] = amplitude
    signal[fall_start:start + width] = np.linspace(amplitude, 0, edge)

    if signal_type != "Gradual pulse":
        plateau_length = fall_start - plateau_start
        notch_width = min(max(1, round(width * notch_width_fraction)), plateau_length)
        notch_start = plateau_start + (plateau_length - notch_width) // 2
        shape = (
            np.ones(1) if notch_width == 1
            else 1 - np.abs(np.linspace(-1, 1, notch_width))
        )
        signal[notch_start:notch_start + notch_width] = amplitude * (
            1 - notch_depth_fraction * shape
        )

    if signal_type == "Precursor spikes with notched pulse" and start >= 6:
        centers = np.linspace(max(2, round(start * 0.15)), start - 3,
                              spike_count, dtype=int)
        for center, scale in zip(centers, np.linspace(0.75, 1, spike_count)):
            left, right = max(0, center - 2), min(length, center + 3)
            shape = np.maximum(0, 1 - np.abs(np.arange(left, right) - center) / 2)
            signal[left:right] += amplitude * spike_height_fraction * scale * shape
    return signal


def add_noise(signal, noise_type, snr_db, seed):
    rng = np.random.default_rng(seed)
    if noise_type == "Gaussian":
        noise = rng.normal(size=len(signal))
    elif noise_type == "Uniform":
        noise = rng.uniform(-1, 1, len(signal))
    else:
        noise = rng.laplace(size=len(signal))
    target_power = np.mean(signal ** 2) / (10 ** (snr_db / 10))
    noise_power = np.mean(noise ** 2)
    if noise_power > 0:
        noise *= np.sqrt(target_power / noise_power)
    else:
        noise = np.zeros_like(signal)
    return signal + noise


def laboratory():
    plots, settings = st.columns([3.2, 1.15], gap="large")
    with settings:
        kind = st.selectbox("Signal type", [
            "Gradual pulse", "Notched pulse", "Precursor spikes with notched pulse"
        ])
        length = st.slider("Signal length", 50, 500, 200, 10)
        width_percent = st.slider("Pulse width (% of signal)", 5, 49, 30)
        width = max(3, round(length * width_percent / 100))
        edges = st.slider("Rise/fall length (% of pulse)", 5, 45, 20, 5)
        notch_width, notch_depth, count, spike_height = 15, 60, 4, 25
        if kind != "Gradual pulse":
            notch_width = st.slider("Notch width (% of pulse)", 5, 30, 15)
            notch_depth = st.slider("Notch depth (%)", 10, 100, 60, 5)
        if kind == "Precursor spikes with notched pulse":
            count = st.slider("Number of precursor spikes", 2, 8, 4)
            spike_height = st.slider("Precursor height (% of pulse)", 5, 45, 25, 5)
        maximum_start = length - width
        minimum_start = (
            min(maximum_start, max(8, count * 3 + 4, round(length * 0.15)))
            if kind == "Precursor spikes with notched pulse" else 0
        )
        start = st.slider(
            "Pulse start index", minimum_start, maximum_start,
            min(max(minimum_start, round(length * 0.2)), maximum_start),
            key=f"start_{kind}",
        )
        amplitude = st.number_input("Pulse amplitude", 0.1, 100.0, 10.0, 0.5)
        noise_type = st.selectbox("Noise type", ["Gaussian", "Uniform", "Laplacian"])
        snr = st.slider("Target SNR (dB)", -10.0, 40.0, 15.0, 1.0)
        seed = st.number_input("Random seed", 0, 1000000, 42, 1)

    clean = create_pulse(
        length, start, width, amplitude, edges / 100, kind,
        notch_width / 100, notch_depth / 100, count, spike_height / 100,
    )
    noisy = add_noise(clean, noise_type, snr, int(seed))
    with plots:
        plot_signal(clean, "Clean signal")
        plot_signal(noisy, "Noisy signal")
        st.download_button(
            "Download noisy values as CSV",
            pd.DataFrame({"number": noisy}).to_csv(index=False).encode("utf-8"),
            file_name="noisy_signal.csv", mime="text/csv",
        )
        with st.expander("Copy noisy values"):
            st.code("\n".join(f"{v:.6f}" for v in noisy), language=None)
    show_analysis(noisy)


st.set_page_config(page_title="LocalMax", layout="wide")
st.title("LocalMax")

tab_10, tab_200, tab_paste, tab_csv, tab_lab = st.tabs(
    ["10-value example", "200-point example", "Paste values", "Upload CSV",
     "Signal laboratory"],
    default="10-value example", key="input_tab", on_change="rerun",
)

numbers = []
if tab_10.open:
    with tab_10:
        numbers = edit_numbers(
            [1.0, 2.0, 1.25, 2.5, 2.75, 3.0, 4.5, 2.2, 1.1, 2.4], "example_10"
        )
elif tab_200.open:
    with tab_200:
        numbers = edit_numbers(example_200(), "example_200")
elif tab_paste.open:
    with tab_paste:
        text = st.text_area("Paste numbers", height=220)
        parsed = parse_numbers(text)
        if not parsed:
            st.info("Paste numbers to start.")
            st.stop()
        numbers = edit_numbers(parsed, "pasted_numbers")
elif tab_csv.open:
    with tab_csv:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV file with a numeric column.")
            st.stop()
        frame = pd.read_csv(uploaded)
        columns = frame.select_dtypes(include=["number"]).columns.tolist()
        if not columns:
            st.error("No numeric columns found.")
            st.stop()
        column = st.selectbox("Choose numeric column", columns)
        numbers = edit_numbers(
            frame[column].dropna().astype(float).tolist(), "csv_numbers"
        )
elif tab_lab.open:
    with tab_lab:
        laboratory()
    st.stop()

show_analysis(numbers)
