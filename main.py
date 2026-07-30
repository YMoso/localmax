import heapq

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


MAX_PLOT_POINTS = 1500
TOP_PEAKS_TO_SHOW = 10
MAX_EDITABLE_ROWS = 500


def fmt_num(value):
    if float(value).is_integer():
        return str(int(value))
    return str(round(float(value), 4))


def parse_numbers_from_text(text):
    parts = text.replace(",", " ").replace(";", " ").split()
    numbers = []

    for part in parts:
        try:
            numbers.append(float(part))
        except ValueError:
            pass

    return numbers


def create_200_point_example():
    """Create a repeatable 200-point sequence with three clear peaks."""
    x = np.linspace(0.0, 1.0, 200)
    values = (
        8.0
        + 0.8 * np.sin(8.0 * np.pi * x)
        + 10.0 * np.exp(-((x - 0.20) ** 2) / (2.0 * 0.035**2))
        + 16.0 * np.exp(-((x - 0.52) ** 2) / (2.0 * 0.055**2))
        + 12.0 * np.exp(-((x - 0.82) ** 2) / (2.0 * 0.040**2))
    )
    return np.round(values, 3).tolist()


def get_pulse_geometry(width, edge_fraction):
    maximum_edge_length = max(1, (width - 1) // 2)
    edge_length = max(1, round(width * edge_fraction))
    edge_length = min(edge_length, maximum_edge_length)
    plateau_length = width - 2 * edge_length
    return edge_length, plateau_length


def create_gradual_pulse(length, start, width, amplitude, edge_fraction):
    """Create a pulse with point-by-point rising and falling edges."""
    signal = np.zeros(length, dtype=float)
    edge_length, plateau_length = get_pulse_geometry(width, edge_fraction)

    rise_start = start
    plateau_start = rise_start + edge_length
    fall_start = plateau_start + plateau_length
    pulse_end = start + width

    signal[rise_start:plateau_start] = np.linspace(
        0.0,
        amplitude,
        edge_length,
        endpoint=False,
    )
    signal[plateau_start:fall_start] = amplitude
    signal[fall_start:pulse_end] = np.linspace(
        amplitude,
        0.0,
        edge_length,
        endpoint=True,
    )

    return signal


def create_notched_pulse(
    length,
    start,
    width,
    amplitude,
    edge_fraction,
    notch_width_fraction,
    notch_depth_fraction,
):
    """Create a gradual pulse with a V-shaped drop in its plateau."""
    signal = create_gradual_pulse(
        length,
        start,
        width,
        amplitude,
        edge_fraction,
    )
    edge_length, plateau_length = get_pulse_geometry(width, edge_fraction)
    plateau_start = start + edge_length
    plateau_end = plateau_start + plateau_length

    notch_width = max(1, round(width * notch_width_fraction))
    notch_width = min(notch_width, plateau_length)
    notch_start = plateau_start + (plateau_length - notch_width) // 2
    notch_end = notch_start + notch_width

    if notch_width == 1:
        notch_shape = np.ones(1)
    else:
        notch_axis = np.linspace(-1.0, 1.0, notch_width)
        notch_shape = 1.0 - np.abs(notch_axis)

    signal[notch_start:notch_end] = amplitude * (
        1.0 - notch_depth_fraction * notch_shape
    )

    return signal


def create_precursor_notched_pulse(
    length,
    start,
    width,
    amplitude,
    edge_fraction,
    notch_width_fraction,
    notch_depth_fraction,
    spike_count,
    spike_height_fraction,
):
    """Add small precursor spikes before the main notched pulse."""
    signal = create_notched_pulse(
        length,
        start,
        width,
        amplitude,
        edge_fraction,
        notch_width_fraction,
        notch_depth_fraction,
    )

    if spike_count <= 0 or start < 6:
        return signal

    first_center = max(2, round(start * 0.15))
    last_center = max(first_center, start - 3)
    spike_centers = np.linspace(
        first_center,
        last_center,
        spike_count,
        dtype=int,
    )
    height_pattern = np.linspace(0.75, 1.0, spike_count)

    for center, height_scale in zip(spike_centers, height_pattern):
        spike_height = amplitude * spike_height_fraction * height_scale
        left = max(0, center - 2)
        right = min(length, center + 3)
        local_x = np.arange(left, right)
        triangular_shape = np.maximum(0.0, 1.0 - np.abs(local_x - center) / 2.0)
        signal[left:right] += spike_height * triangular_shape

    return signal


def compare_detected_interval(peak, true_start, true_end):
    if peak is None:
        return None

    detected_start = peak["input_start_index"]
    detected_end = peak["input_end_index"] + 1
    intersection = max(
        0,
        min(true_end, detected_end) - max(true_start, detected_start),
    )
    union = max(true_end, detected_end) - min(true_start, detected_start)

    return {
        "detected_start": detected_start,
        "detected_end": detected_end,
        "start_error": detected_start - true_start,
        "end_error": detected_end - true_end,
        "overlap": intersection / union if union else 0.0,
    }


def add_noise_at_snr(signal, noise_type, target_snr_db, seed):
    """Add noise and scale it to the requested signal-to-noise ratio."""
    rng = np.random.default_rng(seed)

    if noise_type == "Gaussian":
        raw_noise = rng.normal(0.0, 1.0, len(signal))
    elif noise_type == "Uniform":
        raw_noise = rng.uniform(-1.0, 1.0, len(signal))
    else:
        raw_noise = rng.laplace(0.0, 1.0, len(signal))

    signal_power = float(np.mean(signal * signal))
    raw_noise_power = float(np.mean(raw_noise * raw_noise))
    target_noise_power = signal_power / (10.0 ** (target_snr_db / 10.0))

    if raw_noise_power == 0.0:
        scaled_noise = np.zeros_like(signal)
    else:
        scale = np.sqrt(target_noise_power / raw_noise_power)
        scaled_noise = raw_noise * scale

    noisy_signal = signal + scaled_noise
    measured_noise_power = float(np.mean(scaled_noise * scaled_noise))

    if measured_noise_power == 0.0:
        measured_snr_db = float("inf")
    else:
        measured_snr_db = 10.0 * np.log10(signal_power / measured_noise_power)

    return noisy_signal, scaled_noise, measured_snr_db


def edit_numbers_table(numbers, key):
    if len(numbers) >= MAX_EDITABLE_ROWS:
        st.info(
            f"{len(numbers)} values loaded. Table editing is disabled for large datasets."
        )
        return numbers

    edited_df = st.data_editor(
        pd.DataFrame({"number": numbers}),
        num_rows="dynamic",
        hide_index=False,
        column_config={
            "number": st.column_config.NumberColumn(
                "Number",
                help="Edit, add, or delete values",
                required=False,
                format="%.8f",
            )
        },
        key=key,
    )

    return edited_df["number"].dropna().astype(float).tolist()


def peak_key(peak):
    return (
        peak["strength"],
        peak["value"],
        peak["group_size"],
        -peak["matrix_index"],
    )


@st.cache_data(show_spinner=False, max_entries=3)
def find_all_peaks(numbers_tuple):
    numbers = np.asarray(numbers_tuple, dtype=float)
    number_count = len(numbers)

    # Match the Excel matrix: square every input value first, then sum
    # those squares inside each moving window.
    squared_values = numbers * numbers
    cumulative_energy = np.concatenate(([0.0], np.cumsum(squared_values)))

    top_heap = []
    sequence_number = 0

    # Compare each candidate with the values two positions before and after it.
    # Five rolling windows are therefore required, so valid group sizes are
    # 1 through n - 4.
    for group_size in range(1, number_count - 3):
        squared_sums = (
            cumulative_energy[group_size:]
            - cumulative_energy[:-group_size]
        )

        second_previous_values = squared_sums[:-4]
        current_values = squared_sums[2:-2]
        second_next_values = squared_sums[4:]

        local_peak_mask = (
            (current_values > second_previous_values)
            & (current_values > second_next_values)
        )
        relative_indices = np.flatnonzero(local_peak_mask)

        if relative_indices.size == 0:
            continue

        matrix_indices = relative_indices + 2
        peak_values = current_values[relative_indices]
        strengths = (
            peak_values - second_previous_values[relative_indices]
            + peak_values - second_next_values[relative_indices]
        )

        candidate_count = min(TOP_PEAKS_TO_SHOW, relative_indices.size)
        candidate_order = np.lexsort(
            (
                matrix_indices,
                -peak_values,
                -strengths,
            )
        )[:candidate_count]

        for candidate_position in candidate_order:
            matrix_index = int(matrix_indices[candidate_position])
            peak = {
                "group": f"group_{group_size}",
                "group_size": group_size,
                "matrix_index": matrix_index,
                "value": float(peak_values[candidate_position]),
                "second_previous": float(squared_sums[matrix_index - 2]),
                "second_next": float(squared_sums[matrix_index + 2]),
                "strength": float(strengths[candidate_position]),
                "input_start_index": matrix_index,
                "input_end_index": matrix_index + group_size - 1,
            }
            heap_item = (peak_key(peak), sequence_number, peak)
            sequence_number += 1

            if len(top_heap) < TOP_PEAKS_TO_SHOW:
                heapq.heappush(top_heap, heap_item)
            elif heap_item[0] > top_heap[0][0]:
                heapq.heapreplace(top_heap, heap_item)

    if not top_heap:
        return None, []

    top_peaks = [
        item[2]
        for item in sorted(top_heap, key=lambda item: item[0], reverse=True)
    ]
    return top_peaks[0], top_peaks


def create_top_peaks_table(peaks):
    rows = []

    for rank, peak in enumerate(peaks, start=1):
        rows.append(
            {
                "Rank": rank,
                "Group": peak["group"],
                "Group size": peak["group_size"],
                "Peak index": peak["matrix_index"],
                "Input start": peak["input_start_index"],
                "Peak matrix value": round(peak["value"], 8),
                "Strengh": round(peak["strength"], 8),
            }
        )

    return pd.DataFrame(rows)


def downsample_points(x_values, y_values, max_points=MAX_PLOT_POINTS):
    if len(x_values) <= max_points:
        return x_values, y_values

    step = int(np.ceil(len(x_values) / max_points))
    return x_values[::step], y_values[::step]


def plot_input_with_peak_range(numbers, peak):
    start = peak["input_start_index"]
    end = peak["input_end_index"]
    display_end = end + 1

    x_values = np.arange(len(numbers))
    raw_values = np.asarray(numbers, dtype=float)

    plot_x, plot_y = downsample_points(x_values, raw_values)
    selected_x = np.arange(start, display_end + 1)
    selected_y = raw_values[start:display_end + 1]

    y_min = float(raw_values.min())
    y_max = float(raw_values.max())
    y_range = y_max - y_min or 1.0
    baseline = y_min - y_range * 0.04

    fig, ax = plt.subplots(figsize=(14, 6), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(
        plot_x,
        plot_y,
        color="#4472C4",
        linewidth=1.2 if len(numbers) > MAX_PLOT_POINTS else 2.2,
        alpha=0.72,
        antialiased=True,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=2,
    )
    ax.fill_between(
        selected_x,
        selected_y,
        baseline,
        color="#ED7D31",
        alpha=0.18,
        interpolate=True,
        zorder=1,
    )
    ax.plot(
        selected_x,
        selected_y,
        color="#ED7D31",
        linewidth=1.8,
        antialiased=True,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
    )

    for boundary in (start, display_end):
        ax.axvline(
            boundary,
            color="#A6A6A6",
            linewidth=1.0,
            linestyle=(0, (4, 4)),
            alpha=0.65,
            zorder=1,
        )

    ax.set_title(
        "Detected Peak in the Input Sequence",
        fontsize=18,
        fontweight="semibold",
        color="#262626",
        pad=18,
    )
    ax.set_xlabel("Input index", fontsize=14, color="#404040", labelpad=10)
    ax.set_ylabel("Input value", fontsize=14, color="#404040", labelpad=10)
    ax.tick_params(axis="both", labelsize=11, colors="#595959", length=0)
    ax.set_xlim(-0.5, len(numbers) - 0.5)
    ax.set_ylim(y_min - y_range * 0.08, y_max + y_range * 0.10)
    ax.grid(True, axis="both", color="#D9D9D9", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#BFBFBF")
        spine.set_linewidth(0.8)

    fig.tight_layout()
    return fig


def plot_laboratory_signal(values, color, peak=None, rectangular=False):
    values = np.asarray(values, dtype=float)
    x_values = np.arange(len(values))

    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if rectangular:
        ax.step(
            x_values,
            values,
            where="post",
            color=color,
            linewidth=2.0,
            zorder=2,
        )
    else:
        ax.plot(
            x_values,
            values,
            color=color,
            linewidth=1.35,
            zorder=2,
        )

    if peak is not None:
        peak_start = peak["input_start_index"]
        peak_end = peak["input_end_index"] + 1
        ax.axvspan(
            peak_start,
            peak_end,
            color="#ED7D31",
            alpha=0.16,
            zorder=1,
        )

        for boundary in (peak_start, peak_end):
            ax.axvline(
                boundary,
                color="#A6A6A6",
                linewidth=0.9,
                linestyle=(0, (4, 4)),
                alpha=0.7,
                zorder=1,
            )

    value_min = float(values.min())
    value_max = float(values.max())
    value_range = value_max - value_min or 1.0

    ax.set_xlabel("Sample index", fontsize=12, color="#000000", labelpad=8)
    ax.set_ylabel("Amplitude", fontsize=12, color="#000000", labelpad=8)
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.set_ylim(value_min - value_range * 0.12, value_max + value_range * 0.12)
    ax.grid(True, color="#D9D9D9", linewidth=0.8, alpha=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="both",
        labelsize=10,
        colors="#000000",
        width=1.5,
        length=5,
    )

    ax.spines["left"].set_color("#000000")
    ax.spines["bottom"].set_color("#000000")
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


st.set_page_config(page_title="LocalMax", layout="wide")

tab_10, tab_200, tab_paste, tab_csv, tab_laboratory = st.tabs(
    [
        "10-value example",
        "200-point example",
        "Paste values",
        "Upload CSV",
        "Signal laboratory",
    ],
    default="10-value example",
    key="input_tab",
    on_change="rerun",
)

numbers = []
signal_laboratory_active = False

if tab_10.open:
    with tab_10:
        example_10 = [
            1.0,
            2.0,
            1.25,
            2.5,
            2.75,
            3.0,
            4.5,
            2.2,
            1.1,
            2.4,
        ]
        numbers = edit_numbers_table(example_10, key="example_10_editor")

elif tab_200.open:
    with tab_200:
        numbers = edit_numbers_table(
            create_200_point_example(),
            key="example_200_editor",
        )

elif tab_paste.open:
    with tab_paste:
        pasted_text = st.text_area(
            "Paste numbers",
            height=220,
            placeholder="1.5\n2.0\n1.25\n2.5\n2.75",
        )
        parsed_numbers = parse_numbers_from_text(pasted_text)

        if not parsed_numbers:
            st.info("Paste numbers to start.")
            st.stop()

        numbers = edit_numbers_table(parsed_numbers, key="paste_editor")

elif tab_csv.open:
    with tab_csv:
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

        if uploaded_file is None:
            st.info("Upload a CSV file with a numeric column.")
            st.stop()

        uploaded_df = pd.read_csv(uploaded_file)
        numeric_columns = uploaded_df.select_dtypes(include=["number"]).columns.tolist()

        if not numeric_columns:
            st.error("No numeric columns found in the CSV file.")
            st.stop()

        selected_column = st.selectbox("Choose numeric column", numeric_columns)
        loaded_numbers = uploaded_df[selected_column].dropna().astype(float).tolist()
        numbers = edit_numbers_table(loaded_numbers, key="csv_editor")

elif tab_laboratory.open:
    signal_laboratory_active = True

    with tab_laboratory:
        plot_column, settings_column = st.columns(
            [3.2, 1.15],
            gap="large",
            vertical_alignment="top",
        )

        with settings_column:
            signal_type = st.selectbox(
                "Signal type",
                [
                    "Gradual pulse",
                    "Notched pulse",
                    "Precursor spikes with notched pulse",
                ],
                key="laboratory_signal_type",
            )

            signal_length = st.slider(
                "Signal length",
                min_value=50,
                max_value=500,
                value=200,
                step=10,
                key="laboratory_length",
            )

            pulse_width_percent = st.slider(
                "Pulse width (% of signal)",
                min_value=5,
                max_value=49,
                value=30,
                step=1,
                key="laboratory_width_percent",
            )

            pulse_width = max(
                3,
                round(signal_length * pulse_width_percent / 100.0),
            )

            edge_percent = st.slider(
                "Rise/fall length (% of pulse)",
                min_value=5,
                max_value=45,
                value=20,
                step=5,
                key="laboratory_edge_percent",
            )

            notch_width_percent = 15
            notch_depth_percent = 60
            spike_count = 4
            spike_height_percent = 25

            if signal_type != "Gradual pulse":
                notch_width_percent = st.slider(
                    "Notch width (% of pulse)",
                    min_value=5,
                    max_value=30,
                    value=15,
                    step=1,
                    key="laboratory_notch_width",
                )
                notch_depth_percent = st.slider(
                    "Notch depth (%)",
                    min_value=10,
                    max_value=100,
                    value=60,
                    step=5,
                    key="laboratory_notch_depth",
                )

            if signal_type == "Precursor spikes with notched pulse":
                spike_count = st.slider(
                    "Number of precursor spikes",
                    min_value=2,
                    max_value=8,
                    value=4,
                    step=1,
                    key="laboratory_spike_count",
                )
                spike_height_percent = st.slider(
                    "Precursor height (% of pulse)",
                    min_value=5,
                    max_value=45,
                    value=25,
                    step=5,
                    key="laboratory_spike_height",
                )

            maximum_start = signal_length - pulse_width
            minimum_start = 0

            if signal_type == "Precursor spikes with notched pulse":
                minimum_start = min(
                    maximum_start,
                    max(
                        8,
                        spike_count * 3 + 4,
                        round(signal_length * 0.15),
                    ),
                )

            default_start = min(
                max(minimum_start, round(signal_length * 0.20)),
                maximum_start,
            )

            pulse_start = st.slider(
                "Pulse start index",
                min_value=minimum_start,
                max_value=maximum_start,
                value=default_start,
                step=1,
                key=f"laboratory_start_{signal_type}",
            )

            amplitude = st.number_input(
                "Pulse amplitude",
                min_value=0.1,
                max_value=100.0,
                value=10.0,
                step=0.5,
                key="laboratory_amplitude",
            )

            noise_type = st.selectbox(
                "Noise type",
                ["Gaussian", "Uniform", "Laplacian (heavy-tailed)"],
                key="laboratory_noise_type",
            )

            target_snr_db = st.slider(
                "Target SNR (dB)",
                min_value=-10.0,
                max_value=40.0,
                value=15.0,
                step=1.0,
                key="laboratory_snr",
            )

            random_seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=1_000_000,
                value=42,
                step=1,
                key="laboratory_seed",
            )

        if signal_type == "Gradual pulse":
            clean_signal = create_gradual_pulse(
                signal_length,
                pulse_start,
                pulse_width,
                amplitude,
                edge_percent / 100.0,
            )
        elif signal_type == "Notched pulse":
            clean_signal = create_notched_pulse(
                signal_length,
                pulse_start,
                pulse_width,
                amplitude,
                edge_percent / 100.0,
                notch_width_percent / 100.0,
                notch_depth_percent / 100.0,
            )
        else:
            clean_signal = create_precursor_notched_pulse(
                signal_length,
                pulse_start,
                pulse_width,
                amplitude,
                edge_percent / 100.0,
                notch_width_percent / 100.0,
                notch_depth_percent / 100.0,
                spike_count,
                spike_height_percent / 100.0,
            )
        noisy_signal, _, _ = add_noise_at_snr(
            clean_signal,
            noise_type,
            target_snr_db,
            int(random_seed),
        )

        with st.spinner("Running LocalMax on the noisy signal..."):
            laboratory_peak, laboratory_peaks = find_all_peaks(
                tuple(np.round(noisy_signal, 12))
            )

        with plot_column:
            clean_figure = plot_laboratory_signal(
                clean_signal,
                color="#4472C4",
                rectangular=False,
            )
            st.pyplot(clean_figure, clear_figure=True, width="stretch")
            plt.close(clean_figure)

            noisy_figure = plot_laboratory_signal(
                noisy_signal,
                color="#4472C4",
                peak=laboratory_peak,
            )
            st.pyplot(noisy_figure, clear_figure=True, width="stretch")
            plt.close(noisy_figure)

            noisy_signal_csv = pd.DataFrame(
                {"number": np.round(noisy_signal, 6)}
            ).to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download noisy values as CSV",
                data=noisy_signal_csv,
                file_name="noisy_signal.csv",
                mime="text/csv",
                key="download_laboratory_noisy_signal",
            )

            copyable_noisy_values = "\n".join(
                f"{value:.6f}" for value in noisy_signal
            )

            with st.expander("Copy noisy values"):
                st.code(
                    copyable_noisy_values,
                    language=None,
                    wrap_lines=False,
                )

            if laboratory_peak is not None:
                st.caption(
                    "The orange area on the noisy signal is the interval "
                    "selected by LocalMax."
                )

            with st.expander("Show top 10 LocalMax matrix peaks"):
                st.dataframe(
                    create_top_peaks_table(laboratory_peaks),
                    hide_index=True,
                    width="stretch",
                )

if signal_laboratory_active:
    st.stop()

if len(numbers) < 5:
    st.warning("Please enter at least 5 numbers.")
    st.stop()

candidate_count = (len(numbers) - 4) * (len(numbers) - 3) // 2
st.caption(
    f"Checking all {len(numbers) - 4:,} peak-producing group sizes "
    f"and {candidate_count:,} candidate positions."
)

with st.spinner("Checking all group sizes..."):
    best_peak, all_peaks = find_all_peaks(tuple(numbers))

if best_peak is None:
    st.warning("No local peak was found.")
else:
    fig_range = plot_input_with_peak_range(numbers, best_peak)
    st.pyplot(fig_range, clear_figure=True)
    plt.close(fig_range)

    with st.expander("Show top 10 matrix peaks"):
        st.dataframe(create_top_peaks_table(all_peaks), hide_index=True)
