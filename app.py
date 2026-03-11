import os
import shutil
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from scipy.fft import fft, fftfreq
from sklearn.preprocessing import MinMaxScaler

# ═══════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════
SEQ_LEN = 30          # Sliding window length for LSTM sequences
HIDDEN_SIZE = 32      # LSTM hidden state dimension
N_FEATURES = 4        # Bearing channels (IMS dataset has 4)
TRAIN_EPOCHS = 80     # Training epochs
LEARNING_RATE = 1e-3
MODEL_DIR = Path("./models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BEARING_NAMES = ["Bearing 1", "Bearing 2", "Bearing 3", "Bearing 4"]

# ═══════════════════════════════════════════════════════════════════
# Page config & CSS
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AstroGuard Ultimate",
    page_icon=":satellite_antenna:",
    layout="wide",
)

st.markdown(
    """
    <style>
        :root {
            --ag-bg-1: #050b17;
            --ag-bg-2: #0a1222;
            --ag-panel: #0f1a31;
            --ag-card: #0d172c;
            --ag-text: #e6edf8;
            --ag-muted: #9db1ce;
            --ag-border: #263655;
            --ag-ok: #22c55e;
            --ag-warn: #f59e0b;
            --ag-crit: #ef4444;
        }

        .stApp {
            background:
                radial-gradient(1000px 550px at 8% -12%, #18345f 0%, transparent 58%),
                linear-gradient(180deg, var(--ag-bg-1) 0%, var(--ag-bg-2) 100%);
            color: var(--ag-text);
        }

        [data-testid="stHeader"] {
            background: transparent !important;
            border-bottom: none !important;
        }

        [data-testid="stDecoration"] {
            display: none !important;
        }

        [data-testid="stToolbar"],
        [data-testid="stStatusWidget"],
        #MainMenu,
        button[title="View options"],
        button[title="Manage app"],
        button[title="Settings"] {
            display: none !important;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1529 0%, #0a1222 100%);
            border-right: 1px solid var(--ag-border);
        }

        [data-testid="stSidebar"] * {
            color: var(--ag-text) !important;
        }

        h1, h2, h3, p, label, span {
            color: var(--ag-text) !important;
        }

        [data-testid="stCaptionContainer"] p {
            color: var(--ag-muted) !important;
            letter-spacing: 0.03em;
        }

        div[data-baseweb="input"] input {
            background-color: var(--ag-panel) !important;
            color: var(--ag-text) !important;
            border: 1px solid var(--ag-border) !important;
        }

        button[kind] {
            background: #13203b !important;
            border: 1px solid var(--ag-border) !important;
            color: var(--ag-text) !important;
            white-space: nowrap !important;
            font-weight: 600 !important;
            min-height: 2.6rem !important;
        }

        .metric-card {
            background: linear-gradient(180deg, rgba(15, 26, 49, 0.97) 0%, rgba(10, 18, 34, 0.97) 100%);
            border: 1px solid var(--ag-border);
            border-left: 6px solid #64748b;
            border-radius: 10px;
            margin-bottom: 10px;
            padding: 14px;
            color: var(--ag-text);
            line-height: 1.5;
        }

        .time-display {
            font-family: Consolas, monospace;
            font-size: 32px;
            color: #00ff85;
            background: #020617;
            border: 1px solid var(--ag-border);
            border-radius: 10px;
            padding: 12px;
            text-align: center;
        }

        .rul-display {
            font-size: 48px;
            font-weight: 800;
            text-align: center;
            border: 1px solid var(--ag-border);
            border-radius: 10px;
            padding: 14px;
            background: rgba(2, 6, 23, 0.8);
        }

        .status-ok { border-left-color: var(--ag-ok) !important; }
        .status-warn { border-left-color: var(--ag-warn) !important; }
        .status-crit { border-left-color: var(--ag-crit) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AstroGuard: Predictive Maintenance Suite")
st.caption("LSTM Autoencoder (PyTorch) · NASA IMS bearing dataset replay")


# ═══════════════════════════════════════════════════════════════════
# LSTM Autoencoder
# ═══════════════════════════════════════════════════════════════════
class LSTMAutoencoder(nn.Module):
    """
    Encoder compresses a sequence of RMS vectors into a latent state.
    Decoder reconstructs the original sequence from that state.
    High reconstruction error = anomaly.
    """

    def __init__(self, n_features: int = N_FEATURES, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encode: sequence → latent hidden state
        _, (h, c) = self.encoder(x)
        # Decode: repeat latent state for each timestep, then reconstruct
        dec_input = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_output, _ = self.decoder(dec_input, (h, c))
        return self.fc(dec_output)


# ═══════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════
def create_sequences(data: np.ndarray, seq_len: int) -> np.ndarray:
    """Create sliding-window sequences from time-series data."""
    return np.array([data[i : i + seq_len] for i in range(len(data) - seq_len + 1)])


def save_model(model: nn.Module, scaler: MinMaxScaler, threshold: float, path: Path) -> None:
    """Persist trained model, scaler and threshold to disk."""
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "lstm_autoencoder.pt")
    joblib.dump({"scaler": scaler, "threshold": threshold}, path / "meta.pkl")


def load_model(path: Path):
    """Load saved model from disk. Returns (model, scaler, threshold) or None."""
    model_file = path / "lstm_autoencoder.pt"
    meta_file = path / "meta.pkl"
    if not model_file.exists() or not meta_file.exists():
        return None
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(model_file, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    meta = joblib.load(meta_file)
    return model, meta["scaler"], meta["threshold"]


def parse_timestamp(filename: str) -> str:
    try:
        parts = filename.split(".")
        dt_str = ".".join(parts[:6])
        dt_obj = datetime.strptime(dt_str, "%Y.%m.%d.%H.%M.%S")
        return dt_obj.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return "UNKNOWN TIME"


def compute_fft(signal: np.ndarray, sample_rate: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / sample_rate)
    idx = xf >= 0
    return xf[idx], 2.0 / n * np.abs(yf[idx])


# ═══════════════════════════════════════════════════════════════════
# Sidebar controls
# ═══════════════════════════════════════════════════════════════════
st.sidebar.header("Control Panel")
default_path = "./IMS"


def browse_data_folder(initial_dir: str) -> str:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        try:
            selected = filedialog.askdirectory(
                initialdir=initial_dir if os.path.isdir(initial_dir) else os.getcwd(),
                title="Select telemetry data folder",
            )
        finally:
            root.destroy()
        return selected
    except Exception:
        raise Exception("File picker unavailable in this environment. Enter path manually.")


if "data_path" not in st.session_state:
    st.session_state["data_path"] = default_path
if "browse_error" not in st.session_state:
    st.session_state["browse_error"] = ""


def on_browse_click() -> None:
    try:
        picked = browse_data_folder(st.session_state.get("data_path", default_path))
        if picked:
            st.session_state["data_path"] = picked
        st.session_state["browse_error"] = ""
    except Exception as exc:
        st.session_state["browse_error"] = str(exc)


st.sidebar.text_input("Data Source:", key="data_path")
st.sidebar.button("Browse Folder", use_container_width=True, on_click=on_browse_click)
st.sidebar.caption("Expected: folder with IMS files named YYYY.MM.DD.HH.MM.SS")
if st.session_state.get("browse_error"):
    st.sidebar.error(f"Folder picker failed: {st.session_state['browse_error']}")

data_path = st.session_state["data_path"]
speed = st.sidebar.slider("Simulation Speed (ms)", 10, 500, 50)
window_size = st.sidebar.slider("Smoothing Window", 5, 50, 20)

st.sidebar.divider()
force_retrain = st.sidebar.checkbox("Force Retrain Model")
start_btn = st.sidebar.button("> INITIATE MISSION")


# ═══════════════════════════════════════════════════════════════════
# Training / Loading
# ═══════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def init_system(path: str):
    files = sorted([f for f in os.listdir(path) if not f.startswith(".")])
    if len(files) < SEQ_LEN + 50:
        raise ValueError(f"Need at least {SEQ_LEN + 50} telemetry files; found {len(files)}.")

    # ── Try loading a previously saved model ──
    saved = load_model(MODEL_DIR)
    if saved is not None:
        st.toast("Loaded saved LSTM model from disk", icon="\u2705")
        return saved[0], saved[1], files, saved[2]

    # ── Extract RMS features from training files ──
    n_train = min(300, int(len(files) * 0.7))
    train_files = files[:n_train]
    rms_list = []

    progress = st.progress(0, text="Extracting features...")
    for idx, fname in enumerate(train_files):
        try:
            df = pd.read_csv(os.path.join(path, fname), sep="\t", header=None)
            rms = np.sqrt((df.iloc[:, :N_FEATURES] ** 2).mean()).values
            if len(rms) < N_FEATURES:
                rms = np.pad(rms, (0, N_FEATURES - len(rms)))
            rms_list.append(rms)
        except Exception:
            continue
        progress.progress((idx + 1) / len(train_files), text=f"Reading file {idx + 1}/{len(train_files)}")

    if len(rms_list) < SEQ_LEN + 10:
        raise ValueError("Not enough valid training files for LSTM sequences.")

    rms_array = np.array(rms_list)

    # ── Normalize to [0, 1] ──
    scaler = MinMaxScaler()
    rms_scaled = scaler.fit_transform(rms_array)

    # ── Create sliding-window sequences ──
    sequences = create_sequences(rms_scaled, SEQ_LEN)
    X = torch.tensor(sequences, dtype=torch.float32, device=DEVICE)

    # ── Train LSTM Autoencoder ──
    model = LSTMAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(TRAIN_EPOCHS):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, X)
        loss.backward()
        optimizer.step()
        progress.progress(
            (epoch + 1) / TRAIN_EPOCHS,
            text=f"Training LSTM epoch {epoch + 1}/{TRAIN_EPOCHS} | loss: {loss.item():.6f}",
        )

    # ── Compute anomaly threshold (mean + 3 sigma) ──
    model.eval()
    with torch.no_grad():
        recon = model(X)
        mse_per_seq = torch.mean((X - recon) ** 2, dim=(1, 2)).cpu().numpy()
    threshold = float(np.mean(mse_per_seq) + 3 * np.std(mse_per_seq))

    # ── Persist to disk ──
    progress.progress(1.0, text="Saving model...")
    save_model(model, scaler, threshold, MODEL_DIR)
    progress.empty()

    return model, scaler, files, threshold


# ═══════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════
if start_btn:
    if not os.path.exists(data_path):
        st.sidebar.error("Data source path does not exist.")
        st.stop()

    status_text = st.sidebar.empty()
    status_text.info("Booting AI Core (PyTorch LSTM)...")

    # Handle forced retraining
    if force_retrain:
        init_system.clear()
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR)

    try:
        model, scaler, all_files, threshold = init_system(data_path)
    except Exception as exc:
        st.sidebar.error(f"Startup failed: {exc}")
        st.stop()

    model.to(DEVICE)
    model.eval()
    status_text.success(f"System Online | {DEVICE} | threshold: {threshold:.6f}")

    # ── Layout ──────────────────────────────────────────────────────
    col_time, col_rul = st.columns([2, 1])
    with col_time:
        st.caption("ONBOARD TIME (dataset timestamp)")
        time_placeholder = st.empty()
    with col_rul:
        st.caption("AI PREDICTION (RUL)")
        rul_placeholder = st.empty()

    st.divider()

    col_main, col_info = st.columns([3, 1])
    with col_main:
        st.subheader("HEALTH TREND (anomaly score vs alert limit)")
        st.caption("Green = anomaly score. Red dashed = alert limit from training baseline.")
        chart_placeholder = st.empty()

        st.subheader("BEARING HEALTH (per-channel anomaly)")
        st.caption("Individual reconstruction error per bearing channel.")
        bearing_placeholder = st.empty()

        st.subheader("SPECTRAL SIGNATURE (FFT)")
        st.caption("Vibration energy distribution by frequency.")
        spectrogram_placeholder = st.empty()

    with col_info:
        st.subheader("HOW IT WORKS")
        st.markdown(
            """
            <div class="metric-card">
                <b>LSTM Autoencoder</b> learns temporal patterns
                from healthy bearing vibration data.<br><br>
                <b>1)</b> RMS features extracted from 4 bearing channels.<br>
                <b>2)</b> Sequences of 30 consecutive readings fed to encoder.<br>
                <b>3)</b> Decoder reconstructs the sequence; high error = anomaly.<br>
                <b>4)</b> Threshold: mean + 3&sigma; of training errors.<br>
                <b>5)</b> Per-bearing breakdown shows which component degrades.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.subheader("DIAGNOSTIC LOG")
        log_placeholder = st.empty()

    # ── Inference loop ──────────────────────────────────────────────
    rms_buffer: deque = deque(maxlen=SEQ_LEN)
    trend_history: deque = deque(maxlen=window_size)
    plot_data: list[float] = []
    bearing_scores: list[list[float]] = []

    start_index = min(300, int(len(all_files) * 0.7))

    for i in range(start_index, len(all_files), 5):
        filename = all_files[i]
        filepath = os.path.join(data_path, filename)

        try:
            current_time = parse_timestamp(filename)
            time_placeholder.markdown(
                f'<div class="time-display">{current_time}</div>',
                unsafe_allow_html=True,
            )

            df_raw = pd.read_csv(filepath, sep="\t", header=None)
            n_channels = min(df_raw.shape[1], N_FEATURES)

            # RMS per channel
            rms_vals = np.sqrt((df_raw.iloc[:, :n_channels] ** 2).mean()).values
            if len(rms_vals) < N_FEATURES:
                rms_vals = np.pad(rms_vals, (0, N_FEATURES - len(rms_vals)))

            rms_scaled = scaler.transform(rms_vals.reshape(1, -1))[0]
            rms_buffer.append(rms_scaled)

            # Wait for buffer to fill
            if len(rms_buffer) < SEQ_LEN:
                rul_placeholder.markdown(
                    "<div class='rul-display' style='color: #94a3b8;'>CALIBRATING...</div>",
                    unsafe_allow_html=True,
                )
                log_placeholder.markdown(
                    f'<div class="metric-card">Buffering: {len(rms_buffer)}/{SEQ_LEN} readings</div>',
                    unsafe_allow_html=True,
                )
                time.sleep(speed / 1000)
                continue

            # ── LSTM inference ──
            seq = np.array(list(rms_buffer))  # (SEQ_LEN, 4)
            seq_tensor = torch.tensor(seq, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            with torch.no_grad():
                reconstructed = model(seq_tensor)

            errors = (seq_tensor - reconstructed).squeeze(0).cpu().numpy()  # (SEQ_LEN, 4)
            per_bearing_mse = np.mean(errors ** 2, axis=0)  # (4,)
            instant_loss = float(np.mean(per_bearing_mse))

            trend_history.append(instant_loss)
            current_trend = float(sum(trend_history) / len(trend_history))
            plot_data.append(current_trend)
            bearing_scores.append(per_bearing_mse.tolist())

            # ── RUL estimation ──
            rul_text = "CALCULATING..."
            rul_color = "#94a3b8"

            if len(plot_data) > 10:
                growth = current_trend - plot_data[-10]
                if growth > 1e-4:
                    steps_left = (threshold * 3 - current_trend) / (growth / 10)
                    hours_left = max((steps_left * 10) / 60, 0)
                    if hours_left > 240:
                        rul_text = "> 10 DAYS"
                        rul_color = "#22c55e"
                    else:
                        rul_text = f"{hours_left:.1f} HOURS"
                        rul_color = "#ef4444" if hours_left < 24 else "#f59e0b"
                else:
                    rul_text = "STABLE"
                    rul_color = "#22c55e"

            rul_placeholder.markdown(
                f"<div class='rul-display' style='color: {rul_color};'>{rul_text}</div>",
                unsafe_allow_html=True,
            )

            # ── Status + worst bearing ──
            if current_trend < threshold:
                status_cls, status_label = "status-ok", "NOMINAL"
            elif current_trend < threshold * 2:
                status_cls, status_label = "status-warn", "ADVISORY"
            else:
                status_cls, status_label = "status-crit", "CRITICAL"

            worst_idx = int(np.argmax(per_bearing_mse))
            worst_name = BEARING_NAMES[worst_idx]

            log_placeholder.markdown(
                f"""
                <div class="metric-card {status_cls}">
                    <b>STATUS: {status_label}</b><br>
                    Score: {current_trend:.6f} | Limit: {threshold:.6f}<br>
                    Worst: {worst_name} ({per_bearing_mse[worst_idx]:.6f})
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ── Health Trend chart ──
            fig_trend, ax_trend = plt.subplots(figsize=(10, 3), dpi=120)
            fig_trend.patch.set_facecolor("#070f1f")
            ax_trend.set_facecolor("#0b172f")
            ax_trend.plot(plot_data, color="#22c55e", lw=2.1, label="Anomaly Score")
            ax_trend.axhline(y=threshold, color="#ef4444", ls="--", lw=1.4, label="Alert Limit")
            ax_trend.set_xlabel("Step", color="#cbd5e1", fontsize=9)
            ax_trend.set_ylabel("Reconstruction Error", color="#cbd5e1", fontsize=9)
            y_max = max(max(plot_data), threshold) * 1.15
            ax_trend.set_ylim(0, y_max if y_max > 0 else 1)
            ax_trend.tick_params(colors="#cbd5e1", labelsize=9)
            for spine in ax_trend.spines.values():
                spine.set_color("#334155")
            ax_trend.grid(color="#1e293b", ls="--", lw=0.6, alpha=0.7)
            ax_trend.legend(loc="upper left", frameon=False, fontsize=8, labelcolor="#e2e8f0")
            chart_placeholder.pyplot(fig_trend, use_container_width=True)
            plt.close(fig_trend)

            # ── Per-Bearing chart ──
            if len(bearing_scores) > 1:
                bearing_colors = ["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"]
                fig_b, ax_b = plt.subplots(figsize=(10, 2.5), dpi=120)
                fig_b.patch.set_facecolor("#070f1f")
                ax_b.set_facecolor("#0b172f")
                arr = np.array(bearing_scores)
                for ch in range(min(n_channels, N_FEATURES)):
                    ax_b.plot(arr[:, ch], color=bearing_colors[ch], lw=1.4, label=BEARING_NAMES[ch])
                ax_b.set_xlabel("Step", color="#cbd5e1", fontsize=9)
                ax_b.set_ylabel("Channel MSE", color="#cbd5e1", fontsize=9)
                ax_b.tick_params(colors="#cbd5e1", labelsize=9)
                for spine in ax_b.spines.values():
                    spine.set_color("#334155")
                ax_b.grid(color="#1e293b", ls="--", lw=0.5, alpha=0.7)
                ax_b.legend(loc="upper left", frameon=False, fontsize=8, labelcolor="#e2e8f0")
                bearing_placeholder.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

            # ── FFT Spectrogram ──
            if i % 10 == 0:
                signal = df_raw[0].values
                freqs, amps = compute_fft(signal)
                fig_fft, ax_fft = plt.subplots(figsize=(8, 2.5), dpi=120)
                fig_fft.patch.set_facecolor("#070f1f")
                ax_fft.set_facecolor("#0b172f")
                ax_fft.plot(freqs, amps, color="#38bdf8", lw=0.9)
                freq_limit = min(5000, float(freqs[-1])) if len(freqs) else 5000
                ax_fft.set_xlim(0, freq_limit)
                y_max_fft = max(0.2, float(np.max(amps)) * 1.1) if len(amps) else 0.2
                ax_fft.set_ylim(0, y_max_fft)
                ax_fft.set_xlabel("Frequency (Hz)", color="#cbd5e1", fontsize=8)
                ax_fft.set_ylabel("Amplitude", color="#cbd5e1", fontsize=8)
                ax_fft.tick_params(colors="#cbd5e1", labelsize=8)
                for spine in ax_fft.spines.values():
                    spine.set_color("#334155")
                ax_fft.grid(color="#1e293b", ls="--", lw=0.5, alpha=0.7)
                spectrogram_placeholder.pyplot(fig_fft, use_container_width=True)
                plt.close(fig_fft)

            time.sleep(speed / 1000)

        except Exception as exc:
            log_placeholder.error(f"Processing halted near '{filename}': {exc}")
            break
