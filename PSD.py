# audio_filter_analysis_local.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, firwin, lfilter
from scipy.fft import fft, fftfreq
from datetime import datetime
import os

# ----------------- CONFIG -----------------
# Ganti path ini kalau perlu (atau tetap pakai file dialog)
FILE_PATH = r"C:/Users/MyBook Hype AMD/Downloads/Data Sensor KY 038.xlsx"

# Filter parameters (ubah sesuai kebutuhan)
# Karena kamu pilih opsi A (pakai data yg ada), default Fs akan dihitung otomatis
DEFAULT_FS = None   # if auto-detection fails, set e.g. 2 or 200
FIR_CUTOFF = None   # in Hz; if None we'll pick Fs/10 as default
FIR_ORDER = 101
IIR_ORDER = 4
IIR_CUTOFF = None   # in Hz

SAVE_PLOTS = True
OUT_FOLDER = "filter_results"

# -------------- LOAD & CLEAN ----------------
print("Membaca file:", FILE_PATH)
df = pd.read_excel(FILE_PATH, header=None, dtype=str)

# Drop totally empty rows
df = df.dropna(how='all')

# Try to locate timestamp column in col 0 (if it looks like time) and numeric data in others
# Convert everything except possible timestamp column to numeric, coercing errors to NaN
possible_time = df.iloc[:, 0].astype(str).str.strip()
is_time_like = False
time_series = None

# Heuristic: check first column for time-like strings (contain ':' or look like datetime)
if possible_time.str.contains(':').any() or possible_time.str.match(r'\d{2}:\d{2}:\d{2}').any():
    try:
        # try parse as time (hh:mm:ss[.ms]) — some rows might be non-parseable
        parsed = pd.to_datetime(possible_time, errors='coerce')
        if parsed.notna().sum() >= max(2, len(parsed)*0.1):  # if some parse success
            is_time_like = True
            time_series = parsed.dropna().reset_index(drop=True)
            print("Detected timestamp column (col 0).")
    except Exception:
        is_time_like = False

# If first column is timestamp, drop it from numeric data; else treat all columns as numeric
if is_time_like:
    numeric_df = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
else:
    numeric_df = df.apply(pd.to_numeric, errors='coerce')

# Drop any fully-NaN rows
numeric_df = numeric_df.dropna(how='all')
if numeric_df.shape[0] == 0:
    raise SystemExit("Gagal menemukan data numerik di file. Pastikan file Excel berisi angka.")

# Flatten numeric values row-major order into 1D array
values = numeric_df.values.flatten()
values = values[~np.isnan(values)].astype(float)
print("Total sampel numerik ditemukan:", len(values))

# ----------------- DETERMINE FS -----------------
Fs = DEFAULT_FS
if is_time_like and time_series is not None:
    # We only have timestamps per row (each row contains many samples). We need estimate per-sample delta.
    # If each row contains M samples, assume they are taken uniformly within the row interval.
    samples_per_row = numeric_df.shape[1]
    # compute median delta between consecutive parsed timestamps (in seconds)
    deltas = (time_series.diff().dt.total_seconds()).dropna()
    if len(deltas) > 0:
        median_row_interval = deltas.median()
        if median_row_interval > 0:
            Fs = samples_per_row / median_row_interval
            print(f"Estimated sampling rate from timestamps: samples/row={samples_per_row}, row interval median={median_row_interval:.4f}s -> Fs≈{Fs:.2f} Hz")
else:
    # No timestamps parsed; attempt to auto guess from your known data packing:
    # if file has N rows and M columns we can guess sampling rate if user had said earlier
    print("Tidak menemukan timestamp kolom. Fs akan diambil default (if DEFAULT_FS provided).")

if Fs is None:
    # fallback: choose a conservative low Fs so firwin cutoff is valid
    Fs = 2.0
    print("Fs tidak terdeteksi; menggunakan fallback Fs =", Fs)

# set default cutoffs if None
if FIR_CUTOFF is None:
    FIR_CUTOFF = min(0.45*(Fs/2), max(0.5, Fs/10))  # reasonable default: 1/10 of Fs (bounded)
if IIR_CUTOFF is None:
    IIR_CUTOFF = FIR_CUTOFF

print(f"Final sampling rate (Fs) = {Fs:.3f} Hz")
print(f"FIR cutoff = {FIR_CUTOFF:.3f} Hz, IIR cutoff = {IIR_CUTOFF:.3f} Hz")

# ---------- DESIGN FILTERS & FILTER SIGNAL -----------
# Ensure cutoff below Nyquist
nyq = Fs / 2.0
if not (0 < FIR_CUTOFF < nyq):
    raise SystemExit(f"Invalid FIR cutoff {FIR_CUTOFF} Hz for Fs={Fs} Hz (Nyquist={nyq} Hz). Set DEFAULT_FS or cutoff manually.")
if not (0 < IIR_CUTOFF < nyq):
    raise SystemExit(f"Invalid IIR cutoff {IIR_CUTOFF} Hz for Fs={Fs} Hz (Nyquist={nyq} Hz).")

# FIR (use normalized freq = cutoff/nyq for firwin)
from scipy.signal import firwin
fir_coeff = firwin(FIR_ORDER, FIR_CUTOFF/nyq, window='hamming')
filtered_fir = lfilter(fir_coeff, 1.0, values)

# IIR (Butterworth)
b, a = butter(IIR_ORDER, IIR_CUTOFF/nyq, btype='low')
# use filtfilt for zero-phase if signal length sufficient
try:
    filtered_iir = filtfilt(b, a, values)
except Exception:
    # fallback to causal filter
    filtered_iir = lfilter(b, a, values)

# -------------- FFT / SPECTRUM -----------------
N = len(values)
Ts = 1.0 / Fs
freqs = fftfreq(N, Ts)[:N//2]
fft_raw = np.abs(fft(values))[:N//2]
fft_fir = np.abs(fft(filtered_fir))[:N//2]
fft_iir = np.abs(fft(filtered_iir))[:N//2]

# --------------- PLOTTING -----------------------
if SAVE_PLOTS and not os.path.exists(OUT_FOLDER):
    os.makedirs(OUT_FOLDER)

# Time axis
t = np.arange(N) * Ts

def save_and_show(fig, name):
    if SAVE_PLOTS:
        path = os.path.join(OUT_FOLDER, name + ".png")
        fig.savefig(path, dpi=200, bbox_inches='tight')
        print("Saved plot:", path)
    plt.show()

# Plot raw
fig1 = plt.figure(figsize=(10,4))
plt.plot(t, values)
plt.title("Sinyal Asli (time domain)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
save_and_show(fig1, "raw_time")

# FIR time
fig2 = plt.figure(figsize=(10,4))
plt.plot(t, filtered_fir)
plt.title("Sinyal setelah FIR (time domain)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
save_and_show(fig2, "fir_time")

# IIR time
fig3 = plt.figure(figsize=(10,4))
plt.plot(t, filtered_iir)
plt.title("Sinyal setelah IIR (time domain)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
save_and_show(fig3, "iir_time")

# FFT raw
fig4 = plt.figure(figsize=(10,4))
plt.plot(freqs, fft_raw)
plt.title("Spektrum - raw")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
save_and_show(fig4, "raw_fft")

# FFT FIR
fig5 = plt.figure(figsize=(10,4))
plt.plot(freqs, fft_fir)
plt.title("Spektrum - FIR")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
save_and_show(fig5, "fir_fft")

# FFT IIR
fig6 = plt.figure(figsize=(10,4))
plt.plot(freqs, fft_iir)
plt.title("Spektrum - IIR")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.grid(True)
save_and_show(fig6, "iir_fft")

# Comparison in time domain
fig7 = plt.figure(figsize=(10,4))
plt.plot(t, values, label="Raw", alpha=0.9)
plt.plot(t, filtered_fir, label="FIR", alpha=0.8)
plt.plot(t, filtered_iir, label="IIR", alpha=0.8)
plt.legend()
plt.title("Perbandingan Raw vs FIR vs IIR")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid(True)
save_and_show(fig7, "comparison_time")

# Optionally save filtered signals back to Excel
out_df = pd.DataFrame({
    "raw": values,
    "fir": filtered_fir,
    "iir": filtered_iir
})
out_excel_path = os.path.join(OUT_FOLDER, "filtered_signals.xlsx")
out_df.to_excel(out_excel_path, index=False)
print("Filtered signals saved to:", out_excel_path)

print("Selesai.")
