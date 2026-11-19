# # Matched filter visualization
# ---
# Walk through matched filtering and acceleration compensation for one noiseless coherent integration.


import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from radardef.radar_def import RadarDef
from radardef.radar_stations.eiscat.experiments import load_radar_code
from radardef.types import BoundParams, ExpDef
from scipy import fft

import hardtarget
from hardtarget.constants import Impl, ReceiverChainModel
from hardtarget.data_simulation import DRFSimParams, simulate_drf
from hardtarget.process.configuration import load_config_params

try:
    config = Path(__file__).parent.parent.absolute() / "cfg" / "sim_test.ini"
except NameError:
    config = Path.cwd() / "docs" / "examples" / "cfg" / "sim_test.ini"

# ## Simulate DRF data
# ---

# Exp
exp = ExpDef(
    name="sim",
    radar_frequency=929.6,
    t_ipp_usec=20000,
    t_samp_usec=1,
    rx_channels=["sim"],
    t_tx_start_usec=82,
    t_tx_end_usec=2002,
    t_rx_start_usec=0,
    t_rx_end_usec=20000,
    baud_length_usec=30,
    tx_channel="sim",
    t_cal_on_usec=19900.0,
    t_cal_off_usec=19997.0,
    code=load_radar_code("leo_bpark"),
    samples_per_file=12800000,
    fir_filter=ReceiverChainModel.b414d15_gaus,
)
range0 = 2_000_000.0  # Two-way path at integration start [m]
range_rate0 = -400.0  # Two-way range rate [m/s]
acceleration = 200.0  # Two-way range acceleration [m/s^2]


def apparent_range(receive_time):
    return range0 + range_rate0 * receive_time + 0.5 * acceleration * receive_time**2


duration_us = load_config_params(config).n_ipp * exp.t_ipp_usec
epoch_us = 1_445_511_612_800_000
bounds_params = BoundParams(ts_start_usec=epoch_us, ts_end_usec=epoch_us + duration_us)
tmp_sim_path = tempfile.TemporaryDirectory(suffix="_drf")
simulate_drf(
    output_path=Path(tmp_sim_path.name),
    range_function=apparent_range,
    sim_params=DRFSimParams(end_time_us=duration_us, target_end_time_us=duration_us),
    exp_def=exp,
    bounds_params=bounds_params,
    dtype=np.complex64,
)

# ## Setup process and access the data
# ---
# Create a process to get the correct process parameters
data = RadarDef().load_data(tmp_sim_path.name, exp_def=exp)
assert data is not None, "Could not load the simulated recording"
analyse_process = hardtarget.GMFProcess(config, data, impl=Impl.numpy)
pro_params = analyse_process.pro_params
cfg_params = analyse_process.cfg_params

# ## Matched filter calculation
# ---
# Select the grid points nearest the known range and acceleration to show a single GMF trial
range_ind = int(np.argmin(np.abs(pro_params.ranges - range0)))
coarse_ind, template_ind = divmod(range_ind, cfg_params.range_gate_sub_resolution)
lag = pro_params.rel_rgs[coarse_ind]
acc_ind = np.argmin(np.abs(pro_params.accelerations - acceleration))
trial_acceleration = pro_params.accelerations[acc_ind]
print(f"Trial two-way range: {pro_params.ranges[range_ind] * 1e-3:.3f} km")
print(f"Trial two-way acceleration: {trial_acceleration:.2f} m/s^2")

z = analyse_process.get_data(
    start_sample=0,
    read_length=pro_params.read_length,
    sub_resolution=cfg_params.range_gate_sub_resolution,
)
tx = z.tx[:, template_ind]
rx = z.rx[pro_params.il1_rx_window_indices + lag]
tx_power = np.sum(np.abs(z.tx) ** 2, axis=0)
tx_template = tx / np.sqrt(tx_power[template_ind])
decoded = rx * np.conj(tx_template)

# Sum matched samples in decimation blocks. Evaluate the acceleration phasor at
# the center time of each block on the RX timeline, including the IPP gaps.
frequency_decimation = cfg_params.frequency_decimation
rx_indices = pro_params.il0_rx_window_indices + lag
rx_times = rx_indices / (exp.sample_rate / pro_params.decimation)
block_times = rx_times.reshape(-1, frequency_decimation).mean(axis=1)
echo = decoded.reshape(-1, frequency_decimation).sum(axis=1)
phasors = np.exp(-1j * np.pi * (trial_acceleration * block_times**2) / exp.wavelength).astype(np.complex64)
corrected_echo = echo * phasors

# Scatter the decoded blocks onto their original time grid before the FFT.
fft_indices = rx_indices[::frequency_decimation] // frequency_decimation
fft_input = np.zeros(pro_params.decimated_read_length, dtype=np.complex64)
fft_input[fft_indices] = echo
power = np.abs(fft.fftshift(fft.fft(fft_input))) ** 2
fft_input[fft_indices] = corrected_echo
corrected_power = np.abs(fft.fftshift(fft.fft(fft_input))) ** 2
fft_freq = pro_params.fft_frequencies
expected_doppler = range_rate0 / exp.wavelength
print(f"Expected Doppler at integration start: {expected_doppler:.2f} Hz")
print(
    f"FFT peak before / after correction: {fft_freq[power.argmax()]:.2f} / "
    f"{fft_freq[corrected_power.argmax()]:.2f} Hz"
)

# ## Plot the stenciled and decoded signals
# ---

raw_time_ms = np.arange(pro_params.read_length) / exp.sample_rate * 1e3
raw_power = np.abs(z.ipp) ** 2
matched_rx = np.zeros(pro_params.read_length, dtype=bool)
matched_rx[rx_indices * pro_params.decimation] = True
other_rx = pro_params.rx_stencil & ~matched_rx
outside = ~(pro_params.tx_stencil | pro_params.rx_stencil)

fig, axes = plt.subplots(3, 1, layout="tight", figsize=(10, 10))
for mask, color, label in (
    (outside, "k", "Outside stencils"),
    (other_rx, "b", "Other RX samples"),
    (matched_rx, "g", "Matched RX samples"),
    (pro_params.tx_stencil, "r", "TX samples"),
):
    visible = mask & (raw_power > 0)
    axes[0].semilogy(raw_time_ms[visible], raw_power[visible], ".", color=color, label=label)
axes[0].set_title("Recorded TX and RX power")
axes[0].set_xlabel("Time since integration start [ms]")
axes[0].set_ylabel("Power [arb.]")
axes[0].legend()

# Show the first pulse in detail. The TX and RX waveforms are indexed on their matching window.
n_ipp = cfg_params.n_ipp
samples_per_pulse = tx.size // n_ipp
blocks_per_pulse = echo.size // n_ipp
pulse_times_ms = (rx_times[:samples_per_pulse] - rx_times[0]) * 1e3
axes[1].plot(pulse_times_ms, rx[:samples_per_pulse].real, "-g", label="RX")
axes[1].plot(pulse_times_ms, tx[:samples_per_pulse].real, "-r", alpha=0.6, label="TX")
axes[1].set_title("First pulse, aligned at the trial range")
axes[1].set_xlabel("Time within matching window [ms]")
axes[1].set_ylabel("Real voltage [arb.]")
axes[1].legend()

first_echo = echo[:blocks_per_pulse]
first_block_times_ms = (block_times[:blocks_per_pulse] - rx_times[0]) * 1e3
axes[2].plot(first_block_times_ms, first_echo.real, "-k", label="Real part")
axes[2].plot(first_block_times_ms, np.abs(first_echo), "--k", label="Magnitude")
axes[2].set_title("First pulse after code removal and decimation")
axes[2].set_xlabel("Time within matching window [ms]")
axes[2].set_ylabel("Decoded voltage [arb.]")
axes[2].legend()

# ## Compare before and after acceleration correction
# ---
# For the phase plot only, remove the known start Doppler and coherently sum each pulse.
# NOTE: filtered code transitions still produce dips in the magnitude of the decoded echo.

fig, axes = plt.subplots(2, 1, layout="tight", figsize=(10, 7))
pulse_midpoints_ms = block_times.reshape(n_ipp, -1).mean(axis=1) * 1e3
remove_start_doppler = np.exp(-2j * np.pi * expected_doppler * block_times)
for signal, color, label in ((echo, "k", "Before correction"), (corrected_echo, "b", "After correction")):
    pulse_sum = (signal * remove_start_doppler).reshape(n_ipp, -1).sum(axis=1)
    residual_phase = np.angle(pulse_sum * np.conj(pulse_sum[0]))
    axes[0].plot(pulse_midpoints_ms, residual_phase, "o", color=color, label=label)
axes[0].set_title("Pulse phase with the simulated start Doppler removed")
axes[0].set_xlabel("Time since integration start [ms]")
axes[0].set_ylabel("Phase relative to first pulse [rad]")
axes[0].legend()

# The IPP gaps produce secondary peaks separated by the pulse repetition frequency.
pulse_duration_s = (exp.t_tx_end_usec - exp.t_tx_start_usec) * 1e-6
band = np.abs(fft_freq - expected_doppler) <= 1 / pulse_duration_s
reference_power = max(power.max(), corrected_power.max())
axes[1].plot(fft_freq[band], power[band] / reference_power, "-k", label="Before correction")
axes[1].plot(fft_freq[band], corrected_power[band] / reference_power, "-b", label="After correction")
axes[1].axvline(expected_doppler, color="g", ls="--", label="Simulated start Doppler")
axes[1].set_title("Coherent Doppler spectrum")
axes[1].set_xlabel("Doppler [Hz]")
axes[1].set_ylabel("Relative power")
axes[1].legend()

plt.show()
tmp_sim_path.cleanup()
