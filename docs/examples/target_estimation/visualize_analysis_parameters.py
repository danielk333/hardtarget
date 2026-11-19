# # Visualisation of analysis parameters

import matplotlib.pyplot as plt
import numpy as np
from radardef.radar_stations.mu.experiments import mu_exp

from hardtarget.constants import AnalysisMethod, Impl, TargetEstimationMethod
from hardtarget.process.configuration import compute_process_params, get_tx_window
from hardtarget.target_estimation.gmf.types import GMFCfgParams

# The experiment definition and analysis settings determine the stencils.
exp = mu_exp
rx_first = exp.t_rx_start_usec // exp.t_samp_usec
cfg = GMFCfgParams(n_ipp=1, min_range_gate=rx_first, max_range_gate=-1, range_gate_sub_resolution=5)
pro = compute_process_params(
    exp, cfg, AnalysisMethod.target_estimation, TargetEstimationMethod.fgmf, Impl.numpy
)

# Extract the range gates

t = np.arange(pro.read_length, dtype=np.float64) / exp.sample_rate
t_ipp = np.arange(exp.ipp_samps, dtype=np.float64) / exp.sample_rate
rgs_t = np.zeros_like(t)
tx_first, tx_stop = get_tx_window(exp, cfg)
rx_ipp_start = cfg.ipp_offset * exp.ipp_samps
gate_indices = rx_ipp_start + tx_first + pro.range_gates[:: pro.decimation]
rgs_t[gate_indices] = 0.5

# Extract RX samples

rx_stop = int(exp.t_rx_end_usec / exp.t_samp_usec)
all_rx = np.zeros_like(t_ipp)
all_rx[rx_first:rx_stop] = 0.75
vline_st = dict(ls="--", alpha=0.5)

# Mark the tx and rx start and end for each ipp

fig, ax = plt.subplots()
for ind in range(pro.read_length // exp.ipp_samps):
    ax.axvline((tx_first + exp.ipp_samps * ind) / exp.sample_rate, c="r", **vline_st)
    ax.axvline((tx_stop + exp.ipp_samps * ind) / exp.sample_rate, c="r", **vline_st)

    ax.axvline((exp.t_rx_start_usec + exp.t_ipp_usec * ind) * 1e-6, c="b", **vline_st)
    ax.axvline((exp.t_rx_end_usec + exp.t_ipp_usec * ind) * 1e-6, c="b", **vline_st)

    if exp.t_cal_on_usec is not None and exp.t_cal_off_usec is not None:
        ax.axvline((exp.t_cal_on_usec + exp.t_ipp_usec * ind) * 1e-6, c="g", **vline_st)
        ax.axvline((exp.t_cal_off_usec + exp.t_ipp_usec * ind) * 1e-6, c="g", **vline_st)

    dt = exp.t_ipp_usec * ind * 1e-6
    ax.plot(t_ipp + dt, all_rx, "-c")

ax.set_title("Stencils")
ax.set_xlabel("Time [s]")

# Plot rx and tx stencil, this is which samples from the whole ipp that represents the rx and tx signal

fig1, ax1 = plt.subplots()
ax1.plot(t, pro.rx_stencil, "-b", label="RX stencil")
ax1.plot(t, pro.tx_stencil, "-r", label="TX stencil")

# Plot all rx samples

ax1.plot(t_ipp, all_rx, "-c", label="RX")

# Plot range gates

ax1.plot(t, rgs_t, ".g", label="Range-gates")
ax1.plot(t, rgs_t, "-g", alpha=0.5)

# Mark the tx and rx start and end.

ax1.axvline(tx_first / exp.sample_rate, c="r", **vline_st)
ax1.axvline(tx_stop / exp.sample_rate, c="r", **vline_st)
ax1.axvline(exp.t_rx_start_usec * 1e-6, c="b", **vline_st)
ax1.axvline(exp.t_rx_end_usec * 1e-6, c="b", **vline_st)

# mark calibration if available

if exp.t_cal_on_usec is not None and exp.t_cal_off_usec is not None:
    ax1.axvline(exp.t_cal_on_usec * 1e-6, c="m", **vline_st)
    ax1.axvline(exp.t_cal_off_usec * 1e-6, c="m", **vline_st)
ax1.set_xlim(0, exp.t_ipp_usec * 1e-6)
ax1.set_title("Stencils - single")
ax1.legend()
ax1.set_xlabel("Time [s]")
plt.show()
