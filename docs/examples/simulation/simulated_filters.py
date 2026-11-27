import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from hardtarget.data_simulation import receiver_chain
from hardtarget.target_estimation.phase_transition_solvers import fit_transition, phase_transition_model

parser = argparse.ArgumentParser(
    description="Calculate an impulse response from an EISCAT FIR definition file."
)
parser.add_argument("firpar_file", type=Path, help="path to the .fir file")
parser.add_argument(
    "p_dtau",
    type=float,
    help="time step of the interpolated response, in microseconds",
)
args = parser.parse_args()

colors = ["tab:blue", "tab:orange", "tab:green"]
offset_limits = (0, 1)

impresp, t0, taps, decimation = receiver_chain.get_impresp(
    args.firpar_file,
    args.p_dtau,
    do_plot=True,
)


response = phase_transition_model(taps, decimation)
n = np.arange(taps.size)


t = np.linspace(n[0], n[-1], 1000)
fig, ax = plt.subplots()
ax.plot(t, response(t / decimation), "-", c=colors[0], label="Interpolation")
ax.plot(n, response.y, "o", c=colors[0], label="Filter output")
ax.set(
    xlabel="Sample (@ input sample rate)",
    ylabel="Amplitude",
    title="Interpolated filter step response",
)
ax.legend()
ax.grid()
plt.show()

num = 100
offsets = np.linspace(-1, 1, num)

rng = np.random.default_rng(124)
sig_n = 0.1
true_offset = 0.4
# Convert samples around the compensated transition to causal coordinates.
group_delay = (taps.size - 1) / (2 * decimation)
samples = np.arange(-1, 2) + group_delay
f0 = response(samples - true_offset)
# The phase is assumed known, so only the in-phase noise enters the fit.
syn_data = f0 + rng.normal(scale=sig_n, size=samples.size)
estimated_offset, _ = fit_transition(syn_data, response, offset_limits, samples)

fig, ax = plt.subplots()
objective = np.sum((response(samples[:, None] - offsets) - syn_data[:, None]) ** 2, axis=0)
ax.plot(offsets, objective)
ax.axvline(true_offset, c="r", label="True offset")
ax.set(
    xlabel="Trial offset [samples]",
    ylabel="Sum of squared errors",
    title="Transition-fit objective",
)
ax.legend()
ax.grid()

print(f"True offset {true_offset:.3f}, fitted offset {estimated_offset:.3f} samples")


fig, ax = plt.subplots()
for ind, sample in enumerate(samples):
    ax.plot(offsets, response(sample - offsets), label=f"Sample {ind - 1:+d}", c=colors[ind])
    ax.plot(true_offset, f0[ind], "o", c=colors[ind], label="True offset/signal")
    ax.plot(true_offset, syn_data[ind], "x", c=colors[ind], label="Noisy signal")
ax.axvline(estimated_offset, c="g", label="Estimated offset")
ax.set(
    xlabel="Transition offset [samples]",
    ylabel="Amplitude",
    title="Transition samples and fitted offset",
)
ax.grid()
ax.legend()


def run_est(mc_num, sig_num, true_n, all_samps=True):
    """Estimate mean absolute offset errors with a Monte Carlo simulation."""
    sigs = np.linspace(0.1, 0.5, sig_num)
    true_offsets = np.linspace(*offset_limits, true_n)
    pbar = tqdm(total=sig_num * true_n * mc_num)
    fit_samples = samples if all_samps else samples[1:2]

    res_mat = np.full((len(sigs), true_n), np.nan, dtype=np.float64)
    for si, sig_n in enumerate(sigs):
        est_offset = np.empty((true_n, mc_num), dtype=np.float64)
        for ind, true_offset in enumerate(true_offsets):
            clean = response(fit_samples - true_offset)
            for mci in range(mc_num):
                points = clean + rng.normal(scale=sig_n, size=fit_samples.size)
                est_offset[ind, mci], _ = fit_transition(points, response, offset_limits, fit_samples)
                pbar.update()

        res_mat[si, :] = np.mean(np.abs(est_offset - true_offsets[:, None]), axis=1)
    pbar.close()
    return sigs, true_offsets, res_mat.T


sig_num = 10
true_n = 40
mcn = 100
sigs_3, true_offsets_3, res_mat_3 = run_est(mcn, sig_num, true_n)
sigs_1, true_offsets_1, res_mat_1 = run_est(mcn, sig_num, true_n, all_samps=False)

color_limits = {
    "vmin": min(res_mat_3.min(), res_mat_1.min()),
    "vmax": max(res_mat_3.max(), res_mat_1.max()),
}
fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, constrained_layout=True)
for ax, sigs, true_offsets, errors, title in zip(
    axes,
    (sigs_3, sigs_1),
    (true_offsets_3, true_offsets_1),
    (res_mat_3, res_mat_1),
    ("Three transition samples", "One transition sample"),
):
    mesh = ax.pcolormesh(
        sigs,
        true_offsets,
        errors,
        shading="auto",
        **color_limits,
    )
    ax.set(
        xlabel="Noise standard deviation",
        ylabel="True offset [samples]",
        title=title,
    )

fig.suptitle("Monte Carlo offset-estimation error")
fig.colorbar(mesh, ax=axes, label="Mean absolute error [samples]")


plt.show()
print(f"impresp = {np.array2string(np.asarray(impresp), separator=', ')}")
print(f"t0 = {t0}")
print(f"taps = {np.array2string(taps, separator=', ')}")
print(f"decimation = {decimation}")
