# # Simulated Tx signal
# ---
# In the cases when there is no tx signal available the tx signal can be modeled. From the metadata of the
# measurement the tx signal code is available, using this we can model the signal.

import numpy as np
from matplotlib import pyplot as plt

from hardtarget.constants import ReceiverChainModel
from hardtarget.data_simulation.receiver_chain import get_reciver_chain
from hardtarget.data_simulation.tx_model import tx_signal_model
from hardtarget.target_estimation.phase_transition_solvers import (
    fit_transition,
    phase_transition_model,
    receiver_impulse_response,
)

# First we define a simple code
# ```
#   ‾‾‾‾‾|  |‾‾| |‾| |‾
#        |__|  |_| |_|
# ```

code = np.array(
    [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
    dtype=np.float64,
)


# Lets say we have a ipp with 56 samples, we want to read all of them and we start at 0. We should then get
# a signal similar to the one we inserted, but decimated. The source of the signal has a baud length of 12 us,
# but we want to sample the signal at 6 us, thus we will oversample it. On top of that we also include the fir
# filter to simulate the true sent signal.

t_samp_usec = 6
baud_length_usec = 12

# MUs 6 us receiver model uses a six-stage CIC decimating by 30, followed
# by a four-tap boxcar decimating by 4 (20 MHz input, total decimation 120).
fir_filter = ReceiverChainModel.mu2004
tx_samples = len(code) * int(baud_length_usec / t_samp_usec)
tx = tx_signal_model(
    code=code,
    baud_length_usec=baud_length_usec,
    t_samp_usec=t_samp_usec,
    start_samp=0,
    ipp_samps=tx_samples,
    read_length=tx_samples,
    filt=fir_filter,
    bandwidth=1e6,
)

fig, ax = plt.subplots()
(ls,) = ax.plot(np.real(tx))
ax.plot(np.imag(tx), c=ls.get_color(), ls="--")

# Now in some cases we want to increase the resolution of the signal, to do this *sub_resolution* is
# introduced. With sub resolution alternative tx signals are simulated for the samples between the "real"
# samples. In the example below we set the subresolution to 4, meaning we will get additional data from each
# 0.25 decimal inbetween each sample:

example_sub_resolution = 4
tx = tx_signal_model(
    code=code,
    baud_length_usec=baud_length_usec,
    t_samp_usec=t_samp_usec,
    start_samp=tx_samples * 0.5,
    ipp_samps=tx_samples * 10,
    read_length=tx_samples * 2,
    sub_resolution=example_sub_resolution,
    filt=fir_filter,
    bandwidth=1e6,
)
fig, axes = plt.subplots(2, 1)
for ind in range(tx.shape[1]):
    axes[0].plot(np.real(tx[:, ind]), label=f"Sub step: {ind}")
    axes[1].plot(np.real(tx[:, ind]))
#
axes[0].legend()
axes[0].set_title(f"Simulated TX Signal, subresolution: {example_sub_resolution}")
axes[1].set_xlim((tx_samples * 0.5, tx_samples * 0.5 + baud_length_usec / t_samp_usec * 1.5))
axes[1].set_title("Window view")

tx = tx_signal_model(
    code=code,
    baud_length_usec=baud_length_usec,
    t_samp_usec=t_samp_usec,
    start_samp=tx_samples * 0.5,
    ipp_samps=tx_samples * 10,
    read_length=tx_samples * 2,
    sub_resolution=20,
    filt=fir_filter,
    bandwidth=None,
)
fig, axes = plt.subplots(2, 1)
for ind in range(tx.shape[1]):
    axes[0].plot(np.real(tx[:, ind]), label=f"Sub step: {ind}")

code_normalization = np.sqrt(np.real(np.sum(tx * np.conj(tx), axis=0)))
axes[1].plot(np.arange(tx.shape[1]), code_normalization)
axes[0].legend()
axes[0].set_title(f"Simulated TX Signal, subresolution: {example_sub_resolution}")
axes[1].set_title("Sub step")

# Model three samples around a rising transition. Coordinates and fitted
# offsets are in output samples
receiver = get_reciver_chain(fir_filter)
impulse = receiver_impulse_response(receiver)
transition = phase_transition_model(impulse, receiver.decimation)
transition_samples = np.arange(-1, 2)
offsets = np.linspace(0, 1, 201)

fig, ax = plt.subplots()
for sample in transition_samples:
    ax.plot(offsets, transition(sample + receiver.delay - offsets), label=f"Sample {sample:g}")
ax.set(xlabel="Transition offset [output samples]", ylabel="Normalized amplitude")
ax.legend()
ax.grid()

# Generate the observations through the actual receiver chain, including ADC
# sampling, filtering and decimation. These offsets are known delays,
# not a fitted template grid.
transition_start = 5
adc_offsets = np.arange(receiver.decimation + 1) / receiver.decimation
observations = np.empty((adc_offsets.size, transition_samples.size))
for index in range(adc_offsets.size):
    adc_signal = np.full(10 * receiver.decimation, -1, dtype=np.complex128)
    adc_signal[transition_start * receiver.decimation + index :] = 1
    recorded = receiver.model(adc_signal)
    observations[index] = recorded[transition_start + transition_samples].real

rng = np.random.default_rng(124)
phase_rad = 0.23
noise_sigma = 0.1
true_index = round(0.4 * receiver.decimation)
true_offset = adc_offsets[true_index]
noise = noise_sigma * (rng.normal(size=3) + 1j * rng.normal(size=3))
noisy_signal = np.exp(1j * phase_rad) * observations[true_index] + noise
# Use the known phase here to isolate transition timing.

points = (noisy_signal * np.exp(-1j * phase_rad)).real
response_samples = transition_samples + receiver.delay
estimated_offset, offset_variance = fit_transition(
    points, transition, sample_indices=response_samples, variances=np.full(3, noise_sigma**2)
)
print(f"True transition offset: {true_offset:.6f} output samples")
print(f"Fitted offset: {estimated_offset:.6f}, statistical sigma: {np.sqrt(offset_variance):.6f}")

fig, axes = plt.subplots(2, 1, figsize=(9, 7))
objective = np.sum((transition(response_samples[:, None] - offsets) - points[:, None]) ** 2, axis=0)
axes[0].plot(offsets, objective)
axes[0].axvline(true_offset, color="tab:red", label="True offset")
axes[0].axvline(estimated_offset, color="tab:green", label="Fitted offset")
axes[0].set(xlabel="Transition offset [output samples]", ylabel="Sum of squared errors")
axes[0].legend()
axes[1].plot(transition_samples, observations[true_index], "o", label="Receiver output")
axes[1].plot(transition_samples, points, "x", label="Noisy observations")
axes[1].plot(transition_samples, transition(response_samples - estimated_offset), ".-", label="Fit")
axes[1].set(xlabel="Output sample", ylabel="Normalized amplitude")
axes[1].legend()
fig.tight_layout()

plt.show()
