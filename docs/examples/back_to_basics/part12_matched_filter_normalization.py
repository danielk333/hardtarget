# # Back to basics - Part 12: Matched-filter normalization
# ---
# A matched filter can find an echo's delay and Doppler, estimate its amplitude,
# and measure how well it matches the template. Amplitude and correlation use
# different normalizations of the same matched-filter output.
#
# ## Build the echo on the ADC grid
#
# Let $F_a$ be the analogue-to-digital converter (ADC) sample rate, $F_s$
# the recorded sample rate, and $D=F_a/F_s$ the decimation factor. The ADC index $k$
# starts at zero at the beginning of the read window. The reference pulse
# $u[k]$ starts at $D$ times `pulse_start`, takes values $+1$ or $-1$ during the
# code, and is zero elsewhere.
#
# For a delay $\tau$ in recorded samples and Doppler $f$ in Hz, the
# unit-amplitude echo before filtering and decimation is
#
# $$
# x_{\tau,f}[k]=u[k-D\tau]\exp(2\pi i f k/F_a).
# $$
#
# The delay shifts the code by $D\tau$ ADC samples. For simplicity we use
# integer values of $D\tau$, so adjacent trial delays differ by one ADC sample.
# The Doppler phase uses the sample time $k/F_a$ measured from the read origin.
#
# ## Filter and decimate
#
# Let $h[\ell]$ be the finite impulse response (FIR) tap at lag
# $\ell=0,\ldots,L-1$, where $L$ is the number of taps. Tap $\ell$ weights
# the echo sample $\ell$ ADC steps before the output index $k$.
#
# $$
# b_{\tau,f}[k]=\sum_{\ell=0}^{L-1}h[\ell]\,x_{\tau,f}[k-\ell].
# $$
#
# If we use two length-$D$ moving averages, we get a symmetric triangular FIR with
# $L=2D-1$ taps and group delay $d=(L-1)/2=D-1$ ADC samples. To produce $N$
# recorded samples, start at filtered index $d$ and keep every $D$th sample.
#
# $$
# s_{\tau,f}[n]=b_{\tau,f}[nD+d],\qquad n=0,\ldots,N-1.
# $$
#
# The $+d$ compensates for the filter delay, so output index $n$ represents time
# $nD/F_a=n/F_s$. With $D=16$ and $d=15$, we keep indices 15, 31, 47, and so on.
#
# The recorded voltage $y[n]$ contains an echo with unknown complex amplitude
# $A$ and additive noise $\epsilon[n]$. The unit-amplitude template has
# energy $E_{\tau,f}$ over the same window.
#
# $$
# y[n]=A s_{\tau,f}[n]+\epsilon[n],\\
# E_{\tau,f}=\sum_{n=0}^{N-1}|s_{\tau,f}[n]|^2.
# $$
#
# Let $M$ be the pulse duration in recorded-sample intervals. A unit-amplitude
# unfiltered pulse has sample-sum energy $M$. The ratio $g_{\tau,f}=E_{\tau,f}/M$
# is the energy gain of the receiver for this pulse. Opposite code signs
# cancel near transitions, and the delay determines where those transitions
# land on the decimation grid. Doppler also changes the phase across the taps.

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(23874)
sample_rate = 100_000.0  # F_s, in Hz
decimation = 16  # D, the ratio of ADC to recorded sample rates
adc_rate = sample_rate * decimation
read_samples = 512  # N, the number of recorded samples in the read
pulse_start = 16  # Reference pulse onset in recorded samples, before adding delay
samples_per_baud = 2  # Recorded samples per code element
code = rng.choice([-1.0, 1.0], size=32)  # A random binary code
pulse_samples = code.size * samples_per_baud
amplitude = 1.7 * np.exp(0.4j)  # Magnitude 1.7 and phase 0.4 radians
true_power = abs(amplitude) ** 2
coarse_delay = 32  # Whole-sample delay around which we search
true_delay = coarse_delay + 5 / decimation  # Five additional ADC samples
true_frequency = 4 * sample_rate / read_samples

# Two causal moving averages make the FIR taps h with unit DC gain.
boxcar = np.ones(decimation) / decimation
fir = np.convolve(boxcar, boxcar)
filter_delay = (fir.size - 1) // 2
adc_times = np.arange(read_samples * decimation) / adc_rate


def unit_echo(delay, frequency):
    """ADC-sample a delayed code, apply Doppler, filter, and decimate."""
    # Convert the onset and delay to an ADC index.
    first = pulse_start * decimation + round(delay * decimation)
    adc_signal = np.zeros(adc_times.size, dtype=complex)
    pulse = np.repeat(code, samples_per_baud * decimation)

    doppler_pulse = pulse * np.exp(2j * np.pi * frequency * adc_times[first : first + pulse.size])
    adc_signal[first : first + pulse.size] = doppler_pulse

    # The convolution will add (fir.size - 1) samples
    filtered = np.convolve(adc_signal, fir, mode="full")
    # Take N samples at indices filter_delay + n * decimation
    stop = filter_delay + read_samples * decimation
    return filtered[filter_delay:stop:decimation]


# Sweep in one-ADC-sample steps from two recorded samples before the coarse
# delay up to three samples after it, excluding the upper endpoint.
delays = coarse_delay + np.arange(-2 * decimation, 3 * decimation) / decimation
# One zero-Doppler template per column. The first search uses a noiseless echo.
zero_doppler = np.column_stack([unit_echo(delay, 0) for delay in delays])
zero_energy = np.sum(abs(zero_doppler) ** 2, axis=0)

# Compare the sample-sum energy at zero Doppler and at the echo's Doppler.
# Doppler is applied before filtering. The lower panel
# shows the small energy difference between the two curves.
doppler_energy = np.array([np.sum(abs(unit_echo(delay, true_frequency)) ** 2) for delay in delays])
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5), constrained_layout=True)
axes[0].plot(delays, zero_energy, label="0 Hz")
axes[0].plot(delays, doppler_energy, "--", label=f"{true_frequency:g} Hz")
axes[0].set_ylabel("Template energy")
axes[0].legend(title="Doppler")
axes[1].plot(delays, doppler_energy - zero_energy)
axes[1].set(xlabel="Delay [output samples]", ylabel="Difference $E_{f=f_0} - E_{f=0}$ energy")

signal = amplitude * unit_echo(true_delay, true_frequency)

# ## Two-stage matched filter: code decoding and FFT
#
# The first stage multiplies by the conjugate TX model. The second searches
# Doppler with an FFT. We normalize their output using the model's energy.
#
# When phase rotation across the filter is small, we can use
# $s_{\tau,f}[n]\simeq p_\tau[n]\exp(2\pi i f n/F_s)$, with
# $p_\tau=s_{\tau,0}$. Multiplication by the conjugate code removes its phase
# reversals, and an FFT searches the remaining frequency. For trial delay
# $\tau$, $C_\tau[m]$ is the complex matched-filter sum at FFT bin $m$.
#
# $$
# C_\tau[m]=\sum_{n=0}^{N-1} y[n]p_\tau[n]^*
#             \exp(-2\pi i mn/N).
# $$
#
# The bin spacing is $F_s/N$. NumPy's forward FFT gives this unscaled sum [^1].
# With zero padding, the bin spacing is $F_s/N_{\rm FFT}$, where
# $N_{\rm FFT}$ is the padded length. The template energy is unchanged.
#
# Dividing $|C_\tau[m]|^2$ by $E_{\tau,0}$ puts the delay trials on the same
# energy scale.
# Here Doppler is small compared with the receiver bandwidth and lies on an
# FFT bin. Use frequency refinement for sub-bin accuracy, as in Part 11.
#
# [^1]: NumPy. Discrete Fourier Transform, implementation details
#     and normalization. https://numpy.org/doc/stable/reference/routines.fft.html

# Rows are recorded samples and columns are trial delays. Broadcast the
# data down every column and transform along the time axis.
decoded = signal[:, None] * zero_doppler.conj()
spectrum = np.fft.fft(decoded, axis=0)
# The score now has Doppler bins in its rows and trial delays in its columns.
fft_score = abs(spectrum) ** 2 / zero_energy[None, :]


frequency_index, delay_index = np.unravel_index(np.argmax(fft_score), fft_score.shape)
frequencies = np.fft.fftfreq(read_samples, d=1 / sample_rate)  # d here is the sample interval
estimated_frequency = frequencies[frequency_index]
print(f"Doppler: {estimated_frequency:.3f} Hz, true: {true_frequency:.3f} Hz")

# Sort the Doppler bins and the corresponding score rows for plotting.
order = np.argsort(frequencies)
fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
heatmap = ax.pcolormesh(delays, frequencies[order], fft_score[order, :], shading="auto")
ax.plot(delays[delay_index], estimated_frequency, "kx", label="FFT peak")
ax.set(xlabel="Delay [output samples]", ylabel="Doppler [Hz]", ylim=(-5000, 5000))
ax.legend()
fig.colorbar(heatmap, ax=ax, label="Coherent detection score")

# ## Evaluate the final filtered model at the detected Doppler
#
# Rebuild the templates at the Doppler found by the FFT using the ADC model
# above. Applying Doppler before filtering includes the receiver's frequency
# response in the final projection and template energy.
#
# Let $y$ be the data over the read window, $s$ a trial template in that
# window, and $As$ the modeled echo with unknown complex amplitude $A$.
# The superscript $H$ denotes conjugate transpose, so $C=s^H y$ is the inner
# product and $E=s^H s>0$ is the template energy. Expand the squared residual
# to see how it depends on $A$.
#
# $$
# \begin{aligned}
# \|y-As\|^2
# &=(y - As)^H (y - As)\\
# &=\|y\|^2 - (As)^H y - y^H A s + \|As\|^2\\
# &=\|y\|^2-2\operatorname{Re}(A y^H s)+|A|^2 s^H s\\
# &=\|y\|^2-2\operatorname{Re}(A C^*)+|A|^2E\\
# &=\|y\|^2-2\operatorname{Re}(A^* C)+|A|^2E.
# \end{aligned}
# $$
#
# To complete the square in $A$, expand $E|A-C/E|^2$.
#
# $$
# E\left|A-\frac{C}{E}\right|^2
# =E|A|^2-2\operatorname{Re}(A^*C)+\frac{|C|^2}{E}.
# $$
#
# Substitute for $E|A|^2-2\operatorname{Re}(A^*C)$ in the residual.
#
# $$
# \|y-As\|^2
# =\|y\|^2-\frac{|C|^2}{E}+E\left|A-\frac{C}{E}\right|^2.
# $$
#
# The last term vanishes at the best-fit amplitude $\widehat A=C/E$.
# The detection score $Q$ is the reduction in residual energy relative to
# the no-echo model $A=0$.
#
# $$
# Q=\|y\|^2-\|y-\widehat A s\|^2=\frac{|C|^2}{E}.
# $$
#
# All delay trials here use the same $y$. Maximizing $Q$ therefore minimizes
# the fitted residual. So wa can search directly with $Q$, then recover $\widehat A$
# from the winning template. With a unit-energy template $v=s/\sqrt E$,
# the coherent output is $Z=v^H y=C/\sqrt E$, so $Q=|Z|^2$.

# Hold Doppler fixed and reselect the delay using the rebuilt templates.
templates = np.column_stack([unit_echo(delay, estimated_frequency) for delay in delays])

# E
energies = np.sum(abs(templates) ** 2, axis=0)

# C
correlations = templates.conj().T @ signal

# Q = |C|^2 / E
scores = abs(correlations) ** 2 / energies
best = np.argmax(scores)
estimated_delay = delays[best]
energy = energies[best]
unit_template = templates[:, best] / np.sqrt(energy)
z = np.vdot(unit_template, signal)
estimated_amplitude = z / np.sqrt(energy)
print(f"Delay: {estimated_delay:.4f} samples, true: {true_delay:.4f}")
print(f"Amplitude: {estimated_amplitude}, true: {amplitude}")

# ## Recover input power
#
# The template $s$ is the receiver output for unit amplitude at the ADC
# input. The fitted amplitude $\widehat A$ therefore estimates the echo
# amplitude before filtering and decimation. Square its magnitude to
# estimate the input power during the pulse.
#
# $$
# \widehat P_{\rm input}=|\widehat A|^2
# =\frac{|C|^2}{E^2}=\frac{|Z|^2}{E}=\frac{Q}{E}.
# $$
#
# For a matching noiseless echo, $Q=|A|^2 E=|A|^2 M g$. Dividing by the
# pulse length $M$ gives $g|A|^2$, which still varies with the receiver's
# energy gain. Divide by the actual template energy $E$ at the estimated
# delay and Doppler to undo that gain.

matched_energy = abs(z) ** 2
input_power = matched_energy / energy
uncorrected_power = matched_energy / pulse_samples
print(f"Input power: {input_power:.6f}; true: {true_power:.6f}")
print(f"Without loss compensation: {uncorrected_power:.6f}")

# ## Normalize correlation separately
#
# Let $\rho$ be the magnitude of the normalized complex inner product. Its
# square is the fraction $Q/\|y\|^2$ of the data energy "explained" by the fit.
#
# $$
# \rho=\frac{|s^H y|}{\sqrt{(s^H s)(y^H y)}}
#      =\frac{|Z|}{\|y\|},\qquad
# |s^H y|^2\le(s^H s)(y^H y)\quad\Longrightarrow\quad 0\le\rho\le1.
# $$
#
# Where Cauchy-Schwarz gives the bound. A noiseless match has $\rho=1$ for any
# nonzero complex amplitude $A$. Both norms use the full recorded window,
# with the same samples for every trial delay. However, zero energy makes the
# correlation undefined.

rho = abs(correlations) / np.sqrt(energies * np.vdot(signal, signal).real)
np.testing.assert_allclose(estimated_amplitude, amplitude, atol=1e-12)
np.testing.assert_allclose(rho[best], 1, atol=1e-12)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axes[0].plot(frequencies[order], fft_score[order, delay_index])
axes[0].axvline(true_frequency, color="tab:red", ls="--", label="True Doppler")
axes[0].set(xlim=(-5000, 5000), xlabel="Frequency [Hz]", ylabel="Coherent detection score")
axes[0].legend()
axes[1].plot(delays, np.clip(rho, 0, 1))  # Clip floating-point roundoff to avoid confusion
axes[1].axvline(true_delay, color="tab:red", ls="--")
axes[1].set(xlabel="Delay [output samples]", ylabel="Correlation magnitude", ylim=(0, 1.05))

# Now, if we move the target across one output sample, and see how using the different
# objectives would change when we match directly on the target.
# Here the true input amplitude stays fixed while the observed energy fluctuates.

fractional_delays = np.arange(decimation) / decimation
naive_powers, corrected_powers, matched_rho, wrong_rho = [], [], [], []
for fraction in fractional_delays:
    # Look up the column for this delay in the wider search grid.
    index = np.flatnonzero(np.isclose(delays, coarse_delay + fraction))[0]
    echo = amplitude * templates[:, index]
    output = np.vdot(templates[:, index], echo) / np.sqrt(energies[index])
    naive_powers.append(abs(output) ** 2 / pulse_samples)
    corrected_powers.append(abs(output) ** 2 / energies[index])
    echo_energy = np.vdot(echo, echo).real
    matched_rho.append(abs(output) / np.sqrt(echo_energy))
    wrong_rho.append(abs(np.vdot(templates[:, best], echo)) / np.sqrt(energy * echo_energy))

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), constrained_layout=True)
axes[0].plot(fractional_delays, naive_powers, "o-", label="Detection energy / pulse length")
axes[0].plot(fractional_delays, corrected_powers, "o-", label="Filtering losses compensated")
axes[0].axhline(true_power, color="tab:red", ls="--", label="True input power")
axes[0].set_ylabel("Input-equivalent power")
axes[0].legend()
axes[1].plot(fractional_delays, matched_rho, "o-", label="Correct delay model")
axes[1].plot(fractional_delays, wrong_rho, "o-", label="One fixed delay model")
axes[1].set(xlabel="Fractional delay [output samples]", ylabel="Correlation magnitude", ylim=(0, 1.05))
axes[1].legend()

# ## Noise bias in the power estimate
#
# If we add independent circular Gaussian noise after decimation for this example,
# each quadrature has standard deviation $\sigma$, the complex noise
# power is $P_{\rm noise}=\mathbb E|\epsilon[n]|^2=2\sigma^2$. For a fixed correct
# unit-energy template, the expected output noise power is also $P_{\rm noise}$.
# The ratio of signal to noise power at that output is the coherent SNR.
# Let $\widehat P_{\rm input}$ be the noise-corrected input power estimate.
#
# $$
# \mathbb E|Z|^2=|A|^2E+P_{\rm noise},\\
# \widehat P_{\rm input}=\frac{|Z|^2-P_{\rm noise}}{E},\\
# {\rm SNR}_{\rm coherent}=\frac{|A|^2E}{P_{\rm noise}}.
# $$
#
# These are fixed-template expectations. Selecting a maximum over noisy
# hypotheses introduces an additional selection bias. For non-circular output noise
# with covariance $\Sigma$, replace $P_{\rm noise}$ by $v^H\Sigma v$. ADC noise passed
# through the receiver can be non-circular! Noise subtraction belongs in the
# power estimate, while the observed correlation uses the original data energy
# to preserve its bound. Note: a finite-sample power estimate may be negative!

sigma = 0.1
noise_power = 2 * sigma**2
trials = 2000
# Each column contains one noise realization over the N samples.
noise = sigma * (rng.normal(size=(read_samples, trials)) + 1j * rng.normal(size=(read_samples, trials)))
noisy_echoes = signal[:, None] + noise
outputs = unit_template.conj() @ noisy_echoes
noisy_power = (abs(outputs) ** 2 - noise_power) / energy
noisy_rho = abs(outputs) / np.sqrt(np.sum(abs(noisy_echoes) ** 2, axis=0))
print(f"Mean noise-corrected power: {noisy_power.mean():.6f}; true: {true_power:.6f}")
print(f"Observed noisy correlation range: {noisy_rho.min():.3f} to {noisy_rho.max():.3f}")

# ## In summary
#
# 1. For each trial, model the filtered echo $s$ for unit input amplitude.
#    Keep its energy $E$ and normalize the template to unit energy.
#
#    $$
#    E=s^H s,\qquad v=\frac{s}{\sqrt E}.
#    $$
#
# 2. Match the data $y$ against the templates. Find the delay and Doppler
#    that maximize the detection score $Q$.
#
#    $$
#    Z=v^H y,\qquad Q=|Z|^2.
#    $$
#
# 3. Use $Z$ and $E$ from the best match. For white noise, estimate
#    the mean power per sample $P_{\rm noise} = 2 \sigma^2$ from echo-free data.
#
#    $$
#    \begin{aligned}
#    \text{Input power} \quad \widehat P_{\rm input}
#      &=\frac{|Z|^2-P_{\rm noise}}{E},\\
#    \text{Coherent SNR} \quad \widehat{\mathrm{SNR}}_{\rm coherent}
#      &=\frac{|Z|^2}{P_{\rm noise}}-1,\\
#    \text{Normalized correlation magnitude} \quad \rho
#      &=\frac{|Z|}{\|y\|}.
#    \end{aligned}
#    $$

plt.show()
