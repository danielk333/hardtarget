"""Analyse the range and range rate of one radar pulse.

The measured echo is matched against sub-sample transmit-pulse templates. A
precision orbit file is used to get the expected range and range-rate for comparison.
NumPy GMF processing of the same pulse and individual TX/RX phase flips provide
separate range/range-rate estimates.
"""

from __future__ import annotations

import argparse
import datetime as dt
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import radardef
from matplotlib import pyplot as plt
from radardef.types import BeamType, EiscatUHFLocation
from radardef.types.types import ExpDef
from scipy import constants
from scipy.fft import fft, fftfreq, fftshift
from spacecoords import interpolation
from tqdm import tqdm

from hardtarget import plotting
from hardtarget.constants import Impl
from hardtarget.data_simulation.receiver_chain import get_reciver_chain
from hardtarget.data_simulation.tx_model import match_pulse_code, tx_modulation_model, tx_signal_model
from hardtarget.process.configuration import get_tx_window
from hardtarget.process.utils import aligned_ipp_bounds
from hardtarget.target_estimation.dtft_solvers import dtft_solve
from hardtarget.target_estimation.gmf.gmf_process import GMFProcess
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.target_estimation.phase_transition_solvers import (
    fit_transition,
    phase_transition_model,
    receiver_impulse_response,
)
from hardtarget.target_estimation.types import MFOutArgs
from hardtarget.types import Bounds
from hardtarget.utils.time_conversion import time_interval_to_sample_bound, ts_from_str

DEFAULT_START_TIME = "2024-07-04T10:21:17.500"
DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"


@dataclass(frozen=True)
class OrbitReference:
    """Expected two-way range and range rate at one IPP."""

    r: float
    v: float


@dataclass(frozen=True)
class PulseEstimate:
    """Best matched-filter result, with TX-referenced range and frequency

    Window indices correspond to the original RX coordinates
    """

    r: float
    v: float
    frequency: float
    power: npt.NDArray[np.float64]
    frequencies: npt.NDArray[np.float64]
    range_gates: npt.NDArray[np.float64]
    template: npt.NDArray[np.complex128]
    echo: npt.NDArray[np.complex128]
    template_index: int
    range_index: int
    tx_reference_delay_samples: float = 0.0
    tx_reference_frequency: float = 0.0


@dataclass(frozen=True)
class PulseData:
    """Signals and indices for diagnostic plots."""

    signal: npt.NDArray[np.complex128]
    rx: npt.NDArray[np.complex128]
    tx: npt.NDArray[np.complex128]
    templates: npt.NDArray[np.complex128]
    measured_templates: npt.NDArray[np.complex128]
    range_start: int
    tx_start: int
    tx_end: int
    tx_position: float


@dataclass(frozen=True)
class PhaseFlipEstimate:
    """Two-way ranges from phase flips and their linear fit."""

    r: float
    r_sigma: float
    envelope_range_rate: float
    envelope_range_rate_sigma: float
    tx_frequency: float
    times: npt.NDArray[np.float64]
    ranges: npt.NDArray[np.float64]
    range_sigmas: npt.NDArray[np.float64]
    used: npt.NDArray[np.bool_]
    fitted_ranges: npt.NDArray[np.float64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_file", type=Path, help="Radar data file")
    parser.add_argument("orbit_file", type=Path, help="Sentinel precision orbit EOF file")
    parser.add_argument("--start-time", default=DEFAULT_START_TIME, help="UTC ISO timestamp")
    parser.add_argument("--duration", type=float, default=2.5, help="Analysis interval in seconds")
    parser.add_argument("--ipp-index", type=int, default=14, help="IPP relative to the analysis interval")
    parser.add_argument("--offset", type=int, default=0, help="File sample index of experiment sample zero")
    parser.add_argument(
        "--tx-delay",
        type=float,
        default=0.0,
        help="TX position relative to ExpDef, in fractional recorded samples (positive means later)",
    )
    parser.add_argument("--min-range-gate", type=int, default=5500)
    parser.add_argument("--max-range-gate", type=int, default=7700)
    parser.add_argument("--sub-resolution", type=int, default=15, help="Templates per range sample")
    parser.add_argument("--radar-frequency-mhz", type=float, default=927.2)
    parser.add_argument(
        "--template",
        choices=("model", "measured"),
        default="model",
        help="Use an analytic or interpolated measured transmit pulse",
    )
    parser.add_argument(
        "--code-source",
        choices=("detected", "sequence"),
        default="detected",
        help="Detect the pulse code or take it from the experiment sequence",
    )
    parser.add_argument("--rti", action="store_true", help="Include a range-time-intensity plot")
    parser.add_argument(
        "--diagnostics",
        choices=("summary", "full"),
        default="full",
        help="Plot the summary only or all signal/template diagnostics",
    )
    parser.add_argument("--output-dir", type=Path, help="Save figures to this directory")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive figures")
    return parser.parse_args()


def parse_datetime(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, DATETIME_FORMAT).replace(tzinfo=dt.timezone.utc)


def load_orbit(path: Path, start: dt.datetime, end: dt.datetime) -> interpolation.Legendre8:
    """Load orbit states surrounding the requested observation."""
    epochs: list[float] = []
    states: list[list[float]] = []
    for osv in ET.parse(path).getroot().findall(".//OSV"):
        utc = osv.findtext("UTC")
        if utc is None:
            continue
        epoch = parse_datetime(utc.removeprefix("UTC="))
        if start <= epoch <= end:
            epochs.append(epoch.timestamp())
            states.append([float(osv.findtext(key, "nan")) for key in ("X", "Y", "Z", "VX", "VY", "VZ")])

    if len(epochs) < 9:
        raise ValueError(f"Orbit file contains only {len(epochs)} usable states around the observation")
    return interpolation.Legendre8(states=np.asarray(states, dtype=np.float64).T, t=np.asarray(epochs))


def orbit_references(
    radar: radardef.EiscatUHF,
    orbit: interpolation.Legendre8,
    epochs: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:

    def measurements(enu: npt.NDArray[np.float64]) -> tuple[npt.NDArray, npt.NDArray]:
        one_way_range = np.linalg.norm(enu[:3], axis=0)
        one_way_rate = -np.sum(enu[:3] * enu[3:], axis=0) / one_way_range
        return 2 * one_way_range, 2 * one_way_rate

    state = orbit.get_state(epochs)
    enu = radar.enu(state)
    ranges, _ = measurements(enu)
    state = orbit.get_state(epochs + 0.5 * ranges / constants.c)
    return measurements(radar.enu(state))


def select_code(
    tx: npt.NDArray[np.complex128],
    exp_def: ExpDef,
    sequence_index: int,
    source: str,
) -> int:
    """Select the code used to construct the matching template."""
    sequence_index %= exp_def.code.shape[0]
    if source == "sequence":
        return sequence_index
    matches = match_pulse_code(
        tx_signal=tx,
        codes=exp_def.code,
        baud_length_usec=exp_def.baud_length_usec,
        t_samp_usec=exp_def.t_samp_usec,
        ipp_t_usec=exp_def.ipp_samps * exp_def.t_samp_usec,
    )
    detected = int(np.argmax(matches))
    print(f"Code index: {detected} detected, {sequence_index} expected from sequence")
    return detected


def make_templates(
    signal: npt.NDArray[np.complex128],
    exp_def: ExpDef,
    code_index: int,
    count: int,
    source: str,
    tx_delay: float = 0.0,
) -> npt.NDArray[np.complex128]:
    tx_start, tx_end = get_tx_window(
        exp_def, GMFCfgParams(tx_delay=tx_delay, range_gate_sub_resolution=count)
    )
    if source == "measured":
        # Interpolate before cropping!
        stencil = np.zeros(signal.size, dtype=bool)
        stencil[tx_start:tx_end] = True
        return tx_modulation_model(
            signal,
            stencil,
            sub_resolution=count,
            filt=exp_def.fir_filter,
        )[stencil]
    elif source == "model":
        return tx_signal_model(
            code=exp_def.code[code_index],
            baud_length_usec=exp_def.baud_length_usec,
            t_samp_usec=exp_def.t_samp_usec,
            ipp_samps=exp_def.ipp_samps,
            read_length=signal.size,
            start_samp=exp_def.t_tx_start_usec / exp_def.t_samp_usec + tx_delay,
            sub_resolution=count,
            bandwidth=None,
            filt=exp_def.fir_filter,
        )[tx_start:tx_end]
    else:
        raise ValueError(f"{source} dont exist yo")


def estimate_pulse_phase_flips(
    data: PulseData,
    impulse_response: npt.NDArray[np.float64],
    detected_range_gate: int,
    code: npt.NDArray[np.float64],
    exp_def: ExpDef,
    matched_frequency: float,
    template_source: str,
    matched_reference_frequency: float = 0.0,
    max_transition_amplitude: float = np.inf,
) -> PhaseFlipEstimate:
    """Fit three samples at each transition, then fit their propagation delays.

    Methods from Markkanen et al. (2013)

    The three-point forward fit is the same as in `examples/simulation/simulated_filters.py`.
    """
    sample_rate = float(exp_def.sample_rate)
    decimation = get_reciver_chain(exp_def.fir_filter).decimation
    samples_per_baud = round(exp_def.baud_length_usec / exp_def.t_samp_usec)
    code_samples = np.repeat(code, samples_per_baud)[: data.tx.size]

    times = np.arange(data.tx.size) / sample_rate
    echo_start = data.tx_start + detected_range_gate - data.range_start
    echo = data.rx[echo_start : echo_start + data.tx.size]

    # Down-going flips are converted to the rising-step orientation.
    response = phase_transition_model(impulse_response, decimation)
    response_delay = np.sum(np.arange(impulse_response.size) * impulse_response) / decimation

    # Three samples are numbered 0, 1, 2. The observed transition center is
    # near sample 1, and we can add one sample on either side to better constrain the inversion.
    offset_limits = (-response_delay, 2 - response_delay)
    margin = int(np.ceil(impulse_response.size / decimation)) + 1

    # This is candidate method to determine the TX pulse frequency offset
    # TODO: this should be moved into the package
    plateaus = transition_mask(
        code, samples_per_baud, data.tx.size, data.tx_position - data.tx_start, margin=margin
    )
    # TX is already near baseband. Search offsets that rotate the phase by
    # at most half a cycle across the span of the usable TX samples
    sample_indices = np.flatnonzero(plateaus)
    if sample_indices.size < 2:
        raise ValueError("At least two TX plateau samples are needed to estimate frequency offset")
    half_width_hz = sample_rate / (2 * (sample_indices[-1] - sample_indices[0]))
    _, tx_frequency, _ = dtft_solve(
        data.tx[plateaus] * code_samples[plateaus],
        sample_rate,
        (-half_width_hz, half_width_hz),
        sample_indices=sample_indices,
    )
    # if we got matched filter frequency (i.e. doppler) using the observed tx we already compensated for tx drift,
    # so we add tx frequency to get back the actual frequency that the rx pulse has (not doppler!)
    # but if we used the simulated pulse we compensate with that pulses frequency (usually = 0)
    rx_frequency = matched_frequency + (
        tx_frequency if template_source == "measured" else matched_reference_frequency
    )

    def normalize_envelope(
        signal: npt.NDArray[np.complex128],
        frequency: float,
        amplitude_droop: npt.NDArray[np.float64] | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        baseband = signal * np.exp(-2j * np.pi * frequency * times)
        amplitude = np.mean(baseband[plateaus] * code_samples[plateaus])

        if amplitude_droop is None:
            coefficients = np.polynomial.polynomial.polyfit(
                times[plateaus], (baseband / amplitude * code_samples).real[plateaus], 1
            )
            amplitude_droop = np.polynomial.polynomial.polyval(times, coefficients)
        amplitude = np.mean(baseband[plateaus] / amplitude_droop[plateaus] * code_samples[plateaus])
        normalized = baseband / amplitude

        # Circular complex noise has equal I/Q variances. Off-transition Q
        # estimates the component noise without counting the code sidelobes.
        component_variance = np.var(normalized.imag[plateaus], ddof=2)
        return (
            normalized.real / amplitude_droop,
            component_variance / amplitude_droop**2,
            amplitude_droop,
        )

    tx_envelope, tx_variance, droop = normalize_envelope(data.tx, tx_frequency)
    rx_envelope, rx_variance, _ = normalize_envelope(echo, rx_frequency, droop)
    flips = np.flatnonzero(np.diff(code) != 0) + 1

    def flip_times(
        envelope: npt.NDArray[np.float64], variances: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        locations = np.full(flips.size, np.nan)
        timing_variances = np.full(flips.size, np.nan)
        used = np.zeros(flips.size, dtype=bool)
        samples = np.arange(3)

        for index, flip in enumerate(flips):
            # find the samples for the transition
            boundary = flip * samples_per_baud
            candidates = np.arange(max(0, boundary - margin), min(envelope.size, boundary + margin + 1))
            center = candidates[np.argmin(np.abs(envelope[candidates]))]
            if center == 0 or center == envelope.size - 1 or abs(envelope[center]) > max_transition_amplitude:
                continue
            sample_indices = center - 1 + samples

            # invert out the transition offset
            points = code[flip] * envelope[sample_indices]
            offset, variance = fit_transition(
                points, response, offset_limits, variances=variances[sample_indices]
            )
            if not np.isfinite(offset) or not np.isfinite(variance):
                continue
            locations[index] = (center - 1 + offset) / sample_rate
            timing_variances[index] = variance / sample_rate**2
            used[index] = True

        return locations, timing_variances, used

    tx_times, tx_time_variances, tx_used = flip_times(tx_envelope, tx_variance)
    rx_times, rx_time_variances, rx_used = flip_times(rx_envelope, rx_variance)
    propagation_time = detected_range_gate / sample_rate
    ranges = constants.c * (propagation_time + rx_times - tx_times)
    range_variances = constants.c**2 * (rx_time_variances + tx_time_variances)
    scattering_times = data.tx_start / sample_rate + (propagation_time + rx_times + tx_times) / 2
    used = tx_used & rx_used & np.isfinite(ranges) & (range_variances > 0)
    if np.count_nonzero(used) < 2:
        raise ValueError(f"Only {np.count_nonzero(used)} paired phase flips have valid three-sample fits")

    # The fit uses reflection times (see eq. 11 in Markkanen)
    # Evaluate it for transmission at the integration start
    reference_time = propagation_time / 2
    theory = np.column_stack((np.ones(flips.size), scattering_times - reference_time))
    inverse_sigmas = 1 / np.sqrt(range_variances[used])
    weighted_theory = theory[used] * inverse_sigmas[:, None]
    coarse_range = constants.c * propagation_time
    parameters = np.linalg.lstsq(
        weighted_theory,
        (ranges[used] - coarse_range) * inverse_sigmas,
        rcond=None,
    )[0]
    covariance = np.linalg.inv(weighted_theory.T @ weighted_theory)
    return PhaseFlipEstimate(
        r=float(coarse_range + parameters[0]),
        r_sigma=float(np.sqrt(covariance[0, 0])),
        envelope_range_rate=float(-parameters[1]),
        envelope_range_rate_sigma=float(np.sqrt(covariance[1, 1])),
        tx_frequency=float(tx_frequency),
        times=scattering_times,
        ranges=ranges,
        range_sigmas=np.sqrt(range_variances),
        used=used,
        fitted_ranges=coarse_range + theory @ parameters,
    )


def plot_phase_flips(
    flips: PhaseFlipEstimate, reference: OrbitReference, matched: PulseEstimate
) -> plt.Figure:
    """plot each transitions range, uncertainty, and residual."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    axes[1].sharex(axes[0])
    t_ms = flips.times * 1e3
    axes[0].plot(t_ms, flips.ranges - reference.r, ".", color="0.6", label="All paired flips")
    axes[0].errorbar(
        t_ms[flips.used],
        (flips.ranges - reference.r)[flips.used],
        yerr=flips.range_sigmas[flips.used],
        fmt=".",
        label="Accepted flips, 1 sigma",
    )
    axes[0].plot(t_ms, flips.fitted_ranges - reference.r, label="Weighted linear fit")
    axes[0].axhline(0, color="tab:red", ls="--", label="Orbit range at reference epoch")
    axes[0].set(ylabel="Two-way range minus orbit reference [m]", title="Ranges from individual phase flips")
    axes[0].legend()
    axes[1].errorbar(
        t_ms[flips.used],
        (flips.ranges - flips.fitted_ranges)[flips.used],
        yerr=flips.range_sigmas[flips.used],
        fmt=".",
    )
    axes[1].axhline(0, color="#808080", ls="--")
    axes[1].set(xlabel="Scattering time from integration start [ms]", ylabel="Linear-fit residual [m]")
    axes[2].errorbar(
        [0],
        [flips.envelope_range_rate],
        yerr=[flips.envelope_range_rate_sigma],
        fmt="o",
        capsize=5,
        label=f"Flip migration: {flips.envelope_range_rate:.1f} +/- {flips.envelope_range_rate_sigma:.1f} m/s",
    )
    axes[2].axhline(matched.v, color="tab:orange", ls=":", label=f"MF Doppler: {matched.v:.3f} m/s")
    axes[2].axhline(reference.v, color="tab:red", ls="--", label=f"Orbit: {reference.v:.3f} m/s")
    axes[2].set(
        xticks=[], ylabel="Two-way range rate [m/s]", title="Single-pulse range-rate comparison (1 sigma)"
    )
    axes[2].legend()
    return fig


def estimate_pulse(
    rx: npt.NDArray[np.complex128],
    templates: npt.NDArray[np.complex128],
    min_range_gate: int,
    max_range_gate: int,
    sample_rate: float,
    carrier: float,
    tx_reference: PulseEstimate | None = None,
) -> PulseEstimate:
    """Search range offsets and estimate Doppler at every offset."""
    # normalize template before comparing matched-filter outputs
    # TODO: this is maybe the thing we will change in GMF - if we do, change here to!
    templates = templates / np.sqrt(np.sum(np.abs(templates) ** 2, axis=0))[None, :]
    count = templates.shape[1]
    base_gates = np.arange(min_range_gate, max_range_gate - templates.shape[0] + 1)
    tx_delay_samples = 0.0 if tx_reference is None else tx_reference.r * sample_rate / constants.c
    tx_frequency = 0.0 if tx_reference is None else tx_reference.frequency

    range_gates = (base_gates[:, None] + np.arange(count)[None, :] / count).ravel() - tx_delay_samples
    fft_length = 2 ** (int(np.log2(templates.shape[0])) + 2)
    fft_frequencies = fftshift(fftfreq(fft_length, d=1.0 / sample_rate))
    bin_width = fft_frequencies[1] - fft_frequencies[0]
    power = np.empty(range_gates.size, dtype=np.float64)
    frequencies = np.empty_like(power)

    with tqdm(total=range_gates.size, desc="Matching pulse", unit="template") as progress:
        for range_index, _ in enumerate(base_gates):
            echo = rx[range_index : range_index + templates.shape[0]]
            for offset_index in range(count):
                index = range_index * count + offset_index
                decoded = echo * np.conj(templates[:, offset_index])
                spectrum = fftshift(fft(decoded, n=fft_length))
                peak = int(np.argmax(np.abs(spectrum)))
                power[index], frequencies[index], _ = dtft_solve(
                    decoded_signal=decoded,
                    sample_rate=sample_rate,
                    freq_bracket=(
                        fft_frequencies[peak] - bin_width,
                        fft_frequencies[peak] + bin_width,
                    ),
                )
                progress.update()

    best = int(np.argmax(power))
    # Both observables must use the same TX reference. With a modeled pulse,
    # the independent fit to observed TX supplies its delay and phase slope.
    frequencies -= tx_frequency
    base_index, offset_index = divmod(best, count)
    echo = rx[base_index : base_index + templates.shape[0]]
    return PulseEstimate(
        r=float(range_gates[best] * constants.c / sample_rate),
        v=float(frequencies[best] * constants.c / carrier),
        frequency=float(frequencies[best]),
        power=power,
        frequencies=frequencies,
        range_gates=range_gates,
        template=np.asarray(templates[:, offset_index], dtype=np.complex128),
        echo=np.asarray(echo, dtype=np.complex128),
        template_index=offset_index,
        range_index=base_index,
        tx_reference_delay_samples=tx_delay_samples,
        tx_reference_frequency=tx_frequency,
    )


def normalized(signal: npt.NDArray[np.complex128]) -> npt.NDArray[np.complex128]:
    scale = np.max(np.abs(signal))
    return signal / scale if scale else signal


def plot_gmf_comparison(
    estimate: PulseEstimate,
    reference: OrbitReference,
    gmf_ranges: npt.NDArray[np.float64],
    gmf: MFOutArgs,
    sample_rate: float,
    carrier: float,
) -> plt.Figure:
    """Compare searches using the example's TX reference"""
    ranges = gmf_ranges - estimate.tx_reference_delay_samples * constants.c / sample_rate
    rates = gmf.range_rate_grid[0] - estimate.tx_reference_frequency * constants.c / carrier
    power_peak = int(np.argmax(gmf.mf_response_grid[0]))
    snr_peak = int(np.argmax(gmf.snr_grid[0]))

    pwr_db = np.full_like(estimate.power, np.nan)
    pwr_db = 10 * np.log10(estimate.power[estimate.power > 0])
    _mf = gmf.mf_response_grid[0]
    gmf_db = np.full_like(_mf, np.nan)
    gmf_db = 10 * np.log10(_mf[_mf > 0])

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9), constrained_layout=True)
    axes[0].plot(
        estimate.range_gates * constants.c / sample_rate * 1e-3,
        pwr_db,
        label="Example",
    )
    axes[0].plot(
        ranges * 1e-3,
        gmf_db,
        linestyle="--",
        label="NumPy GMF",
    )
    axes[1].plot(
        estimate.range_gates * constants.c / sample_rate * 1e-3,
        estimate.frequencies * constants.c / carrier,
        label="Example",
    )
    axes[1].plot(ranges * 1e-3, rates, linestyle="--", label="NumPy GMF")
    axes[1].axhline(reference.v, color="tab:red", linestyle="--", label="Orbit rate")
    axes[2].plot(ranges * 1e-3, gmf.snr_grid[0], label="NumPy GMF SNR")
    for axis in axes:
        axis.axvline(reference.r * 1e-3, color="tab:red", linestyle="--", label="Orbit range")
        axis.axvline(ranges[power_peak] * 1e-3, color="tab:orange", linestyle=":", label="GMF power peak")
        axis.axvline(ranges[snr_peak] * 1e-3, color="tab:green", linestyle="-.", label="GMF SNR peak")
        axis.legend()
    axes[0].set(ylabel="Matched power (dB)", title="Same pulse and TX reference: example vs NumPy GMF")
    axes[1].set_ylabel("Two-way range rate (m/s)")
    axes[2].set(xlabel="Two-way range (km)", ylabel="SNR (linear)")
    return fig


def plot_diagnostics(
    estimate: PulseEstimate,
    reference: OrbitReference,
    sample_rate: float,
    carrier: float,
    code: npt.NDArray[np.floating],
    samples_per_baud: int,
    template_tx_start: float,
) -> list[plt.Figure]:
    """Create summary plots for the range search and best match."""
    ranges_km = estimate.range_gates * constants.c * 1e-3 / sample_rate
    best = int(np.argmax(estimate.power))

    fig_summary, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    axes[0].plot(ranges_km, 10 * np.log10(np.maximum(estimate.power, np.finfo(float).tiny)))
    axes[0].axvline(reference.r * 1e-3, color="tab:red", linestyle="--", label="Orbit reference")
    axes[0].scatter(
        ranges_km[best], 10 * np.log10(estimate.power[best]), color="tab:orange", zorder=3, label="Estimate"
    )
    axes[0].set(xlabel="Two-way range (km)", ylabel="Matched power (dB)", title="Sub-sample range search")
    axes[0].legend()
    rates = estimate.frequencies * constants.c / carrier
    axes[1].plot(ranges_km, rates, linewidth=1)
    axes[1].axhline(reference.v, color="tab:red", linestyle="--", label="Orbit reference")
    axes[1].scatter(ranges_km[best], rates[best], color="tab:orange", zorder=3, label="Estimate")
    axes[1].set(xlabel="Two-way range (km)", ylabel="Range rate (m/s)", title="Doppler estimate")
    axes[1].legend()

    fft_length = 2 ** (int(np.log2(estimate.echo.size)) + 2)
    spectrum = fftshift(fft(estimate.echo * np.conj(estimate.template), n=fft_length))
    spectrum_frequencies = (
        fftshift(fftfreq(fft_length, d=1.0 / sample_rate)) - estimate.tx_reference_frequency
    )
    axes[2].plot(spectrum_frequencies * 1e-3, np.abs(spectrum), color="tab:purple")
    axes[2].axvline(estimate.frequency * 1e-3, color="tab:orange", linestyle="--")
    axes[2].set(xlabel="Doppler frequency (kHz)", ylabel="Magnitude", title="Decoded echo spectrum")

    template_frequency = estimate.frequency + estimate.tx_reference_frequency
    phase = np.exp(-2j * np.pi * template_frequency * np.arange(estimate.echo.size) / sample_rate)
    compensated = normalized(estimate.echo * phase)
    template = normalized(estimate.template)
    mask = transition_mask(code, samples_per_baud, template.size, template_tx_start)
    masked_samples = np.flatnonzero(~mask)

    fig_match, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(template.real, label="Template I", color="tab:blue")
    axes[0].plot(compensated.real, label="Echo I", color="tab:orange", alpha=0.8)
    axes[0].plot(
        masked_samples,
        template.real[~mask],
        ".",
        color="tab:red",
        label="Masked transitions",
    )
    axes[1].plot(template.imag, label="Template Q", color="tab:blue")
    axes[1].plot(compensated.imag, label="Echo Q", color="tab:orange", alpha=0.8)
    axes[1].plot(
        masked_samples,
        template.imag[~mask],
        ".",
        color="tab:red",
        label="Masked transitions",
    )

    axes[0].set_title("Best template and Doppler-compensated echo")
    axes[1].set_xlabel("Sample")
    for axis in axes:
        axis.set_ylabel("Normalized amplitude")
        axis.legend(loc="upper right")
    return [fig_summary, fig_match]


def plot_signal_chain(
    template: npt.NDArray[np.complex128],
    echo: npt.NDArray[np.complex128],
    doppler: float,
    sample_rate: float,
    title: str,
) -> plt.Figure:
    """Show the template multiplication and Doppler compensation step by step."""
    doppler_phasor = np.exp(-2j * np.pi * doppler * np.arange(echo.size) / sample_rate)
    compensated = echo * doppler_phasor
    decoded = echo * np.conj(template)
    compensated_decoded = compensated * np.conj(template)
    template_norm = normalized(template)

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 9), constrained_layout=True)
    fig.suptitle(title)

    axes[0].plot(template_norm.real, "--", color="tab:blue", label="Template I")
    axes[0].plot(template_norm.imag, "--", color="tab:red", label="Template Q")
    axes[0].plot(normalized(echo).real, color="tab:blue", alpha=0.65, label="Echo I")
    axes[0].plot(normalized(echo).imag, color="tab:red", alpha=0.65, label="Echo Q")
    axes[0].set_title("Template and raw echo")

    axes[1].plot(template_norm.real, "--", color="tab:blue", label="Template I")
    axes[1].plot(template_norm.imag, "--", color="tab:red", label="Template Q")
    axes[1].plot(normalized(compensated).real, color="tab:blue", alpha=0.65, label="Echo I")
    axes[1].plot(normalized(compensated).imag, color="tab:red", alpha=0.65, label="Echo Q")
    axes[1].set_title("Template and Doppler-compensated echo")

    axes[2].plot(normalized(decoded).real, color="tab:blue", label="I")
    axes[2].plot(normalized(decoded).imag, color="tab:red", label="Q")
    axes[2].set_title("Echo × conjugate(template)")

    axes[3].plot(normalized(compensated_decoded).real, color="tab:blue", label="I")
    axes[3].plot(normalized(compensated_decoded).imag, color="tab:red", label="Q")
    axes[3].set_title("Doppler-compensated echo × conjugate(template)")
    axes[3].set_xlabel("Sample")
    for axis in axes:
        axis.set_ylabel("Normalized amplitude")
        axis.legend(loc="upper right", ncols=2)
    return fig


def plot_full_diagnostics(
    data: PulseData,
    estimate: PulseEstimate,
    reference: OrbitReference,
    code: npt.NDArray[np.float64],
    exp_def: object,
    min_range_gate: int,
    sub_resolution: int,
    sample_rate: float,
    carrier: float,
    tx_frequency: float,
    template_source: str,
    tx_delay: float = 0.0,
) -> list[plt.Figure]:
    """Template, phase, raw-signal, and true-match plots."""
    figures: list[plt.Figure] = []

    # Compare every analytic sub-sample template with its measured counterpart.
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 7), constrained_layout=True)
    colors = plt.colormaps["viridis"](np.linspace(0, 1, sub_resolution))
    for index, color in enumerate(colors):
        axes[0].plot(data.templates[:, index].real, color=color, alpha=0.8)
        axes[1].plot(data.measured_templates[:, index].real, color=color, alpha=0.8)
    axes[0].set_title("Selected templates across sub-sample offsets")
    axes[1].set_title("Measured templates across sub-sample offsets")
    axes[1].set_xlabel("Sample")
    for axis in axes:
        axis.set_ylabel("In-phase amplitude")
    figures.append(fig)

    # Use the same decoded plateau samples and time indices as the TX DTFT solve.
    receiver = get_reciver_chain(exp_def.fir_filter)
    margin = int(np.ceil(receiver_impulse_response(receiver).size / receiver.decimation)) + 1
    samples_per_baud = round(exp_def.baud_length_usec / exp_def.t_samp_usec)
    plateaus = transition_mask(
        code, samples_per_baud, data.tx.size, data.tx_position - data.tx_start, margin=margin
    )
    code_samples = np.repeat(code, samples_per_baud)[: data.tx.size]
    times = np.arange(data.tx.size) / sample_rate
    decoded = data.tx[plateaus] * code_samples[plateaus]
    half_width = 2 * sample_rate / data.tx.size
    frequencies = np.linspace(tx_frequency - half_width, tx_frequency + half_width, 801)
    response = np.exp(-2j * np.pi * frequencies[:, None] * times[plateaus]) @ decoded
    peak_response = np.sum(decoded * np.exp(-2j * np.pi * tx_frequency * times[plateaus]))
    relative_power = np.abs(response) ** 2 / np.abs(peak_response) ** 2
    constant_phase = np.angle(peak_response)
    comp_tx = data.tx * np.exp(-1j * (constant_phase + 2 * np.pi * tx_frequency * times))

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(data.tx.real, label="Measured tx")
    ax.plot(comp_tx.real, label="TX frequency and constant phase compensated")
    ax.legend()
    figures.append(fig)

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(frequencies, 10 * np.log10(np.maximum(relative_power, np.finfo(float).tiny)), label="TX DTFT")
    ax.axvline(
        tx_frequency, color="tab:orange", linestyle="--", label=f"DTFT estimate: {tx_frequency:.3f} Hz"
    )
    ax.set(
        title="Decoded transmit-pulse frequency",
        xlabel="Frequency (Hz)",
        ylabel="Power relative to peak (dB)",
    )
    ax.legend()
    figures.append(fig)

    figures.append(
        plot_signal_chain(
            estimate.template,
            estimate.echo,
            estimate.frequency + estimate.tx_reference_frequency,
            sample_rate,
            "Signal chain at the estimated range and Doppler",
        )
    )

    true_gate = reference.r / constants.c * sample_rate + estimate.tx_reference_delay_samples
    true_coarse_gate = int(np.floor(true_gate))
    true_range_index = true_coarse_gate - min_range_gate
    true_offset = true_gate - true_coarse_gate
    tx_window_start, tx_window_end = get_tx_window(
        exp_def, GMFCfgParams(tx_delay=tx_delay, range_gate_sub_resolution=sub_resolution)
    )
    if template_source == "measured":
        stencil = np.zeros(data.signal.size, dtype=bool)
        stencil[tx_window_start:tx_window_end] = True
        true_template = tx_modulation_model(
            data.signal, stencil, sub_resolution=np.array([true_offset]), filt=exp_def.fir_filter
        )[stencil, 0]
    else:
        true_template = tx_signal_model(
            code=code,
            baud_length_usec=exp_def.baud_length_usec,
            t_samp_usec=exp_def.t_samp_usec,
            ipp_samps=exp_def.ipp_samps,
            read_length=data.signal.size,
            start_samp=data.tx_position,
            sub_resolution=np.array([true_offset]),
            bandwidth=None,
            filt=exp_def.fir_filter,
        )[tx_window_start:tx_window_end, 0]
    true_echo = data.rx[true_range_index : true_range_index + true_template.size]
    true_doppler = reference.v * carrier / constants.c + estimate.tx_reference_frequency
    figures.append(
        plot_signal_chain(
            true_template,
            true_echo,
            true_doppler,
            sample_rate,
            "Signal chain at the orbit-derived range and Doppler",
        )
    )

    echo_sample = sample_rate * reference.r / constants.c + data.tx_position
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    cropped = data.signal[data.range_start : data.range_start + data.rx.size]
    axes[0].plot(cropped.real, label="I")
    axes[0].plot(cropped.imag, label="Q", alpha=0.75)
    axes[0].axvline(echo_sample - data.range_start, color="tab:red", linestyle="--", label="Orbit echo")
    axes[0].set_title("Selected receive range")
    axes[1].plot(data.signal.real, label="I")
    axes[1].plot(data.signal.imag, label="Q", alpha=0.75)
    axes[1].axvline(echo_sample, color="tab:red", linestyle="--", label="Orbit echo")
    axes[1].axvspan(data.tx_start, data.tx_end, color="tab:green", alpha=0.15, label="Transmit pulse")
    axes[1].set_title("Full IPP")
    axes[1].set_xlabel("Sample")
    for axis in axes:
        axis.set_ylabel("Amplitude")
        axis.legend(loc="upper right")
    figures.append(fig)
    return figures


def transition_mask(
    code: npt.NDArray[np.floating],
    samples_per_baud: int,
    length: int,
    pulse_start: float,
    margin: int = 1,
) -> npt.NDArray[np.bool_]:
    """Keep samples on code plateaus, with pulse_start relative to this array."""
    samples = np.arange(length)
    pulse_end = pulse_start + len(code) * samples_per_baud
    mask = (samples >= pulse_start + margin) & (samples < pulse_end - margin)
    flips = np.flatnonzero(np.diff(code) != 0) + 1
    for flip in flips:
        # Center the mask on the nearest recorded sample.
        centre = int(np.floor(pulse_start + flip * samples_per_baud + 0.5))
        first = centre - margin
        end = centre + margin + 1
        mask[max(0, first) : max(0, end)] = False
    return mask


def main() -> None:
    args = parse_args()
    if args.duration <= 0 or args.sub_resolution < 1 or args.min_range_gate >= args.max_range_gate:
        raise ValueError(
            "Duration and sub-resolution must be positive, and the range-gate interval non-empty"
        )

    start_dt = parse_datetime(args.start_time)
    end_dt = start_dt + dt.timedelta(seconds=args.duration)
    orbit = load_orbit(args.orbit_file, start_dt - dt.timedelta(hours=1), end_dt + dt.timedelta(hours=1))
    radar = radardef.EiscatUHF(location=EiscatUHFLocation.TROMSO, beam_type=BeamType.CASSEGRAIN)
    reader = radar.load_data(args.data_file)
    if reader is None:
        raise RuntimeError(f"Could not load radar data from {args.data_file}")

    request = time_interval_to_sample_bound(
        time_bounds=(reader.epoch_bounds.ts_start_usec * 1e-6, reader.epoch_bounds.ts_end_usec * 1e-6),
        start_time=ts_from_str(args.start_time),
        end_time=ts_from_str(end_dt.strftime(DATETIME_FORMAT)[:-3]),
        sample_rate=reader.exp_def.sample_rate,
        relative_time=False,
    )
    ipp = reader.exp_def.ipp_samps
    bounds = aligned_ipp_bounds(
        Bounds(*reader.bounds(reader.exp_def.rx_channels[0])), ipp, args.offset, request
    )
    raw = reader.read(
        channel=reader.exp_def.rx_channels,
        start_sample=bounds.start + args.offset,
        vector_length=bounds.end - bounds.start,
    )
    if raw.ndim > 1:
        raw = np.sum(raw, axis=0)
    pulses = raw.reshape((-1, reader.exp_def.ipp_samps))
    if not 0 <= args.ipp_index < pulses.shape[0]:
        raise IndexError(
            f"IPP index {args.ipp_index} is outside the available range [0, {pulses.shape[0] - 1}]"
        )
    signal = np.asarray(pulses[args.ipp_index], dtype=np.complex128)

    tx_position = reader.exp_def.t_tx_start_usec / reader.exp_def.t_samp_usec + args.tx_delay
    tx_start = int(np.floor(tx_position))
    tx_end = tx_start + int(
        (reader.exp_def.t_tx_end_usec - reader.exp_def.t_tx_start_usec) / reader.exp_def.t_samp_usec
    )
    tx_window_start, _ = get_tx_window(
        reader.exp_def,
        GMFCfgParams(tx_delay=args.tx_delay, range_gate_sub_resolution=args.sub_resolution),
    )
    tx = signal[tx_start:tx_end]
    range_start = tx_window_start + args.min_range_gate
    range_end = tx_window_start + args.max_range_gate
    rx = signal[range_start:range_end]
    first_ipp = bounds.start // reader.exp_def.ipp_samps
    code_index = select_code(tx, reader.exp_def, first_ipp + args.ipp_index, args.code_source)

    model_templates = make_templates(
        signal,
        reader.exp_def,
        code_index,
        args.sub_resolution,
        "model",
        tx_delay=args.tx_delay,
    )
    measured_templates = make_templates(
        signal,
        reader.exp_def,
        code_index,
        args.sub_resolution,
        "measured",
        tx_delay=args.tx_delay,
    )
    templates = measured_templates if args.template == "measured" else model_templates

    sample_rate = float(reader.exp_def.sample_rate)
    pulse_sample = bounds.start + args.ipp_index * reader.exp_def.ipp_samps
    pulse_epoch = reader.epoch_bounds.ts_start_usec * 1e-6 + pulse_sample / sample_rate
    reference_ranges, reference_rates = orbit_references(radar, orbit, np.array([pulse_epoch]))
    reference = OrbitReference(
        r=reference_ranges[0],
        v=reference_rates[0],
    )
    carrier = args.radar_frequency_mhz * 1e6
    if args.template == "model":
        # we do this for debugging: tx_delay is used for the model but we need the observed
        # reference values for the plots and debug outputs 
        margin = round(reader.exp_def.baud_length_usec / reader.exp_def.t_samp_usec)
        first = max(0, tx_start - margin)
        last = min(signal.size, tx_end + margin)
        tx_reference = estimate_pulse(
            signal[first:last],
            model_templates,
            first - tx_window_start,
            last - tx_window_start,
            sample_rate,
            carrier,
        )
        print(
            f"Observed TX relative to configured model: {tx_reference.r * sample_rate / constants.c:.6f} samples, "
            f"{tx_reference.frequency:.6f} Hz"
        )
    estimate = estimate_pulse(
        rx,
        templates,
        args.min_range_gate,
        args.max_range_gate,
        sample_rate,
        carrier,
    )
    print(f"Range:      {estimate.r / 1e3:.3f} km ({estimate.r - reference.r:+.1f} m)")
    print(f"Range rate: {estimate.v:.3f} m/s ({estimate.v - reference.v:+.3f} m/s)")

    # Run selected pulse through the actual processing chain, as in the
    # recovery tests
    epoch_start_usec = reader.epoch_bounds.ts_start_usec + pulse_sample * reader.exp_def.t_samp_usec
    pulse_reader = SimpleNamespace(
        exp_def=replace(
            reader.exp_def,
            code=reader.exp_def.code[[code_index]],
            radar_frequency=args.radar_frequency_mhz,
            rx_channels=["pulse"],
            tx_channel="pulse",
        ),
        cache_state=False,
        epoch_bounds=(
            epoch_start_usec,
            epoch_start_usec + signal.size * reader.exp_def.t_samp_usec,
        ),
        read=lambda channel, start, length: signal[start : start + length].copy(),
        pointing=lambda start: reader.pointing(pulse_sample + args.offset + start),
    )
    gmf_config = GMFCfgParams(
        n_ipp=1,
        tx_delay=args.tx_delay,
        min_range_gate=args.min_range_gate,
        # The examples maximum bounds the RX window while GMF bounds the lags
        max_range_gate=args.max_range_gate - templates.shape[0] + 1,
        range_gate_sub_resolution=args.sub_resolution,
        frequency_decimation=1,
        min_acceleration=0,
        max_acceleration=0,
        refine_doppler=True,
        tx_signal_model=args.template == "model",
    )
    gmf_process = GMFProcess(gmf_config, pulse_reader, impl=Impl.numpy)
    gmf_variables = gmf_process.stack_vars([gmf_process.analyse_ipps(0)])
    gmf = gmf_process.generate_output(
        gmf_variables, 0, pulse_reader.exp_def, gmf_config, gmf_process.pro_params
    )
    for label, peak in (
        ("power", int(np.argmax(gmf.mf_response_grid[0]))),
        ("SNR", int(np.argmax(gmf.snr_grid[0]))),
    ):
        gmf_range = gmf_process.pro_params.ranges[peak]
        gmf_rate = gmf.range_rate_grid[0, peak]
        print(
            f"GMF {label} peak: "
            f"{gmf_range / 1e3:.6f} km ({gmf_range - reference.r:+.1f} m), "
            f"{gmf_rate:.3f} m/s ({gmf_rate - reference.v:+.3f} m/s)"
        )

    data = PulseData(
        signal=signal,
        rx=rx,
        tx=tx,
        templates=templates,
        measured_templates=measured_templates,
        range_start=range_start,
        tx_start=tx_start,
        tx_end=tx_end,
        tx_position=tx_position,
    )
    receiver = get_reciver_chain(reader.exp_def.fir_filter)
    phase_flips = estimate_pulse_phase_flips(
        data,
        receiver_impulse_response(receiver),
        args.min_range_gate + estimate.range_index,
        reader.exp_def.code[code_index],
        reader.exp_def,
        estimate.frequency,
        args.template,
        matched_reference_frequency=estimate.tx_reference_frequency,
    )
    print(
        f"Phase-flip range: {phase_flips.r / 1e3:.6f} km "
        f"({phase_flips.r - reference.r:+.1f} m), statistical sigma={phase_flips.r_sigma:.2f} m"
    )
    print(f"TX frequency: DTFT {phase_flips.tx_frequency:.6f} Hz")
    print(f"Accepted phase flips: {np.count_nonzero(phase_flips.used)}/{phase_flips.used.size}")
    print(
        f"Range rate from flip timing: {phase_flips.envelope_range_rate:.1f} m/s "
        f"({phase_flips.envelope_range_rate - reference.v:+.1f} m/s), "
        f"statistical sigma={phase_flips.envelope_range_rate_sigma:.1f} m/s"
    )

    samples_per_baud = round(reader.exp_def.baud_length_usec / reader.exp_def.t_samp_usec)
    # The winning template begins in the padded window and has an additional
    # fractional shift from the range search.
    template_tx_start = tx_position - tx_window_start + estimate.template_index / args.sub_resolution
    figures = plot_diagnostics(
        estimate,
        reference,
        sample_rate,
        carrier,
        reader.exp_def.code[code_index],
        samples_per_baud,
        template_tx_start,
    )
    figures.append(plot_phase_flips(phase_flips, reference, estimate))
    figures.append(
        plot_gmf_comparison(estimate, reference, gmf_process.pro_params.ranges, gmf, sample_rate, carrier)
    )
    if args.diagnostics == "full":
        figures.extend(
            plot_full_diagnostics(
                data,
                estimate,
                reference,
                reader.exp_def.code[code_index],
                reader.exp_def,
                args.min_range_gate,
                args.sub_resolution,
                sample_rate,
                carrier,
                phase_flips.tx_frequency,
                args.template,
                tx_delay=args.tx_delay,
            )
        )
    if args.rti:
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        plotting.rti(
            ax,
            reader,
            start_time=args.start_time,
            end_time=end_dt.strftime(DATETIME_FORMAT)[:-3],
            start_range_gate=args.min_range_gate + tx_window_start - tx_position,
            end_range_gate=args.max_range_gate + tx_window_start - tx_position,
            range_gate_unit="sample",
            axis_units=True,
            log=True,
            samp_offset=args.offset,
            tx_delay=args.tx_delay,
        )
        ax.set_title("Range-time intensity")
        figures.append(fig)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for index, figure in enumerate(figures, start=1):
            name = f"pulse_analysis_{index:02d}"
            figure.savefig(args.output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
