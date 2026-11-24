"""Reprocess the EISCAT observations of Metop-A from 1 December 2010

First download the high precision orbit file:

```bash
    python -m tests.precision_orbit.utils.ucar --output-dir ~/data/ucar/
```

Recreate the analysis from Nygren et al. (2012) and Markkanen et al. (2013)
using `hardtarget`. The default reproduces the 16:20 track. With the archive
directory and the SP3 file, use `--track all` to include the 08:02 and 09:42
tracks, or `--track 0802` or `--track 0942` to select one of them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import radardef
from matplotlib import pyplot as plt
from radardef.radar_stations.eiscat.data_loaders import HDF5Loader
from radardef.types import BeamType, EiscatUHFLocation, ExpDef
from scipy.constants import c
from spacecoords.interpolation import Legendre8
from tqdm import tqdm

from hardtarget.constants import Impl
from hardtarget.data_simulation.receiver_chain import get_impresp
from hardtarget.process.configuration import get_tx_window
from hardtarget.target_estimation.gmf.gmf_process import GMFProcess
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.target_estimation.trajectory_fitting import fit_trajectory, range_rate_theory_matrix
from hardtarget.utils.light_time import solve_light_time

# TODO: Move phase-flip estimation into hardtarget.
from analyse_pulse import PulseData, estimate_pulse_phase_flips


OBSERVATION_DATE = dt.date(2010, 12, 1)
# Include orbit samples on both sides of the scan for interpolation.
ORBIT_TIME_RANGE_UTC = (
    dt.datetime.combine(OBSERVATION_DATE, dt.time(7, 50), tzinfo=dt.timezone.utc),
    dt.datetime.combine(OBSERVATION_DATE, dt.time(16, 36), tzinfo=dt.timezone.utc),
)
FILE_GLOB = "EISCAT_leo_sat_1.0u_EI@uhf_20101201_{file_time}_*.hdf5"
TRACK_FILES = {"0802": "080000", "0942": "090003", "1620": "160004"}
PUBLISHED_TRACK = "1620"

# Approximate echo peaks in each pointing dwell, identified in the archived voltages.
# The 09:42 scan pauses for an azimuth slew after the near-zenith dwell.
MORNING_BEAM_TIMES = {
    "0802": (
        "08:02:24.1",
        "08:02:57.1",
        "08:03:30.0",
        "08:04:03.0",
        "08:04:36.0",
        "08:05:09.2",
        "08:05:41.6",
        "08:06:15.2",
        "08:06:48.4",
        "08:07:21.4",
    ),
    "0942": (
        "09:42:09.7",
        "09:42:36.9",
        "09:43:05.1",
        "09:43:32.6",
        "09:43:59.8",
        "09:44:27.3",
        "09:44:55.2",
        "09:45:22.0",
        "09:48:07.2",
        "09:48:35.4",
        "09:49:02.9",
    ),
}

# EISCAT receiver documentation, transmit channel to signal frequency.
# https://old.eiscat.se/scientist/user-documentation/receiver-documentation/
# TODO: these should be moved somewhere, probably radardef
UHF_FREQUENCIES_MHZ = {
    "F0": 926.000,
    "F1": 926.300,
    "F2": 926.600,
    "F3": 926.900,
    "F4": 927.200,
    "F5": 927.500,
    "F6": 927.800,
    "F7": 928.100,
    "F8": 928.400,
    "F9": 928.700,
    "F10": 929.000,
    "F11": 929.300,
    "F12": 929.600,
    "F13": 929.900,
    "F14": 930.200,
    "F15": 930.500,
}
VHF_FREQUENCIES_MHZ = {
    "F0": 222.4,
    "F1": 222.6,
    "F2": 222.8,
    "F3": 223.0,
    "F4": 223.2,
    "F5": 223.4,
    "F6": 223.6,
    "F7": 223.8,
    "F8": 224.0,
    "F9": 224.2,
    "F10": 224.4,
    "F11": 224.6,
    "F12": 224.8,
    "F13": 225.0,
    "F14": 225.2,
    "F15": 225.4,
}


@dataclass(frozen=True)
class BeamPass:
    """Time window and approximate one-way range trajectory for a beam crossing."""

    start: str
    reference_offset_s: float
    range_km: float
    velocity: float
    acceleration: float
    published: bool = True

    @property
    def start_epoch_s(self) -> float:
        return utc_epoch(self.start)


# Table 1 of Markkanen et al. (2013).
BEAM_PASSES = {
    1: BeamPass("16:20:07.0", 6.5066567, 1682.026872, -4435.0593, 17.9770),
    2: BeamPass("16:20:34.6", 7.2662632, 1564.066298, -3863.0986, 22.5049),
    3: BeamPass("16:21:04.4", 4.4057653, 1468.725878, -3193.5365, 27.2581),
    4: BeamPass("16:21:31.4", 4.0858753, 1393.804997, -2401.9019, 32.0409),
    5: BeamPass("16:21:58.4", 4.0456398, 1341.204460, -1482.2168, 35.9710),
    6: BeamPass("16:22:25.2", 2.9653133, 1315.273764, -524.6610, 38.3245),
    7: BeamPass("16:22:52.2", 3.2853133, 1315.272104, 524.8633, 38.1106),
    8: BeamPass("16:23:18.9", 3.3055848, 1342.706574, 1518.3179, 35.7511),
    9: BeamPass("16:23:45.3", 4.0058845, 1396.567347, 2438.3166, 31.8943),
    10: BeamPass("16:24:13.0", 4.1259698, 1476.087434, 3255.2831, 26.8743),
    11: BeamPass("16:24:38.7", 5.6262964, 1573.977861, 3920.0012, 22.0638),
    12: BeamPass("16:25:05.2", 4.2465865, 1678.975195, 4422.7974, 17.9785),
}


def utc_epoch(time: str) -> float:
    return dt.datetime.combine(
        OBSERVATION_DATE, dt.time.fromisoformat(time), tzinfo=dt.timezone.utc
    ).timestamp()


def morning_beam_passes(track: str, orbit: Legendre8, radar: radardef.EiscatUHF) -> dict[int, BeamPass]:
    """Use the POD to centre the narrow GMF range search for the morning echoes."""
    beams = {}
    for number, centre in enumerate(MORNING_BEAM_TIMES[track], start=1):
        time = utc_epoch(centre)
        state = orbit.get_state(time + np.array([-1.0, 0.0, 1.0]))
        offset = state[:3] - radar.ecef[:, None]
        distance = np.linalg.norm(offset, axis=0)
        velocity = np.sum(offset * state[3:], axis=0) / distance
        acceleration = (velocity[2] - velocity[0]) / 2.0
        beams[number] = BeamPass(centre, 0.0, distance[1] / 1000, velocity[1], acceleration, published=False)
    return beams


def read_tlan_frequency(tlan: str) -> float:
    """Return the carrier in MHz set by the TLAN's BEAMON commands."""

    # since they print out multiple "SUBCYCLE"s, we collect all the unique frequencies
    # and assume its just one that is used - dont think any experiment runs multiple?
    channels = set()
    for line in tlan.splitlines():
        commands = line.partition("%")[0].upper()
        if re.search(r"\bBEAMON\b", commands):
            channels.update(re.findall(r"\bF[0-9]+\b", commands))
    if len(channels) != 1:
        raise ValueError(f"Multiple frequencies found - not supported: found {sorted(channels)}")
    (channel,) = channels

    # TODO: this can be the vhf too - but this example looks at uhf. So move this into radardef
    # maybe? or keep here and move into hardtarget?
    return UHF_FREQUENCIES_MHZ[channel]


def load_experiment(radar: radardef.EiscatUHF, path: Path, metadata: Path) -> ExpDef:
    """Use the timing and code in the archived TLAN and FIR metadata
    """
    # TODO: this should probably be moved into hardtarget or radardef!
    reader = radar.load_data(path)
    if reader is None:
        raise ValueError(f"Could not load experiment metadata from {path}")

    # I think its the same code as the other leo experiments?
    tlan = (metadata / "leo-u.tlan").read_text()
    subcycles = tlan.split("%% SUBCYCLE ")[1:]
    codes = [
        [1.0 if bit == "+" else -1.0 for bit in "".join(re.findall(r"%([+-]+)", cycle))]
        for cycle in subcycles
    ]
    code = np.asarray(codes)
    return reader.exp_def.copy(
        t_samp_usec=1,
        baud_length_usec=60,
        code=code,
        # TODO: this uses the hacked `get_reciver_chain`, fix once changed
        fir_filter=str(metadata / "b500d15.fir"),
        radar_frequency=read_tlan_frequency(tlan),
    )


def load_orbit(path: Path, start: dt.datetime, end: dt.datetime) -> Legendre8:
    """Load CDAAC L14 IGS08 states within the given interval.

    Interpolate at Unix epochs in UTC seconds. The archived CDAAC leoOrb
    file uses SP3-a, with epochs in GPS time, positions in km and
    velocities in dm/s.
    https://files.igs.org/pub/data/format/sp3_docu.txt

    Manually correct times to avoid astropy:
    On 2010-12-01, TAI - UTC = 34 s (IERS Bulletin C 43).
    https://datacenter.iers.org/data/html/bulletinc-043.html
    TAI - GPS = 19 s, so GPS - UTC = 15 s.
    https://tf.nist.gov/general/pdf/2889.pdf
    """
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("Orbit bounds must be increasing and timezone-aware")

    start_s, end_s = start.timestamp(), end.timestamp()
    positions, velocities, epochs = [], [], []
    in_range = False
    header, *lines = path.read_text().splitlines()
    if "IGS08" not in header:
        raise ValueError("Expected the CDAAC Metop-A leoOrb SP3 with IGS08 states")
    for line in lines:
        if line.startswith("*"):
            year, month, day, hour, minute, second = line[1:].split()
            gps = dt.datetime(int(year), int(month), int(day), int(hour), int(minute), tzinfo=dt.timezone.utc)
            utc_s = gps.timestamp() + (float(second) - 15)
            in_range = start_s <= utc_s <= end_s
            if in_range:
                epochs.append(utc_s)
        # These always follow a *, so if that line was in range we save the state
        elif in_range and line.startswith("PL14"):
            positions.append(np.array(line[4:].split()[:3], dtype=float) * 1000)
        elif in_range and line.startswith("VL14"):
            velocities.append(np.array(line[4:].split()[:3], dtype=float) / 10)
    if len(epochs) < 9 or not len(epochs) == len(positions) == len(velocities):
        raise ValueError(f"{path} does not contain enough complete Metop-A states between {start} and {end}")

    return Legendre8(states=np.column_stack((positions, velocities)).T, t=np.asarray(epochs))


def read_pass(
    reader: HDF5Loader, beam: BeamPass, half_duration_s: float
) -> Iterator[tuple[float, int, np.ndarray]]:
    """Yield IPPs starting within half_duration_s of the beam reference time."""
    exp = reader.exp_def
    ipp_duration = exp.ipp_samps / exp.sample_rate
    beam_start_usec = round(beam.start_epoch_s * 1e6)
    window_start = beam.reference_offset_s - half_duration_s
    window_stop = beam.reference_offset_s + half_duration_s
    # TODO: We have a weird bias, need to verify the first ADC sample UTC against an EROS hardware
    # trigger or a known dump sequence. It could be epoch error, an antenna reference point error,
    # or a varying receiver delay. Scattering centre and phase-flip modelling can add
    # aspect- or fractional-sample-dependent biases maybe.

    dumps = sorted(reader.iter_dump_bounds(), key=lambda dump: dump[2].ts_start_usec)
    for first_sample, stop_sample, epochs in dumps:
        dump_start = (epochs.ts_start_usec - beam_start_usec) / 1e6
        dump_stop = (epochs.ts_end_usec - beam_start_usec) / 1e6
        if dump_start >= window_stop or dump_stop <= window_start:
            continue
        ipps_per_dump = (stop_sample - first_sample) // exp.ipp_samps
        times = dump_start + np.arange(ipps_per_dump) * ipp_duration
        first_ipp, stop_ipp = np.searchsorted(times, [window_start, min(window_stop, dump_stop)])
        if first_ipp == stop_ipp:
            continue
        start_sample = first_sample + int(first_ipp) * exp.ipp_samps
        read_length = int(stop_ipp - first_ipp) * exp.ipp_samps
        signal = reader.read(exp.rx_channels[0], start_sample, read_length)
        for index, samples in enumerate(signal.reshape(-1, exp.ipp_samps), start=int(first_ipp)):
            yield float(times[index]), first_sample + index * exp.ipp_samps, samples


def measure_pass(
    reader: HDF5Loader, beam: BeamPass, half_duration_s: float, min_snr: float, tx_delay: float
) -> dict[str, np.ndarray]:
    """Find each echo using GMF and refine its Doppler and phase-flip range."""
    exp = reader.exp_def
    _, _, impulse, decimation = get_impresp(exp.fir_filter, p_dtau=0)
    sample_rate = exp.sample_rate
    metres_per_gate = c / (2 * sample_rate)
    pulse_samples = exp.t_tx_end_usec - exp.t_tx_start_usec
    position = exp.t_tx_start_usec + tx_delay
    tx_start = int(np.floor(position))
    tx_stop = tx_start + pulse_samples
    fir_guard_samples = (impulse.size - 1 + decimation - 1) // decimation
    rx_stop = int(exp.t_rx_end_usec / exp.t_samp_usec)
    if exp.t_cal_on_usec is not None:
        rx_stop = min(rx_stop, int(exp.t_cal_on_usec / exp.t_samp_usec))

    # Keep the archived TX phase in the GMF reference, as in Nygren et al.
    # Refine Doppler on the full-rate samples after the decimated FFT.
    cfg = GMFCfgParams(
        n_ipp=1,
        tx_delay=tx_delay,
        range_gate_sub_resolution=decimation,
        frequency_decimation=8,
        refine_doppler=True,
        min_acceleration=0,
        max_acceleration=0,
        tx_signal_model=False,
    )
    match_start, match_stop = get_tx_window(exp, cfg)
    match_times = np.arange(match_stop - match_start) / sample_rate

    def gmf(centre_gate: int) -> GMFProcess:
        window = cfg.copy(min_range_gate=centre_gate - 6, max_range_gate=centre_gate + 7)
        return GMFProcess(window, reader, impl=Impl.numpy)

    rows = []
    for time, start_sample, samples in tqdm(
        read_pass(reader, beam, half_duration_s),
        total=round(2 * half_duration_s * sample_rate / exp.ipp_samps),
        disable=None,
    ):
        near_reference = time - beam.reference_offset_s
        guess = beam.range_km * 1000 + near_reference * (
            beam.velocity + 0.5 * near_reference * beam.acceleration
        )
        process = gmf(4 * round(guess / (4 * metres_per_gate)))
        mf = process.analyse_ipps(start_sample)
        peak = int(np.argmax(mf.mf_responses))
        gmf_range = process.pro_params.ranges[peak] / 2
        range_gate = gmf_range / metres_per_gate
        frequency = mf.doppler_frequencies[peak]
        # Use a pulse-length background window after the latest possible echo
        # before the calibration pulse to get out a noise estimate
        last_gate = int(np.ceil(process.pro_params.ranges[-1] / (2 * metres_per_gate)))
        noise_start = tx_stop + last_gate + fir_guard_samples
        noise_stop = min(noise_start + pulse_samples, rx_stop)
        if noise_stop - noise_start < 2:
            raise ValueError("Too few background samples between the echo search and calibration")
        noise = np.var(samples[noise_start:noise_stop], ddof=1)

        # Calculate both coherent SNR and average per-sample SNR
        coherent_snr = mf.mf_responses[peak] / noise - 1 if noise > 0 else np.nan
        snr = coherent_snr / pulse_samples
        sigma_hz = np.nan
        if coherent_snr > 0:
            # compute sigmas as in the papers
            tx_energy = np.abs(samples[match_start:match_stop]) ** 2
            mean_time = np.average(match_times, weights=tx_energy)
            time_variance = np.average((match_times - mean_time) ** 2, weights=tx_energy)
            sigma_hz = 1 / np.sqrt(8 * np.pi**2 * coherent_snr * time_variance)

        # Determine the "mean" scattering time for which the GMF range and velocity belongs to.
        velocity_time = time + (position + pulse_samples / 2) / sample_rate + gmf_range / c
        range_time = np.nan
        phase_range = np.nan
        range_sigma = np.nan
        tx_frequency = np.nan
        at_gate_edge = peak in (0, mf.mf_responses.size - 1)
        if snr > min_snr and not at_gate_edge:
            # Use the nearest recorded sample to extract the RX pulse for phase flips.
            gate = round(range_gate)
            tx = samples[tx_start:tx_stop]
            code = exp.code[(start_sample // exp.ipp_samps) % len(exp.code)]
            pulse = PulseData(
                signal=samples,
                rx=samples,
                tx=tx,
                templates=tx[:, None],
                measured_templates=tx[:, None],
                range_start=0,
                tx_start=tx_start,
                tx_end=tx_stop,
                tx_position=position,
            )
            try:
                flips = estimate_pulse_phase_flips(
                    pulse,
                    impulse,
                    gate,
                    code,
                    exp,
                    frequency,
                    "measured",
                    # Markkanen et al. (2013), Sect. 3 - they only use the informative
                    # part of the slope where the absolute amplitude is < 0.7
                    max_transition_amplitude=0.7,
                )
            except ValueError as exc:
                if "paired phase flips" not in str(exc):
                    raise
            else:
                # An inverse-variance weighted mean is the fitted range at the weighted
                # mean reflection epoch, where its variance is smallest - Markkanen et al. (2013)
                valid = flips.used
                weights = 1 / flips.range_sigmas[valid] ** 2
                range_time = time + np.average(flips.times[valid], weights=weights)
                phase_range = np.average(flips.ranges[valid], weights=weights) / 2
                range_sigma = 0.5 / np.sqrt(weights.sum())
                tx_frequency = flips.tx_frequency

        rows.append(
            dict(
                ipp_time_s=time,
                ipp_epoch_utc_s=beam.start_epoch_s + time,
                velocity_time_s=velocity_time,
                range_time_s=range_time,
                snr=snr,
                noise_power=noise,
                correlation=mf.correlation[peak],
                range_gate=range_gate,
                gmf_range_m=gmf_range,
                phase_range_m=phase_range,
                phase_sigma_m=range_sigma,
                gmf_doppler_hz=frequency,
                tx_drift_hz=tx_frequency,
                doppler_sigma_hz=sigma_hz,
                gate_edge=at_gate_edge,
            )
        )
    if not rows:
        raise ValueError(f"No complete IPPs at {beam.start} UTC")
    print(f"  {len(rows)} IPPs, receiver FIR decimation {decimation}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def weighted_fit(design: np.ndarray, values: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weighted = design / sigma[:, None]
    coefficients = np.linalg.lstsq(weighted, values / sigma, rcond=None)[0]
    covariance = np.linalg.inv(weighted.T @ weighted)
    return coefficients, covariance


def report_pass(
    rows: dict[str, np.ndarray],
    number: int,
    beam: BeamPass,
    min_snr: float,
    wavelength: float,
    output: Path,
    radar: radardef.EiscatUHF,
    orbit: Legendre8 | None,
) -> None:
    """Plot Doppler and joint-fit residuals and save the single-pulse estimates."""
    time_label = "Seconds from Table 1 beam-pass start" if beam.published else "Seconds from beam reference"
    t = rows["velocity_time_s"]
    tr = rows["range_time_s"]
    x = t - beam.reference_offset_s
    good = (rows["snr"] > min_snr) & ~rows["gate_edge"]
    ranging = good & np.isfinite(rows["phase_range_m"])
    if np.count_nonzero(good) < 4 or np.count_nonzero(ranging) < 4:
        raise ValueError(f"Beam pass {number} has too few valid echoes for the trajectory fit")
    f = rows["gmf_doppler_hz"]
    sf = rows["doppler_sigma_hz"]
    v = -wavelength / 2 * f
    sv = wavelength / 2 * sf
    gmf_range = rows["gmf_range_m"]
    r = rows["phase_range_m"]
    sr = rows["phase_sigma_m"]
    # Quadratic fit to investigate internal variance
    v_model = range_rate_theory_matrix(x)[:, 1:]
    linear = v_model[:, :2]
    trend, _ = weighted_fit(linear[good], f[good], sf[good])
    velocity_fit, velocity_covariance = weighted_fit(v_model[good], v[good], sv[good])
    joint_fit = fit_trajectory(
        tr[ranging],
        r[ranging],
        t[good],
        v[good],
        range_variances=sr[ranging] ** 2,
        range_rate_variances=sv[good] ** 2,
        reference_time=beam.reference_offset_s,
    )
    v_joint = joint_fit.range_rate(t)
    r_joint = joint_fit.range(tr)
    rows.update(velocity_mps=v, velocity_sigma_mps=sv, fit_velocity_mps=v_joint, fit_range_m=r_joint)

    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(10, 12), layout="constrained")
    fig.suptitle(f"Metop-A beam pass {number} | 2010-12-01 {beam.start} UTC")
    axes[0].semilogy(t, np.where(rows["snr"] > 0, rows["snr"], np.nan), ".", ms=3)
    axes[0].axhline(min_snr, color="0.5", linestyle="--")
    axes[0].set_ylabel("Pulse SNR")
    axes[1].plot(t[good], (f - linear @ trend)[good], ".", ms=3, label="GMF")
    axes[1].plot(
        t[good],
        (-2 / wavelength * (v_model @ velocity_fit) - linear @ trend)[good],
        linewidth=1,
        label="Velocity-only fit",
    )
    axes[1].fill_between(t[good], -3 * sf[good], 3 * sf[good], color="0.9", zorder=0)
    axes[1].set_ylabel("Detrended Doppler (Hz)")
    axes[1].legend()
    axes[2].errorbar(
        tr[ranging],
        (r - r_joint)[ranging],
        yerr=sr[ranging],
        fmt=".",
        ms=3,
        alpha=0.6,
        label="Phase transitions",
    )
    axes[2].plot(t[good], gmf_range[good] - joint_fit.range(t[good]), ".", ms=3, label="GMF")
    axes[2].set_ylabel("Joint-fit range residual (m)")
    axes[2].legend()
    axes[3].errorbar(t[good], (v - v_joint)[good], yerr=sv[good], fmt=".", ms=3, alpha=0.6)
    axes[3].set_ylabel("Joint-fit velocity residual (m/s)")
    fit_sigma = np.sqrt(np.einsum("ij,jk,ik->i", v_model, velocity_covariance, v_model))
    axes[4].plot(t[good], 1e3 * fit_sigma[good], label="Velocity-only fit")
    axes[4].set(ylabel="Fit sigma (mm/s)", xlabel=time_label)
    high = good & (rows["snr"] >= 0.5 * np.max(rows["snr"][good]))
    print(f"  peak SNR {np.max(rows['snr'][good]):.0f}, {good.sum()} above SNR cut")
    print(f"  velocity-only fit at reference epoch: {velocity_fit[0]:.4f} m/s")
    if beam.published:
        fit_range, fit_velocity, _, _ = joint_fit.parameters
        print(
            f"  joint fit minus Table 1: {fit_range - beam.range_km * 1000:+.3f} m, "
            f"{fit_velocity - beam.velocity:+.4f} m/s"
        )
    print(
        f"  formal joint sigma: {np.sqrt(joint_fit.parameter_covariance[1, 1]) * 1000:.2f} mm/s at reference epoch"
    )
    print(
        f"  GMF velocity scatter about the joint fit (top 3 dB, {high.sum()} IPPs): "
        f"{np.std((v - v_joint)[high]):.4f} m/s"
    )

    if orbit is not None:

        def separation(epochs: np.ndarray) -> np.ndarray:
            return np.linalg.norm(orbit.get_state(epochs)[:3] - radar.ecef[:, None], axis=0)

        # Use the transmission epoch of the pulse midpoint. Match the
        # velocity timestamp convention used by the trajectory fit.
        transmission = beam.start_epoch_s + (t - gmf_range / c)
        bounce = transmission + solve_light_time(transmission, separation, transmission=True)
        state = orbit.get_state(bounce)
        offset = state[:3] - radar.ecef[:, None]
        orbit_gmf_range = np.linalg.norm(offset, axis=0)
        orbit_v = np.sum(offset * state[3:], axis=0) / orbit_gmf_range
        orbit_r = np.full(tr.size, np.nan)
        orbit_r[ranging] = separation(beam.start_epoch_s + tr[ranging])
        rows.update(orbit_range_m=orbit_r, orbit_velocity_mps=orbit_v)
        gmf_range_residual = gmf_range - orbit_gmf_range
        phase_range_residual = r - orbit_r
        velocity_residual = v - orbit_v
        print(
            f"  median GMF minus POD at high SNR {np.median(gmf_range_residual[high]):+.2f} m, "
            f"{np.median(velocity_residual[high]):+.3f} m/s"
        )
        print(
            f"  median phase-transition range minus POD at high SNR "
            f"{np.nanmedian(phase_range_residual[high]):+.2f} m"
        )

        fig_orbit, orbit_axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
        fig_orbit.suptitle(f"Metop-A beam pass {number} | radar minus UCAR precise orbit")
        orbit_axes[0].plot(tr[ranging], phase_range_residual[ranging], ".", label="Phase transitions")
        orbit_axes[0].plot(t[good], gmf_range_residual[good], ".", label="GMF")
        orbit_axes[1].plot(t[good], velocity_residual[good], ".", label="GMF")
        orbit_axes[0].set_ylabel("Range residual (m)")
        orbit_axes[1].set(xlabel=time_label, ylabel="Velocity residual (m/s)")
        for axis in orbit_axes:
            axis.legend()
        fig_orbit.savefig(output / f"beam_{number:02d}_orbit.png", dpi=150)

    fig.savefig(output / f"beam_{number:02d}_fits.png", dpi=150)
    np.savetxt(
        output / f"beam_{number:02d}.csv",
        np.column_stack(list(rows.values())),
        delimiter=",",
        header=",".join(rows),
        comments="",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted leo_sat archive directory or a track's HDF5 file")
    parser.add_argument("--metadata", type=Path, help="Directory containing leo-u.tlan and b500d15.fir")
    parser.add_argument("--orbit", type=Path, help="Metop-A SP3 from the UCAR downloader")
    parser.add_argument(
        "--track",
        choices=(*TRACK_FILES, "all"),
        help="Metop-A track by UTC start. The default is 1620 for a directory, or inferred from an HDF5 filename.",
    )
    parser.add_argument(
        "--beam-pass",
        type=int,
        nargs="+",
        choices=BEAM_PASSES,
        help="Beam numbers within each selected track. Use --beam-pass 6 for a single beam.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=6.0,
        help="Seconds to read on each side of the beam reference time (default: %(default)s)",
    )
    parser.add_argument("--min-snr", type=float, default=2.0, help="Minimum linear pulse SNR for the fits")
    parser.add_argument("--tx-delay", type=float, default=3.0, help="TX extraction offset in samples")
    parser.add_argument("--output-dir", type=Path, default=Path("metop_a_reproduction"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.duration <= 0 or args.min_snr <= 0:
        parser.error("--duration and --min-snr must be positive")

    archive_dir = args.data if args.data.is_dir() else args.data.parent
    if args.data.is_dir():
        tracks = list(TRACK_FILES) if args.track == "all" else [args.track or PUBLISHED_TRACK]
        paths = {}
        for track in tracks:
            candidates = sorted(archive_dir.glob(FILE_GLOB.format(file_time=TRACK_FILES[track])))
            if len(candidates) != 1:
                parser.error(f"Expected one HDF5 for track {track} in {archive_dir}, found {len(candidates)}")
            paths[track] = candidates[0]
    else:
        if args.track == "all":
            parser.error("--track all requires the archive directory")
        file_track = next(
            (
                track
                for track, file_time in TRACK_FILES.items()
                if args.data.match(FILE_GLOB.format(file_time=file_time))
            ),
            None,
        )
        if args.track is not None and file_track is not None and args.track != file_track:
            parser.error(f"The HDF5 filename is for track {file_track}, not {args.track}")
        paths = {args.track or file_track or PUBLISHED_TRACK: args.data}

    if any(track != PUBLISHED_TRACK for track in paths) and args.orbit is None:
        parser.error("The 0802 and 0942 tracks require --orbit to locate the GMF range window")
    for track in paths:
        last_beam = len(BEAM_PASSES) if track == PUBLISHED_TRACK else len(MORNING_BEAM_TIMES[track])
        if args.beam_pass and max(args.beam_pass) > last_beam:
            parser.error(f"Track {track} has beam passes 1 through {last_beam}")

    metadata = args.metadata
    if metadata is None:
        candidates = sorted(archive_dir.rglob("leo-u.tlan"))
        if len(candidates) != 1:
            parser.error(f"Use --metadata to locate leo-u.tlan (found {len(candidates)} copies)")
        metadata = candidates[0].parent
    radar = radardef.EiscatUHF(location=EiscatUHFLocation.TROMSO, beam_type=BeamType.CASSEGRAIN)
    orbit = load_orbit(args.orbit, *ORBIT_TIME_RANGE_UTC) if args.orbit else None
    published_only = tuple(paths) == (PUBLISHED_TRACK,)
    for track, path in paths.items():
        if track == PUBLISHED_TRACK:
            beams = BEAM_PASSES
        else:
            assert orbit is not None
            beams = morning_beam_passes(track, orbit, radar)
        default_beams = [1, 6, 8, 10, 12] if published_only else list(beams)
        output = args.output_dir if published_only else args.output_dir / track
        output.mkdir(parents=True, exist_ok=True)

        exp = load_experiment(radar, path, metadata)
        reader = radar.load_data(path, exp_def=exp, cache=True)
        print(f"Track {track} | {path.name}, {exp.radar_frequency:g} MHz, {exp.t_samp_usec} µs samples")
        for number in args.beam_pass or default_beams:
            beam = beams[number]
            print(f"Beam pass {number}, {beam.start} UTC")
            rows = measure_pass(reader, beam, args.duration, args.min_snr, args.tx_delay)
            report_pass(rows, number, beam, args.min_snr, exp.wavelength, output, radar, orbit)
            if not args.show:
                plt.close("all")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
