"""Plot recorded EISCAT UHF transmit-pulse parameters over time

Pass a directory of EISCAT HDF5 files or a single file. Times are UTC and can be bounded with
--start-time and --end-time (ISO).

Compare the ADC-grid template delay with the median of individual TX phase flip fits. Both are
relative to the nominal transmit start.

The TX frequency offset is the within-pulse phase slope of the recorded TX monitor. Matching the
echo against recorded TX subtracts that slope. This cancels variations shared by the TX monitor and
echo, as in the demodulation of Nygren et al. (2012), Sect. 2,
https://doi.org/10.5194/angeo-30-1555-2012.

Notes:

For Metop-A beam pass 6, using recorded TX reduced Doppler RMS from 1.90 to 0.49 Hz in 2010. The
random-looking TX phase slope seems to be representative of what was actually transmitted as it
reduced RMS of the Doppler by quite a lot (correlation between TX phase slope and residual Doppler
was 0.98). However, for Sentinel-2B in July 2024, the smooth TX phase-slope wander seemed to be
largely absent from the echo (correlation -0.08), and using the recorded TX increased Doppler RMS
from 1.57 to 2.32 Hz.

The 2024 echo and TX monitor share a ripple at about 11.4 Hz across pulses. The monitor shows it
outside the echo interval as well. A shared phase disturbance in the recording chain would affect
the TX monitor when the pulse is transmitted and the echo about 5.64 ms later, after the round trip
to the satellite. For a sinusoidal disturbance at signed frequency f, this delay shifts the echo
ripple phase relative to the TX ripple by 2*pi*f times the round-trip delay. At 50 pulses per second,
a disturbance at -238.6 Hz would alias to 11.4 Hz across pulses and predict a phase shift of about
-124 degrees modulo a full turn, close to the measured -122 degrees. What could be causing this: I
have no idea.
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import dates, pyplot as plt
from radardef.radar_stations.eiscat.data_loaders import HDF5Loader
from scipy.fft import fft, fftfreq, next_fast_len
from tqdm import tqdm

from hardtarget.data_simulation.receiver_chain import get_reciver_chain
from hardtarget.data_simulation.tx_model import tx_signal_model
from hardtarget.process.configuration import get_tx_window
from hardtarget.target_estimation.dtft_solvers import dtft_solve
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.target_estimation.phase_transition_solvers import (
    fit_transition,
    phase_transition_model,
    receiver_impulse_response,
)

# TODO: yeah these def. need to go into the library
from analyse_pulse import transition_mask
from reproduce_metop_a_pass import experiment_from_archive_metadata


# TODO: i use this often - maybe also in utils or something?
def utc_usec(value: str) -> int:
    time = dt.datetime.fromisoformat(value)
    if time.tzinfo is None:
        time = time.replace(tzinfo=dt.timezone.utc)
    return round(time.timestamp() * 1e6)


def read_tx(
    reader: HDF5Loader, start_usec: float, stop_usec: float, tx_window: tuple[int, int], stride: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield TX start epochs and matching windows, one dump at a time."""
    exp = reader.exp_def
    window_start, window_stop = tx_window
    ipp_samps = exp.ipp_samps
    dump_windows = []
    for first_sample, stop_sample, epochs in reader.iter_dump_bounds():
        if epochs.ts_end_usec <= start_usec or epochs.ts_start_usec >= stop_usec:
            continue
        ipps = (stop_sample - first_sample) // ipp_samps
        tx_times = epochs.ts_start_usec + np.arange(ipps) * exp.t_ipp_usec + exp.t_tx_start_usec
        first, stop = np.searchsorted(tx_times, [start_usec, min(stop_usec, epochs.ts_end_usec)])
        first += -(first_sample // ipp_samps + first) % stride
        indices = range(first, stop, stride)
        if indices:
            dump_windows.append((first_sample, tx_times, indices))

    width = window_stop - window_start
    total = sum(len(indices) for _, _, indices in dump_windows)
    with tqdm(total=total, desc="TX pulses", unit="pulse", position=1, leave=False, disable=None) as pbar:
        for first_sample, tx_times, indices in dump_windows:
            first = indices.start
            start_sample = first_sample + first * ipp_samps + window_start
            length = (indices[-1] - first) * ipp_samps + width
            voltages = reader.read(exp.tx_channel, start_sample, length)
            for index in indices:
                offset = (index - first) * ipp_samps
                yield int(tx_times[index]), voltages[offset : offset + width]
                pbar.update()


def analyse_tx(
    reader: HDF5Loader,
    start_usec: float,
    stop_usec: float,
    tx_delay: float,
    delay_span: float,
    stride: int,
    min_correlation: float,
) -> Iterator[tuple[float, ...]]:
    exp = reader.exp_def
    if exp.tx_channel is None or exp.code is None:
        raise ValueError(f"{reader.path} needs a recorded TX channel and a pulse code")
    receiver = get_reciver_chain(exp.fir_filter)
    decimation = receiver.decimation
    first_tick = int(np.ceil((tx_delay - delay_span) * decimation))
    last_tick = int(np.floor((tx_delay + delay_span) * decimation))
    if last_tick - first_tick < 2:
        raise ValueError("Delay search needs at least three ADC-spaced candidates")
    ticks = np.arange(first_tick, last_tick + 1)
    delays = ticks / decimation

    first_delay = first_tick // decimation
    first_config = GMFCfgParams(tx_delay=first_delay, range_gate_sub_resolution=decimation)
    window_start, base_stop = get_tx_window(exp, first_config)
    window_stop = base_stop + last_tick // decimation - first_delay
    if not 0 <= window_start < window_stop <= exp.ipp_samps:
        raise ValueError(f"The TX search window for {reader.path} extends outside the IPP")

    codes = np.atleast_2d(exp.code)
    width = window_stop - window_start
    nominal_start = exp.t_tx_start_usec / exp.t_samp_usec - window_start
    centre = nominal_start + tx_delay
    baud_samples = round(exp.baud_length_usec / exp.t_samp_usec)
    baud_centres = np.floor(centre + (np.arange(codes.shape[1]) + 0.5) * baud_samples).astype(int)
    sample_rate = exp.sample_rate
    sample_times = np.arange(width) / sample_rate
    fft_length = next_fast_len(2 * width)
    fft_frequencies = fftfreq(fft_length, d=1 / sample_rate)
    bin_width = sample_rate / fft_length
    plateau_margin = int(np.ceil(receiver.delay + delay_span))
    transition_response = phase_transition_model(receiver_impulse_response(receiver), decimation)
    quarter_baud = baud_samples // 4
    level_offsets = np.arange(-quarter_baud, quarter_baud + 1)

    def delay_from_flips(corrected: np.ndarray, code: np.ndarray, delay_samples: float) -> float:
        """Refine the template delay using only the three samples at each phase flip."""
        if receiver.delay == 0:
            return np.nan  # An ideal sampled step has no fractional timing information.
        pulse_start = nominal_start + delay_samples
        centres = np.floor(pulse_start + (np.arange(code.size) + 0.5) * baud_samples).astype(int)
        levels = np.mean(corrected[centres[:, None] + level_offsets], axis=1)
        offsets = []
        for flip in np.flatnonzero(np.diff(code) != 0) + 1:
            boundary = pulse_start + flip * baud_samples
            indices = round(boundary) + np.arange(-1, 2)
            before, after = levels[flip - 1 : flip + 1]
            if after == before:
                continue
            # Project onto the local complex step and map either flip direction to -1 to +1.
            points = (2 * (corrected[indices] - (before + after) / 2) / (after - before)).real
            # process like in the range analysis
            offset, _ = fit_transition(
                points, transition_response, (-1, 1), indices - boundary + receiver.delay
            )
            if np.isfinite(offset) and not np.isclose(abs(offset), 1):
                offsets.append(offset)
        return (delay_samples + np.median(offsets)) * exp.t_samp_usec if offsets else np.nan

    @lru_cache(maxsize=len(codes))
    def prepare_code(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        code = codes[index]
        plateaus = np.flatnonzero(transition_mask(code, baud_samples, width, centre, plateau_margin))
        if plateaus.size < 2:
            raise ValueError("The delay window leaves too few TX plateau samples for frequency estimation")
        plateau_code = code[np.floor((plateaus - centre) / baud_samples).astype(int)]

        # Generate each fractional phase once and replicate over search region
        # so we can iter trough all directly
        base = tx_signal_model(
            code,
            exp.baud_length_usec,
            exp.t_samp_usec,
            exp.ipp_samps,
            base_stop - window_start,
            bandwidth=None,
            start_samp=nominal_start + first_delay,
            sub_resolution=decimation,
            filt=receiver,
        )
        templates = np.zeros((len(ticks), width), dtype=base.dtype)
        for row, tick in enumerate(ticks):
            shift, sub = divmod(tick - first_delay * decimation, decimation)
            templates[row, shift : shift + len(base)] = base[:, sub]
        amplitudes = np.linalg.norm(templates, axis=1)
        conjugated_templates = templates.conj() / amplitudes[:, None]
        return plateaus, plateau_code, conjugated_templates, amplitudes

    for epoch, samples in read_tx(reader, start_usec, stop_usec, (window_start, window_stop), stride):
        energy = np.linalg.norm(samples)
        if energy == 0:
            yield epoch, np.nan, np.nan, np.nan, 0.0, np.nan
            continue
        index = int(np.argmax(np.abs(codes @ samples[baud_centres])))
        plateaus, plateau_code, conjugated_templates, amplitudes = prepare_code(index)
        decoded = samples[plateaus] * np.conj(plateau_code)
        masked = np.zeros(width, dtype=complex)
        masked[plateaus] = decoded
        coarse_frequency = fft_frequencies[np.argmax(np.abs(fft(masked, n=fft_length)))]
        _, frequency, _ = dtft_solve(
            decoded, sample_rate, (coarse_frequency - bin_width, coarse_frequency + bin_width), plateaus
        )
        corrected = samples * np.exp(-2j * np.pi * frequency * sample_times)
        projection = np.abs(np.einsum("ds,s->d", conjugated_templates, corrected))
        peak = int(np.argmax(projection))
        correlation = min(1.0, projection[peak] / energy)
        if correlation < min_correlation:
            yield epoch, np.nan, np.nan, np.nan, correlation, np.nan
            continue
        # An endpoint peak gives no resolved delay within the search.
        delay_us = flip_delay_us = np.nan
        if 0 < peak < len(delays) - 1:
            delay_us = delays[peak] * exp.t_samp_usec
            flip_delay_us = delay_from_flips(corrected, codes[index], delays[peak])
        yield epoch, delay_us, frequency, projection[peak] / amplitudes[peak], correlation, flip_delay_us


def plot_tx(rows: np.ndarray, path: Path | None) -> None:
    time = rows[:, 0].astype("datetime64[us]")
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, layout="constrained")
    labels = (r"TX delay ($\mu$s)", "TX frequency offset (Hz)", "TX amplitude (ADC units)", "Correlation")
    for axis, values, label in zip(axes, rows[:, 1:5].T, labels):
        axis.plot(time, values, ".", ms=2)
        axis.set_ylabel(label)
    axes[0].lines[0].set_label("Template match")
    axes[0].plot(time, rows[:, 5], ".", ms=2, label="Phase flips")
    axes[0].legend()
    locator = dates.AutoDateLocator(tz=dt.timezone.utc)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(dates.ConciseDateFormatter(locator, tz=dt.timezone.utc))
    axes[-1].set_xlabel("UTC")
    if path:
        fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="EISCAT HDF5 file or directory of .h5 and .hdf5 files")
    parser.add_argument(
        "--metadata", type=Path, help="Legacy leo_sat 1.0u metadata containing leo-u.tlan and b500d15.fir"
    )
    parser.add_argument(
        "--start-time", type=utc_usec, default=-np.inf, help="First UTC time to include (ISO 8601)"
    )
    parser.add_argument("--end-time", type=utc_usec, default=np.inf, help="Exclusive UTC end time (ISO 8601)")
    parser.add_argument(
        "--tx-delay", type=float, default=3.0, help="Centre of the delay search in receiver samples"
    )
    parser.add_argument(
        "--delay-span", type=float, default=4.0, help="Delay search half-width in receiver samples"
    )
    parser.add_argument("--stride", type=int, default=1, help="Analyse every Nth IPP (default: %(default)s)")
    parser.add_argument("--min-correlation", type=float, default=0.7, help="Minimum TX template correlation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.start_time >= args.end_time:
        parser.error("--end-time must be after --start-time")
    if args.stride < 1 or not np.isfinite(args.delay_span) or args.delay_span <= 0:
        parser.error("--stride and --delay-span must be positive")
    if not np.isfinite(args.tx_delay) or not 0 <= args.min_correlation <= 1:
        parser.error("--tx-delay must be finite and --min-correlation must be in [0, 1]")

    candidates = args.data.iterdir() if args.data.is_dir() else (args.data,)
    files = sorted(path for path in candidates if path.is_file() and path.suffix.lower() in (".h5", ".hdf5"))
    if not files:
        parser.error(f"No HDF5 files found at {args.data}")

    rows = []
    metadata = args.metadata
    for path in tqdm(files, desc="TX parameters", unit="file", disable=None):
        reader = HDF5Loader(path)
        bounds = reader.epoch_bounds
        if bounds.ts_end_usec <= args.start_time or bounds.ts_start_usec >= args.end_time:
            continue
        if reader.exp_def.name == "leo_sat_1.0u":
            if metadata is None:
                candidates = list(path.parent.rglob("leo-u.tlan"))
                if len(candidates) != 1:
                    parser.error("Use --metadata to locate the archived leo_sat TLAN and FIR files")
                metadata = candidates[0].parent
            exp = experiment_from_archive_metadata(reader.exp_def, metadata)
            reader = HDF5Loader(path, exp_def=exp)
        rows.extend(
            analyse_tx(
                reader,
                args.start_time,
                args.end_time,
                args.tx_delay,
                args.delay_span,
                args.stride,
                args.min_correlation,
            )
        )
    if not rows:
        parser.error("No TX windows fall inside the requested time range and stride")

    data = np.asarray(rows)
    data = data[np.argsort(data[:, 0], kind="stable")]
    png = None
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        png = args.output_dir / "tx_pulse_parameters.png"
        csv = args.output_dir / "tx_pulse_parameters.csv"
        np.savetxt(
            csv,
            data,
            delimiter=",",
            fmt=["%.0f", "%.8g", "%.9g", "%.8g", "%.8g", "%.8g"],
            comments="",
            header="nominal_tx_epoch_us,tx_delay_us,tx_frequency_offset_hz,tx_amplitude,correlation,phase_flip_delay_us",
        )
        print(png)
        print(csv)
    plot_tx(data, png)
    print(f"{len(data)} sampled IPPs, {np.count_nonzero(np.isfinite(data[:, 1]))} resolved TX delays")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
