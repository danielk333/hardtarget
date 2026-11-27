"""
Simulate multichannel h5 data.
"""

import datetime as dt
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import numpy.typing as npt
from pyant.models.array import Array, ArrayParams
from radardef.types import ExpDef

from hardtarget.data_simulation.pulse_simulator import PulseSimulator
from hardtarget.data_simulation.utils import TrajectoryFunction, simulation_progress
from hardtarget.utils.range_conversion import range_to_range_gate


def default_trajectory_function(t: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Args:
        t: timepoints in seconds

    Returns:
        Two way range (len(t),) and Trajectory as a (3,len(t)) numpy array

    """

    # Initial values
    r0: float = 200e3
    v0: float = -2.0e3
    a0: float = -0.20e3

    # Initial position over radar
    k0 = np.array([0.1, 0.1, 0.8])

    # 3d position
    x_start = k0 * r0

    # Velocity vector, object moving along x-axis
    v_vec = np.array([1, 0, 0])

    distance_traveled = v0 * t + a0 * 0.5 * t**2

    trajectory = x_start[:, None] + v_vec[:, None] * distance_traveled[None, :]
    r = np.linalg.norm(trajectory, axis=0)
    two_way_range = 2 * r
    rx_k_vecs = trajectory / r

    # trajectory
    return two_way_range, rx_k_vecs


def simulate_h5(
    output_dir: Path,
    exp_def: ExpDef,
    start_time: dt.datetime | float,
    end_time: dt.datetime | float,
    target_start_time: dt.datetime | float | None = None,
    target_end_time: dt.datetime | float | None = None,
    target_relative_time: bool = False,
    trajectory_function: TrajectoryFunction = default_trajectory_function,
    beam: Array | None = None,
    beam_params: ArrayParams | None = None,
    snr_function: Callable | None = None,
    noise_sigma: float | None = None,
    receiver_chain: str | None = None,
    include_tx_signal: bool = False,
    progress: bool = False,
) -> Path:
    """
    Simulate multichannel H5 data with MU-style RX windows and an optional TX monitor.

    Args:
        output_dir: Output directory.
        exp_def: Experiment definition.
        start_time: Start time of measurement, either in datetime or sec.
        end_time: End time of measurement, either in datetime or sec.
        target_start_time (optional): Start time of object in the measurement, either in datetime or sec.
        target_end_time (optional): End time of object in the measurement, either in datetime or sec.
        target_relative_time (optional): Interpret the target bounds as seconds from recording start.
        trajectory_function (optional): Two-way path length in metres and direction at each receive
            time in seconds from the start of the recording.
        beam (optional): Beam of the radar stations. Only optional if no object is present.
        beam_params (optional): Beam paramters of the radar stations. Only optional if no object is present.
        snr_function (optional): Function modeling the signal to noise ratio over time.
        noise_sigma (optional): Noise standard deviation per recorded quadrature.
        receiver_chain (optional): Receiver model. Defaults to exp_def.fir_filter.
            Use "none" to sample directly at the recorded rate.
        include_tx_signal (optional): Store the simulated TX voltage at unit amplitude in
            `tx_monitor`, with one full IPP per row at the recorded sample rate. The rows
            correspond to the RX IPPs in `data`. If specified, the experiment's TX channel
            is stored as the dataset's `tx_channel` attribute. The MU loader reads RX only.
        progress (optional): Show progress while generating IPPs and writing H5 files.
    """

    # Extract timepoints

    if isinstance(target_start_time, dt.datetime) and isinstance(target_end_time, dt.datetime):
        target_start_us = round(target_start_time.timestamp() * 1e6)
        target_end_us = round(target_end_time.timestamp() * 1e6)
    elif isinstance(target_start_time, float) and isinstance(target_end_time, float):
        target_start_us = round(target_start_time * 1e6)
        target_end_us = round(target_end_time * 1e6)
    else:
        raise TypeError("Target start and end time should be in the same format")

    if isinstance(start_time, dt.datetime) and isinstance(end_time, dt.datetime):
        start_time_us = round(start_time.timestamp() * 1e6)
        end_time_us = round(end_time.timestamp() * 1e6)
    elif isinstance(start_time, float) and isinstance(end_time, float):
        start_time_us = round(start_time * 1e6)
        end_time_us = round(end_time * 1e6)
        start_time = dt.datetime.fromtimestamp(start_time, tz=dt.timezone.utc)
        end_time = dt.datetime.fromtimestamp(end_time, tz=dt.timezone.utc)
    else:
        raise TypeError("Measurement start and end time should be in the same format")

    n_ipps = int((end_time_us - start_time_us) // exp_def.t_ipp_usec)
    if not target_relative_time:
        target_start_us -= start_time_us
        target_end_us -= start_time_us

    # Create output dir
    output_dir.mkdir(parents=True, exist_ok=True)

    simulator = PulseSimulator(
        exp_def,
        trajectory_function,
        receiver_chain,
        noise_sigma,
        snr_function,
        n_channels=len(exp_def.rx_channels),
        beam=beam,
        beam_params=beam_params,
    )
    exp_def = simulator.exp
    rx_samps = simulator.rx_stop - simulator.rx_start
    ipp_data = np.empty((len(exp_def.rx_channels), n_ipps, rx_samps), dtype=np.complex64)
    with simulation_progress(progress, n_ipps, "Simulating H5") as progress_bar:
        for i in range(n_ipps):
            ipp_data[:, i, :] = simulator.record_rx(i, target_start_us, target_end_us)
            if progress_bar is not None:
                progress_bar.update()

    # Split data to files
    n_samps = n_ipps * exp_def.ipp_samps
    n_files = -(n_samps // -exp_def.samples_per_file)
    ipps_per_file = exp_def.samples_per_file // exp_def.ipp_samps
    with simulation_progress(progress, n_files, "Writing H5") as progress_bar:
        for i in range(n_files):
            # Extract data for relevant ipps
            first_ipp = i * ipps_per_file
            data = ipp_data[:, first_ipp : first_ipp + ipps_per_file]

            # Calculate file start and end
            file_start_time = start_time + dt.timedelta(
                microseconds=i * exp_def.samples_per_file * exp_def.t_samp_usec
            )
            file_end_time = file_start_time + dt.timedelta(
                microseconds=(data.shape[1] * exp_def.ipp_samps * exp_def.t_samp_usec)
            )
            # Declare file name and location
            output_file = output_dir / (
                file_start_time.strftime("%Y-%m-%dT%H.%M.%S.%f").replace(":", ".") + "000000.h5"
            )

            # Write data
            with h5py.File(output_file, "w") as h5file:
                # Add attributes
                h5file.attrs["filename"] = output_file.name
                h5file.attrs["date"] = file_start_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[0:10]
                h5file.attrs["path"] = str(output_file)
                h5file.attrs["record_start_time"] = file_start_time.strftime("%Y-%m-%dT%H:%M:%S.%f")
                h5file.attrs["record_end_time"] = file_end_time.strftime("%Y-%m-%dT%H:%M:%S.%f")
                h5file.attrs["fir_filter"] = str(exp_def.fir_filter)

                # Create dataset
                h5file.create_dataset("data", data=data)
                h5file.create_dataset("rx_channels", data=exp_def.rx_channels)
                if include_tx_signal:
                    # TODO: Add a radardef loader that exposes this full-IPP TX monitor alongside
                    # the MU-style RX windows. The MU loader only reads the RX dataset.
                    tx = np.asarray(
                        [simulator.record_tx(ipp) for ipp in range(first_ipp, first_ipp + data.shape[1])],
                        dtype=np.complex64,
                    )
                    monitor = h5file.create_dataset("tx_monitor", data=tx)
                    if exp_def.tx_channel is not None:
                        monitor.attrs["tx_channel"] = exp_def.tx_channel
            if progress_bar is not None:
                progress_bar.update()

    return output_dir


def generate_rx_vectors(
    exp: ExpDef,
    ipp_n: int,
    is_object_present: bool,
    tx_wave: npt.NDArray[np.complex64],
    trajectory_function: TrajectoryFunction,
    beam: Array | None = None,
    beam_params: ArrayParams | None = None,
    noise_sigma: float | None = None,
    snr_function: Callable | None = None,
) -> npt.NDArray:
    """
    Generate rx vectors for each channel.

    Args:
        exp: Experiment definition.
        ipp_n: Ipp index
        is_object_present: Should an object be present in the data.
        tx_wave: Transmitted wave.
        trajectory_function: Function modeling the trajectory over time.
        beam (optional): Beam of the radar stations. Only optional if no object is present.
        beam_params (optional): Beam paramters of the radar stations. Only optional if no object is present.
        noise_sigma (optional): Noise.
        snr_function (optional): Function modeling the signal to noise ratio over time.
    Returns:
        Rx waves for one ipp in the shape (Channels, rx_samps)
    """

    rx_samps = int((exp.t_rx_end_usec - exp.t_rx_start_usec) / exp.t_samp_usec)
    rx_vector = np.zeros((len(exp.rx_channels), rx_samps), np.complex64)

    if is_object_present:
        samp_ind = ipp_n * exp.ipp_samps
        tx_start_ind = samp_ind + (exp.t_tx_start_usec / exp.t_samp_usec)
        t_tx_seconds = (np.arange(len(tx_wave)) / exp.sample_rate) + (tx_start_ind / exp.sample_rate)
        two_way_range, rx_k_vecs = trajectory_function(t_tx_seconds)
        if not isinstance(two_way_range, np.ndarray):
            two_way_range = np.array([two_way_range])
        # Check so that range is noticable within the signal, otherwise skip
        if is_range_within_rx_gate(range=two_way_range[0], exp=exp):
            # Generate rx_wave per channel
            rx_waves = np.zeros((len(exp.rx_channels), len(tx_wave)), np.complex64)
            rx_waves[:] = generate_rx_wave(
                exp=exp,
                tx_wave=tx_wave,
                snr=snr_function(t_tx_seconds) if snr_function else 1.0,
                ranges=two_way_range,
                noise_sigma=noise_sigma,
            )
            # If beam available add channel specifics
            if beam and beam_params:
                chs = beam.channel_signals(rx_k_vecs, beam_params)
                rx_waves *= chs if chs.ndim > 1 else chs.reshape(len(exp.rx_channels), 1)

            # allocate the wave correctly within the rx interval
            tx_rx_start_delta = int((exp.t_rx_start_usec - exp.t_tx_start_usec) / exp.t_samp_usec)
            range_gate = range_to_range_gate(two_way_range[0], exp.sample_rate)
            rx_wave_start_samp = range_gate - tx_rx_start_delta

            # Check so that signal fits, else just extract the samps that is within the rx interval
            if (rx_wave_start_samp + rx_waves.shape[1]) > rx_samps:
                n_samps = rx_samps - rx_wave_start_samp
            else:
                n_samps = rx_waves.shape[1]

            rx_vector[:, rx_wave_start_samp : rx_wave_start_samp + n_samps] += rx_waves[:, :n_samps]

    return rx_vector


def generate_rx_wave(
    exp: ExpDef,
    tx_wave: npt.NDArray[np.complex64],
    ranges: npt.NDArray,
    snr: float,
    noise_sigma: float | None = None,
) -> npt.NDArray[np.complex64]:
    """
    Generate an rx wave from the existing tx wave based on what range the object is at.

    Args:
        exp: Experiment definition
        tx_wave: the transmitted wave
        ranges: array of range of object.
        snr: signal to noise ratio.
        noise_sigma (optional): noise
    Returns:
        reciver wave
    """

    if noise_sigma:
        amp = np.sqrt(snr * 2 * noise_sigma**2)
    else:
        amp = np.sqrt(snr)
    # Calculate phase
    phase = np.mod(ranges / exp.wavelength, 1) * np.pi * 2
    # Generate rx wave
    rx_wave = tx_wave * amp * np.exp(1j * phase)

    return rx_wave


def is_range_within_rx_gate(range: float, exp: ExpDef) -> bool:
    """
    For any given range, would it be detected within the rx interval relative to tx start

    Args:
        range: range oj object
        exp: experiment parameters
    Returns:
        If the range gate would be detected within the rx interval at the given range.
    """
    # Convert range to amount of samples
    range_gate = range_to_range_gate(range, exp.sample_rate)
    # What is the sample index of the range gate relative to the tx start
    sample_index = (exp.t_tx_start_usec / exp.t_samp_usec) + range_gate
    # is that sample index within the rx interval? Otherwise it can not be read
    return sample_index >= (exp.t_rx_start_usec / exp.t_samp_usec) and sample_index < (
        exp.t_rx_end_usec / exp.t_samp_usec
    )
