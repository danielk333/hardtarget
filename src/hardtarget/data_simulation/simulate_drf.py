"""
Digital RF simulator, used to simulate raw data in the digital rf format.
"""

import configparser
import logging
import pathlib
import re
import shutil
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import digital_rf as drf
import numpy as np
import numpy.typing as npt
from radardef.types import BoundParams, ExpDef, Expparam, Metaparam

from hardtarget.data_simulation.pulse_simulator import PulseSimulator

from .utils import DRFSimParams, simulation_progress

logger = logging.getLogger(__name__)


def simulate_drf(
    output_path: pathlib.Path | None,
    range_function: Callable,
    sim_params: DRFSimParams,
    exp_def: ExpDef,
    bounds_params: BoundParams,
    snr_function: Callable | None = None,
    compression_level: int = 0,
    dir_cadence_secs: int = 3600,
    file_cadence_millisecs: int = 1000,
    clobber: bool = False,
    include_tx_signal: bool | None = None,
    dtype: Any = np.complex128,
    receiver_chain: str | None = None,
    progress: bool = False,
) -> npt.NDArray:
    """
    Simulate unaliased echoes sampled and filtered by the experiment's receiver.

    Args:
        output_path: Path to directory to store the simulated measurement.
        range_function: Two-way propagation path length in metres at each receive time in seconds
            from the simulation epoch. Return a nonfinite value where there is no echo.
        sim_params: Simulation parameters, specifics to control the simulation.
        exp_def: Experiment parameters used to model the signal.
        bounds_params: Epoch bounds, start and end of measurement.
        snr_function (optional): Echo SNR as a function of receive time in seconds.
        compression_level (optional): Compression level on the raw data.
        dir_cadence_secs (optional): int = 3600,
        file_cadence_millisecs (optional): int = 1000,
        clobber (optional): If old files should be overwritten, set to true.
        include_tx_signal (optional): Record the TX monitor. Defaults to whether the experiment
            defines a TX channel. When enabled without a TX channel, record TX in the RX channel.
            If overriding the default, pass the corresponding tx_channel in the experiment
            definition used for analysis. Use None there for modeled TX.
        dtype (optional): Data type
        receiver_chain (optional): Receiver model. Defaults to exp_def.fir_filter.
            Use "none" to sample directly at the recorded rate.
        progress (optional): Show progress as IPPs are generated and written.

    Returns:
        The RX stream, including TX if both use the same channel.
    """

    def trajectory(time_s: npt.NDArray) -> tuple[npt.ArrayLike, None]:
        return range_function(time_s), None

    simulator = PulseSimulator(
        exp_def, trajectory, receiver_chain, noise_sigma=sim_params.noise_sigma, snr_function=snr_function
    )
    exp_def = simulator.exp
    rx_channel = exp_def.rx_channels[0]
    tx_channel = exp_def.tx_channel
    if include_tx_signal is False:
        tx_channel = None
    elif include_tx_signal is True and tx_channel is None:
        tx_channel = rx_channel
    exp_def = exp_def.copy(rx_channels=[rx_channel], tx_channel=tx_channel)
    shared_channel = tx_channel is not None and str(tx_channel) == str(rx_channel)
    ipp_samp = exp_def.ipp_samps
    first_ipp = sim_params.start_time_us // exp_def.t_ipp_usec
    last_ipp = sim_params.end_time_us // exp_def.t_ipp_usec
    samp_t0 = first_ipp * ipp_samp
    samp_t1 = last_ipp * ipp_samp
    simulated_signal = np.zeros((samp_t1 - samp_t0,), dtype=dtype)

    def open_writer(directory: Path) -> drf.DigitalRFWriter:
        return drf.DigitalRFWriter(
            str(directory),  # directory
            dtype,  # dtype
            dir_cadence_secs,  # subdir cadence secs    => one dir per hour
            file_cadence_millisecs,  # file cadence millisecs => one file per second
            samp_t0,  # start global index
            1_000_000,  # sample rate numerator
            int(exp_def.t_samp_usec),  # sample rate denominator
            uuid_str="tbd",
            compression_level=compression_level,
            checksum=False,
            num_subchannels=1,
            is_continuous=True,
            marching_periods=False,
        )

    with ExitStack() as writers:
        rx_writer = tx_writer = None
        if output_path is not None:
            output_path = pathlib.Path(output_path)
            output_path.mkdir(exist_ok=True)
            rx_directory = output_path / str(rx_channel)
            pointing_directory = output_path / "pointing"
            directories = [rx_directory, pointing_directory]
            if tx_channel is not None and not shared_channel:
                name = str(tx_channel)
                if name in ("", ".", "..", "pointing") or Path(name).name != name:
                    raise ValueError(f"Invalid DRF TX channel name '{name}'")
                tx_directory = output_path / name
                directories.append(tx_directory)
            else:
                tx_directory = None
            for directory in directories:
                if directory.exists() and (not clobber or not directory.is_dir()):
                    raise FileExistsError(f"Path '{directory}' exists")
            if clobber:
                metadata = configparser.ConfigParser()
                metadata.read(output_path / "metadata.ini")
                previous_monitor = metadata.get(Metaparam.EXPERIMENT, "tx_channel", fallback="")
                previous_rx = metadata.get(Metaparam.EXPERIMENT, "rx_channels", fallback="")
                if (
                    previous_rx == str([rx_channel])
                    and previous_monitor not in ("", ".", "..")
                    and Path(previous_monitor).name == previous_monitor
                ):
                    previous_directory = output_path / previous_monitor
                    if previous_directory not in directories and previous_directory.is_dir():
                        shutil.rmtree(previous_directory)
            for directory in directories:
                if directory.is_dir():
                    logger.info("Removing existing simulation directory '%s'", directory)
                    shutil.rmtree(directory)
                directory.mkdir()

            rx_writer = open_writer(rx_directory)
            writers.callback(rx_writer.close)
            if tx_directory is not None:
                tx_writer = open_writer(tx_directory)
                writers.callback(tx_writer.close)

        with simulation_progress(progress, last_ipp - first_ipp, "Simulating DRF") as progress_bar:
            for pid in range(first_ipp, last_ipp):
                offset = (pid - first_ipp) * ipp_samp
                signal = simulated_signal[offset : offset + ipp_samp]
                signal[simulator.rx_window] = simulator.record_rx(
                    pid, sim_params.target_start_time_us, sim_params.target_end_time_us
                )[0]
                if shared_channel:
                    signal += sim_params.tx_amp * simulator.record_tx(pid)
                if tx_writer is not None:
                    tx = sim_params.tx_amp * simulator.record_tx(pid)
                    tx_writer.rf_write(tx.astype(dtype, copy=False))
                if rx_writer is not None:
                    rx_writer.rf_write(signal)
                if progress_bar is not None:
                    progress_bar.update()

    if output_path is not None:
        meta_writer = drf.DigitalMetadataWriter(str(pointing_directory), 3600, 3600, 1, 2, "meta")

        # TODO: fix so that pointing data is correct
        pointing_data = {
            "azimuth": 0,
            "elevation": 1,
        }

        tx_start_samp = round(exp_def.t_tx_start_usec / exp_def.t_samp_usec)
        meta_writer.write(tx_start_samp, pointing_data)

        write_metadata(exp_def, bounds_params, rx_directory)

    return simulated_signal


def write_metadata(exp_def: ExpDef, bounds_params: BoundParams, dstdir: Path | None = None) -> None:
    meta = configparser.ConfigParser()
    meta.add_section(Metaparam.EXPERIMENT)
    meta.add_section(Metaparam.BOUNDS)
    exp = meta[Metaparam.EXPERIMENT]
    bounds = meta[Metaparam.BOUNDS]

    for key, value in asdict(exp_def).items():
        if key == "tx_channel":
            exp[key] = "" if value is None else str(value)
            continue
        if key == "name":
            result = re.search(r"^(\D*)(.*)$", value)
            exp[Expparam.NAME] = result.group(1)[:-1] if result else "unknown"
            exp[Expparam.VERSION] = result.group(2) if result else "unknown"
            continue
        if value is not None:
            exp[key] = str(value)

    for key, value in bounds_params._asdict().items():
        if value is not None:
            bounds[key] = str(value)
    # write metadata file
    if dstdir:
        metafile = dstdir.parent / "metadata.ini"
        with open(metafile, "w") as f:
            meta.write(f)
