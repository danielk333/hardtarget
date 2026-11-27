"""Verify H5 file layout, IPP boundaries, and RX readback."""

import datetime as dt

import h5py
import numpy as np
import pytest
from pyant.models.array import Array, ArrayParams
from radardef import RadarDef
from scipy.constants import c

from hardtarget.constants import ReceiverChainModel
from hardtarget.data_simulation import simulate_h5
from hardtarget.data_simulation.pulse_simulator import PulseSimulator


@pytest.mark.parametrize("include_tx_signal", [False, True])
def test_h5_file_layout_and_readback(pulse_experiment, tmp_path, include_tx_signal):
    code = pulse_experiment.code
    exp = pulse_experiment.copy(
        rx_channels=[1, 2],
        tx_channel="monitor",
        samples_per_file=2 * pulse_experiment.ipp_samps,
        code=np.stack((code, -code, np.ones_like(code))),
    )
    n_ipps = 3
    start_s = 1.0
    duration_us = n_ipps * exp.t_ipp_usec
    range_m = 40 * c / exp.sample_rate
    direction = np.array([0.5, 0.0, np.sqrt(0.75)])

    # An off-axis echo has a different phase in each channel.
    antennas = np.zeros((3, 1, 2))
    antennas[0, 0, 1] = exp.wavelength / 2
    beam = Array(antennas=antennas)
    beam_params = ArrayParams(
        pointing=np.array([0.0, 0.0, 1.0]),
        frequency=exp.radar_frequency * 1e6,
        polarization=beam.polarization,
    )

    def trajectory(t):
        return np.full(t.shape, range_m), direction

    path = simulate_h5(
        output_dir=tmp_path,
        exp_def=exp,
        start_time=start_s,
        end_time=start_s + duration_us * 1e-6,
        target_start_time=0.0,
        target_end_time=duration_us * 1e-6,
        target_relative_time=True,
        trajectory_function=trajectory,
        beam=beam,
        beam_params=beam_params,
        include_tx_signal=include_tx_signal,
        receiver_chain=ReceiverChainModel.none,
    )

    simulator = PulseSimulator(
        exp, trajectory, ReceiverChainModel.none, n_channels=2, beam=beam, beam_params=beam_params
    )
    rx = np.asarray([simulator.record_rx(ipp, 0, duration_us) for ipp in range(n_ipps)], dtype=np.complex64)
    tx = np.asarray([simulator.record_tx(ipp) for ipp in range(n_ipps)], dtype=np.complex64)
    assert np.any(rx[:, 0] != rx[:, 1]), "The test echo should be different between the two RX channels"

    first_file, last_file = sorted(path.glob("*.h5"))
    start_time = dt.datetime.fromtimestamp(start_s, tz=dt.timezone.utc).replace(tzinfo=None)
    for file_path, ipps in ((first_file, slice(0, 2)), (last_file, slice(2, 3))):
        with h5py.File(file_path, "r") as file:
            assert dt.datetime.fromisoformat(file.attrs["record_start_time"]) == start_time + dt.timedelta(
                microseconds=ipps.start * exp.t_ipp_usec
            )
            assert dt.datetime.fromisoformat(file.attrs["record_end_time"]) == start_time + dt.timedelta(
                microseconds=ipps.stop * exp.t_ipp_usec
            )
            assert file.attrs["fir_filter"] == ReceiverChainModel.none
            np.testing.assert_array_equal(file["rx_channels"][:], exp.rx_channels)
            assert file["data"].dtype == np.complex64
            np.testing.assert_array_equal(
                file["data"][:],
                rx[ipps].transpose(1, 0, 2),
                err_msg=f"Wrong channel or IPP order in {file_path.name}",
            )
            assert ("tx_monitor" in file) == include_tx_signal
            if include_tx_signal:
                monitor = file["tx_monitor"]
                assert monitor.attrs["tx_channel"] == exp.tx_channel
                np.testing.assert_array_equal(
                    monitor[:], tx[ipps], err_msg=f"Wrong TX monitor samples in {file_path.name}"
                )

    loader = RadarDef().load_data(path, exp_def=exp.copy(tx_channel=None))
    assert loader is not None
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    rx_end = exp.t_rx_end_usec // exp.t_samp_usec
    for i, channel in enumerate(exp.rx_channels):
        expected_rx = np.zeros((n_ipps, exp.ipp_samps), dtype=np.complex64)
        expected_rx[:, rx_start:rx_end] = rx[:, i]
        assert loader.bounds(channel) == (0, expected_rx.size)
        np.testing.assert_array_equal(
            loader.read(channel, 0, expected_rx.size),
            expected_rx.ravel(),
            err_msg=f"Wrong padded RX readback for H5 channel {channel}",
        )
