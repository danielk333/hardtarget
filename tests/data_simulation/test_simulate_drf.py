"""Verify Digital RF channel layout, sample indexing, and metadata."""

from configparser import ConfigParser

import numpy as np
import pytest
from radardef import RadarDef
from radardef.types import BoundParams, Metaparam
from scipy.constants import c

from hardtarget.constants import ReceiverChainModel
from hardtarget.data_simulation import DRFSimParams, simulate_drf
from hardtarget.data_simulation.pulse_simulator import PulseSimulator


@pytest.mark.parametrize(
    ("tx_channel", "include_tx", "recorded_channel"),
    [
        ("rx", None, "rx"),
        ("monitor", None, "monitor"),
        (None, True, "rx"),
        ("monitor", False, None),
        (None, None, None),
    ],
)
def test_drf_channels_and_metadata(pulse_experiment, tmp_path, tx_channel, include_tx, recorded_channel):
    rx_channel = "rx"
    code = pulse_experiment.code
    exp = pulse_experiment.copy(rx_channels=[rx_channel], tx_channel=tx_channel, code=np.stack((code, -code)))
    range_m = 40 * c / exp.sample_rate
    path = tmp_path / "observation.drf"
    # Start at the second IPP to verify that the file uses the original sample indices.
    first_ipp = 1
    n_ipps = 2
    start_sample = first_ipp * exp.ipp_samps
    ipps = range(first_ipp, first_ipp + n_ipps)
    start_usec = ipps.start * exp.t_ipp_usec
    end_usec = ipps.stop * exp.t_ipp_usec
    bounds = BoundParams(ts_start_usec=1_000_000, ts_end_usec=1_000_000 + end_usec - start_usec)
    params = DRFSimParams(
        start_time_us=start_usec,
        end_time_us=end_usec,
        target_start_time_us=start_usec,
        target_end_time_us=end_usec,
        tx_amp=2.0,
    )

    def record(include_tx_signal, clobber=False):
        return simulate_drf(
            output_path=path,
            range_function=lambda _: range_m,
            sim_params=params,
            exp_def=exp,
            bounds_params=bounds,
            include_tx_signal=include_tx_signal,
            clobber=clobber,
            file_cadence_millisecs=1,
            dtype=np.complex64,
            receiver_chain=ReceiverChainModel.none,
        )

    if include_tx is False:
        record(True)
        assert (path / tx_channel).is_dir()
    recorded_rx = record(include_tx, clobber=include_tx is False)

    metadata = ConfigParser()
    metadata.read(path / "metadata.ini")
    assert metadata[Metaparam.EXPERIMENT]["tx_channel"] == (recorded_channel or "")
    assert metadata[Metaparam.EXPERIMENT]["fir_filter"] == ReceiverChainModel.none
    loader = RadarDef().load_data(path, exp_def=exp.copy(tx_channel=recorded_channel))
    assert loader is not None
    assert loader.epoch_bounds == bounds

    channels = {rx_channel}
    if recorded_channel is not None:
        channels.add(recorded_channel)
    assert set(loader.channels) == channels

    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    rx_end = exp.t_rx_end_usec // exp.t_samp_usec
    simulator = PulseSimulator(exp, lambda _: (range_m, None), receiver_chain=ReceiverChainModel.none)
    expected_rx = np.zeros((n_ipps, exp.ipp_samps), dtype=np.complex64)
    expected_rx[:, rx_start:rx_end] = [simulator.record_rx(ipp, start_usec, end_usec)[0] for ipp in ipps]
    expected_tx = params.tx_amp * np.asarray([simulator.record_tx(ipp) for ipp in ipps], dtype=np.complex64)
    if recorded_channel == rx_channel:
        expected_rx += expected_tx
    elif recorded_channel is not None:
        np.testing.assert_array_equal(
            loader.read(recorded_channel, start_sample, expected_tx.size),
            expected_tx.ravel(),
            err_msg="Wrong samples in the separate DRF TX channel",
        )
    np.testing.assert_array_equal(
        loader.read(rx_channel, start_sample, expected_rx.size),
        expected_rx.ravel(),
        err_msg="Wrong samples in the on-disk DRF RX channel",
    )
    np.testing.assert_array_equal(
        recorded_rx, expected_rx.ravel(), err_msg="The returned DRF RX samples differ from the recording"
    )
