"""Check that the configuration produces the correct data."""

from types import SimpleNamespace

import numpy as np
import pytest
from radardef.radar_stations.mu.experiments import mu_exp
from radardef.types import ExpDef

from hardtarget.constants import Impl, ReceiverChainModel
from hardtarget.target_estimation.gmf.gmf_process import GMFProcess
from hardtarget.target_estimation.gmf.types import GMFCfgParams


@pytest.fixture
def experiment() -> ExpDef:
    return ExpDef(
        name="test",
        radar_frequency=927.2,
        t_ipp_usec=80,
        t_samp_usec=1,
        t_tx_start_usec=8,
        t_tx_end_usec=20,
        t_rx_start_usec=24,
        t_rx_end_usec=72,
        baud_length_usec=4,
        code=np.array([1, -1, 1]),
        tx_channel="test",
        rx_channels=["test"],
        fir_filter=ReceiverChainModel.triangular_fir,
        samples_per_file=400,
    )


def _process(exp: ExpDef, cfg: GMFCfgParams) -> GMFProcess:
    # same idea as in gmf recover test
    reader = SimpleNamespace(
        exp_def=exp,
        cache_state=False,
        epoch_bounds=(0, exp.samples_per_file * exp.t_samp_usec),
        read=lambda channel, start, length: np.arange(start, start + length, dtype=np.complex64),
    )
    return GMFProcess(cfg, reader, impl=Impl.numpy)


def test_tx_and_rx_window_matches(
    experiment: ExpDef,
    frequency_decimation: int,
) -> None:
    # We can use the triangular filter here to easily test - it should have one sample on each side
    # and we can @pytest.mark.parametrize on frequency_decimation, tx windows, delays, sample
    # offsets, and stuff
    cfg = GMFCfgParams(
        n_ipp=3,
        ipp_offset=0,
        samp_offset=0,
        tx_delay=0,
        min_range_gate=18,
        max_range_gate=28,
        range_gate_step=3,
        range_gate_sub_resolution=4,
        frequency_decimation=frequency_decimation,
    )
    process = _process(experiment, cfg)
    pro = process.pro_params
    expected_gates = np.array([])
    expected_stencil = np.array([])
    np.testing.assert_array_equal(pro.tx_stencil, expected_stencil)


def test_default_range_limit_includes_last_complete_mu_window() -> None:
    cfg = GMFCfgParams(
        min_range_gate=81,
        max_range_gate=-1,
        range_gate_sub_resolution=10,
        frequency_decimation=4,
    )
    pro = _process(mu_exp, cfg).pro_params

    tx_samp_indexes = np.argwhere(pro.tx_stencil == True).flatten()

    # the MU code padding should sum to 28 because
    # the causal delay is 1.1 output samples, so when we slide the template across one output sample
    # we will at some point spill over into sample 28. for example if we have 0.75 offset the
    # trailing power ends up in 26 + 1.1 + 0.75 = 27.85.
    assert np.sum(pro.tx_stencil) == 28, "Delay is not included"
    assert (np.diff(tx_samp_indexes) == 1).all(), "Tx samples are not in sequence"
