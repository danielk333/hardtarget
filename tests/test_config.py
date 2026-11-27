"""Check that the configuration produces the correct data."""

from types import SimpleNamespace

import numpy as np
import pytest
from radardef.radar_stations.mu.experiments import mu_exp
from radardef.types import ExpDef

from hardtarget.constants import Impl, ReceiverChainModel
from hardtarget.target_estimation.dpt.dpt_process import DPTProcess
from hardtarget.target_estimation.dpt.types import DPTCfgParams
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


def _reader(exp: ExpDef) -> SimpleNamespace:
    # same idea as in gmf recover test
    return SimpleNamespace(
        exp_def=exp,
        cache_state=False,
        epoch_bounds=(0, exp.samples_per_file * exp.t_samp_usec),
        read=lambda channel, start, length: np.arange(start, start + length, dtype=np.complex64),
    )


@pytest.mark.parametrize("frequency_decimation", [1, 2, 4])
def test_tx_and_rx_window_matches(
    experiment: ExpDef,
    frequency_decimation: int,
) -> None:
    cfg = GMFCfgParams(
        n_ipp=3,
        ipp_offset=0,
        samp_offset=0,
        tx_delay=0,
        min_range_gate=20,
        max_range_gate=30,
        range_gate_step=3,
        range_gate_sub_resolution=4,
        frequency_decimation=frequency_decimation,
    )
    process = GMFProcess(cfg, _reader(experiment), impl=Impl.numpy)
    pro = process.pro_params
    np.testing.assert_array_equal(
        pro.range_gates, list(range(20, 30, 3)), err_msg="Incorrect range labels for the stepped search"
    )
    tx, rx, _ = process.get_data(0, pro.read_length, sub_resolution=cfg.range_gate_sub_resolution)
    tx_samples = np.flatnonzero(pro.tx_stencil)
    assert tx.shape[0] % (cfg.n_ipp * frequency_decimation) == 0
    # GMF pairs each gate's RX window with one column of the TX templates.
    for gate, relative_gate in zip(pro.range_gates, pro.rel_rgs, strict=True):
        rx_window = rx[pro.il1_rx_window_indices + relative_gate]
        assert rx_window.shape == tx[:, 0].shape, (
            f"Gate {gate} supplies {rx_window.size} RX samples for {tx.shape[0]} TX samples"
        )
        np.testing.assert_array_equal(
            rx_window,
            tx_samples + gate,
            err_msg=f"RX window for gate {gate} must match the TX window shifted by the propagation lag",
        )


def test_dpt_lag_and_acceleration_spacing_with_prefilter_decimation(experiment: ExpDef) -> None:
    exp = experiment.copy(t_rx_start_usec=0)
    cfg = DPTCfgParams(
        n_ipp=2,
        ipp_delay_parameter=1,
        min_range_gate=20,
        max_range_gate=30,
        pre_filter_decimation=True,
        frequency_decimation=2,
    )
    pro = DPTProcess(cfg, _reader(exp), impl=Impl.numpy).pro_params

    # Four recorded samples per FFT sample and one IPP in the phase difference.
    ipp_s = exp.t_ipp_usec * 1e-6
    assert pro.decimated_ipp_delay_parameter == exp.ipp_samps // 4
    assert pro.accelerations.size == exp.ipp_samps // 4
    np.testing.assert_allclose(
        np.diff(pro.accelerations),
        exp.wavelength / ipp_s**2,
        err_msg="The DPT frequency-to-acceleration conversion must use the physical IPP lag",
    )


def test_default_range_limit_includes_last_complete_mu_window() -> None:
    cfg = GMFCfgParams(
        min_range_gate=81,
        max_range_gate=-1,
        range_gate_sub_resolution=10,
        frequency_decimation=4,
    )
    pro = GMFProcess(cfg, _reader(mu_exp), impl=Impl.numpy).pro_params

    tx_samp_indexes = np.flatnonzero(pro.tx_stencil)

    # the MU code padding should sum to 28 because
    # the causal delay is 1.1 output samples, so when we slide the template across one output sample
    # we will at some point spill over into sample 28. for example if we have 0.75 offset the
    # trailing power ends up in 26 + 1.1 + 0.75 = 27.85.
    assert np.sum(pro.tx_stencil) == 28, "Delay is not included"
    assert (np.diff(tx_samp_indexes) == 1).all(), "Tx samples are not in sequence"
