import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from radardef.radar_stations.eiscat.experiments.leo_bpark import leo_bpark_2_1u
from radardef.radar_stations.mu.experiments import mu_exp
from radardef.types import BoundParams, ExpDef
from scipy import constants

from hardtarget.analyse import analyse
from hardtarget.constants import AnalysisMethod, Impl
from hardtarget.data_simulation import DRFSimParams, simulate_drf
from hardtarget.data_simulation.simulate_h5 import simulate_h5
from hardtarget.echo_search.types import EchoSearchCfgParams, EchoSearchOutArgs
from hardtarget.plotting.load_data import load_analysed_data
from hardtarget.target_estimation.types import MFOutArgs, TargetEstimationCfgParams


@pytest.mark.parametrize("method", [AnalysisMethod.target_estimation, AnalysisMethod.echo_search])
@pytest.mark.parametrize("impl", [Impl.numpy, Impl.c])
@pytest.mark.parametrize("exp", [mu_exp, leo_bpark_2_1u])
def test_decimation(method: AnalysisMethod, impl: Impl, exp: ExpDef):

    if method is AnalysisMethod.echo_search and impl == Impl.numpy:
        pytest.skip("TODO: Echo search verification")

    start_s = max(exp.t_rx_start_usec, exp.t_tx_end_usec) * 1e-6
    end_s = (exp.t_rx_end_usec - (exp.t_tx_end_usec - exp.t_tx_start_usec)) * 1e-6
    z = (round((start_s + 0.1 * (end_s - start_s)) * exp.sample_rate) / exp.sample_rate) * constants.c / 2
    p0 = np.array([10e3, 10e3, z])
    v0 = np.array([-1000.0, -800.0, -1200.0])
    a0 = np.array([0.0, 0.0, 0.0])

    def traj_func(t: npt.NDArray):
        t = np.asarray(t, dtype=float)

        pos = p0[:, None] + v0[:, None] * t[None, :] + 0.5 * a0[:, None] * (t[None, :] ** 2)

        r = np.linalg.norm(pos, axis=0)
        two_way_range = 2.0 * r
        rx_k_vecs = pos / r

        return two_way_range, rx_k_vecs

    def get_true_meas(t):
        t = np.asarray(t, dtype=float)

        pos = p0[:, None] + v0[:, None] * t[None, :] + 0.5 * a0[:, None] * (t[None, :] ** 2)
        r = np.linalg.norm(pos, axis=0)

        vel_3d = v0[:, None] + a0[:, None] * t[None, :]

        unit_vecs = pos / r
        range_rate = np.sum(unit_vecs * vel_3d, axis=0)

        return 2 * r, 2 * range_rate

    config = {
        # Process
        "n_ipp": 1,
        "num_cohints_per_file": 10,
        "min_range_gate": -1,
        "max_range_gate": -1,
        "range_gate_step": 1,
        "cache": False,
        "pre_filter_decimation": True,
        # Target estimation
        "min_acceleration": -300.0,
        "max_acceleration": 300.0,
        "refine_doppler": False,
        "noise_corr_limit": 0.7,
        "tx_signal_model": True,
        # GMF
        "acceleration_steps": 10,
        # Echo
        "doppler_freq_min": -25000,
        "doppler_freq_max": 25000,
        "doppler_freq_step": 100,
        "corr_filter_limit": 0.7,
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        end_usec = 5 * exp.t_ipp_usec
        target_start_usec = exp.t_ipp_usec
        target_end_usec = 3 * exp.t_ipp_usec

        # Use a strong echo to test decimation independently of detection near threshold.
        def snr_function(_):
            return 100.0

        if exp is mu_exp:
            data_path = Path(tmp_dir) / "sim_data"
            simulate_h5(
                output_dir=data_path,
                exp_def=exp,
                start_time=0.0,
                end_time=end_usec * 1e-6,
                target_start_time=target_start_usec * 1e-6,
                target_end_time=target_end_usec * 1e-6,
                trajectory_function=traj_func,
                noise_sigma=1,
                snr_function=snr_function,
            )
        else:
            # EISCAT's named channel is stored in Digital RF.
            data_path = Path(tmp_dir) / "sim_data.drf"
            simulate_drf(
                output_path=data_path,
                exp_def=exp,
                bounds_params=BoundParams(ts_end_usec=end_usec),
                range_function=lambda t: traj_func(t)[0],
                sim_params=DRFSimParams(
                    end_time_us=end_usec,
                    target_start_time_us=target_start_usec,
                    target_end_time_us=target_end_usec,
                    noise_sigma=1,
                ),
                snr_function=snr_function,
                include_tx_signal=False,
                dtype=np.complex64,
                file_cadence_millisecs=end_usec // 1000,
            )
        t_usec = np.arange(0, end_usec, exp.t_ipp_usec)
        t = t_usec * 1e-6
        object_present = (target_start_usec <= t_usec) & (t_usec < target_end_usec)
        true_r, true_v = get_true_meas(t)

        output_path = Path(tmp_dir) / "analysis"
        analyse(
            data=data_path,
            exp_def=exp,
            config=config,
            method=method,
            implementation=impl,
            output=output_path,
        )

        if method is AnalysisMethod.echo_search:
            out: EchoSearchOutArgs
            cfg: EchoSearchCfgParams
            out, exp, cfg, pro = load_analysed_data(data_dir=output_path, method=method)

            assert ((out.max_corr >= cfg.corr_filter_limit) == object_present).all(), (
                "Object not correlated when present"
            )
            dec_range_diff = 2 * pro.decimation * constants.c / exp.sample_rate
            min_range = true_r - dec_range_diff
            max_range = true_r + dec_range_diff
            sample = out.max_corr_delay * pro.decimation + pro.range_gates[0]
            # TA BORT TX DEN SKA INTE MED, DET ÄR RX SOM SKULLE MED GÖR SAMMA I METECHO
            ranges = sample * exp.t_samp_usec * 1e-6 * constants.c

            assert np.all(ranges[object_present] >= min_range[object_present]), (
                "Range is not within the estimated error margin (lower part)"
            )
            assert np.all(ranges[object_present] <= max_range[object_present]), (
                "Range is not within the estimated error margin (upper part)"
            )

            # Verify correct range from data, correlation and SNR
        else:
            out: MFOutArgs
            cfg: TargetEstimationCfgParams
            out, exp, cfg, pro = load_analysed_data(data_dir=output_path, method=method)

            assert ((out.correlation >= cfg.noise_corr_limit) == object_present).all(), (
                "Object not correlated when present"
            )

            dec_range_diff = 2 * pro.decimation * constants.c / exp.sample_rate
            min_range = true_r - dec_range_diff
            max_range = true_r + dec_range_diff

            assert np.all(out.ranges[object_present] >= min_range[object_present]), (
                "Range is not within the estimated error margin (lower part)"
            )
            assert np.all(out.ranges[object_present] <= max_range[object_present]), (
                "Range is not within the estimated error margin (upper part)"
            )

            # Assert SNR in correct range bin is the highest
            if cfg.refine_doppler or cfg.refine_acceleration:
                assert np.all(out.range_rates[object_present] == true_v[object_present])
            else:
                # FFT bin error margin (only taking decimation into consideration not freq decimation)
                range_rate_diff = (
                    (exp.sample_rate / (pro.read_length / pro.decimation))
                    * constants.c
                    / (exp.radar_frequency * 1e6)
                )
                min_range_rate = true_v - range_rate_diff
                max_range_rate = true_v + range_rate_diff

                assert np.all(out.range_rates[object_present] >= min_range_rate[object_present]), (
                    "Range rate is not within the estimated error margin (lower bound)"
                )
                assert np.all(out.range_rates[object_present] <= max_range_rate[object_present]), (
                    "Range rate is not within the estimated error margin (upper bound)"
                )

            # out.ranges in interval

    # Data sim
    # Run GMF/DPT/ECHO
    #
    # Range within the decimation range max min
    # Make sure doppler is ok
    # Make sure accel is ok
    # SNR STILL GOOD
    # Correlation OK
