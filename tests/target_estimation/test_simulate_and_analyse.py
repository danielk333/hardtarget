"""Recover a known noiseless trajectory through the public DRF and analysis APIs."""

from pathlib import Path

import numpy as np
import pytest
from radardef.radar_stations.eiscat.experiments import load_radar_code
from radardef.types import BoundParams, ExpDef
from scipy.constants import c

from hardtarget import load_analysed_data, target_estimation
from hardtarget.constants import Impl, ReceiverChainModel, TargetEstimationMethod
from hardtarget.data_simulation import DRFSimParams, simulate_drf
from hardtarget.target_estimation import DPTCfgParams, GMFCfgParams


@pytest.fixture(scope="module")
def observation(tmp_path_factory):
    code = load_radar_code("leo_bpark")
    tx_start_us = 82
    baud_us = 10
    exp = ExpDef(
        name="leo_bpark_2.0",
        radar_frequency=929.6,
        t_ipp_usec=20_000,
        t_samp_usec=1,
        rx_channels=["uhf"],
        tx_channel="uhf",
        t_tx_start_usec=tx_start_us,
        t_tx_end_usec=tx_start_us + code.shape[-1] * baud_us,
        t_rx_start_usec=0,
        t_rx_end_usec=20_000,
        baud_length_usec=baud_us,
        fir_filter=ReceiverChainModel.b414d15_gaus,
        samples_per_file=12_800_000,
        code=code,
    )
    n_ipp = 4
    # TODO: Test lag = 1 or 3, currently that makes it crash i think?
    dpt_delay_ipps = n_ipp // 2
    integration_count = 3
    ipp_s = exp.t_ipp_usec * 1e-6
    integration_s = n_ipp * ipp_s
    duration_us = integration_count * n_ipp * exp.t_ipp_usec
    range_gate = 6671
    initial_range_m = (range_gate + 0.05) * c / exp.sample_rate
    initial_velocity_mps = 20.125 * exp.wavelength / integration_s
    # Phase differencing gives a tone at acceleration * lag / wavelength.
    dpt_lag_s = dpt_delay_ipps * ipp_s
    acceleration_mps2 = exp.wavelength / (dpt_lag_s * (integration_s - dpt_lag_s))

    def apparent_range(time_s):
        return initial_range_m + initial_velocity_mps * time_s + 0.5 * acceleration_mps2 * time_s**2

    data_path = tmp_path_factory.mktemp("simulate_and_analyse") / "recording.drf"
    epoch_us = 1_445_511_612_800_000
    simulate_drf(
        output_path=data_path,
        range_function=apparent_range,
        sim_params=DRFSimParams(end_time_us=duration_us, target_end_time_us=duration_us),
        exp_def=exp,
        bounds_params=BoundParams(ts_start_usec=epoch_us, ts_end_usec=epoch_us + duration_us),
        dtype=np.complex64,
    )
    time_s = np.arange(integration_count) * integration_s
    truth = (
        time_s,
        apparent_range(time_s),
        initial_velocity_mps + acceleration_mps2 * time_s,
        acceleration_mps2,
    )
    return data_path, exp, n_ipp, dpt_delay_ipps, range_gate, truth


class TestTargetEstimation:
    @pytest.mark.parametrize("implementation", [Impl.numpy, Impl.c])
    @pytest.mark.parametrize("refine_doppler", [False, True])
    def test_dpt(self, implementation, refine_doppler, observation, tmp_path, plot):
        self.run_test(
            TargetEstimationMethod.fdpt, implementation, refine_doppler, observation, tmp_path, plot
        )

    @pytest.mark.parametrize("implementation", [Impl.numpy, Impl.c])
    @pytest.mark.parametrize("refine_doppler", [False, True])
    def test_gmf(self, implementation, refine_doppler, observation, tmp_path, plot):
        self.run_test(
            TargetEstimationMethod.fgmf, implementation, refine_doppler, observation, tmp_path, plot
        )

    @pytest.mark.cuda
    def test_gmf_cuda(self, observation, tmp_path, plot):
        self.run_test(TargetEstimationMethod.fgmf, Impl.cuda, False, observation, tmp_path, plot)

    def run_test(self, method, implementation, refine_doppler, observation, tmp_path: Path, plot):
        data_path, exp, n_ipp, dpt_delay_ipps, range_gate, truth = observation
        time_s, range_m, range_rate_mps, acceleration_mps2 = truth
        ipp_s = exp.t_ipp_usec * 1e-6
        integration_s = n_ipp * ipp_s
        acceleration_search_limit = 1.5 * abs(acceleration_mps2)
        common = dict(
            n_ipp=n_ipp,
            num_cohints_per_file=2,
            min_range_gate=range_gate - 8,
            max_range_gate=range_gate + 9,
            min_acceleration=-acceleration_search_limit,
            max_acceleration=acceleration_search_limit,
            refine_doppler=refine_doppler,
        )
        if method == TargetEstimationMethod.fdpt:
            config = DPTCfgParams(**common, ipp_delay_parameter=dpt_delay_ipps)
            lag_s = dpt_delay_ipps * ipp_s
            # The phase-difference tone spans T - lag and has frequency a * lag / wavelength.
            acceleration_bin_mps2 = exp.wavelength / (lag_s * (integration_s - lag_s))
        else:
            config = GMFCfgParams(**common, acceleration_steps=7)
            acceleration_bin_mps2 = (config.max_acceleration - config.min_acceleration) / (
                config.acceleration_steps - 1
            )

        output = tmp_path / "analysis"
        target_estimation(
            data=data_path,
            exp_def=exp,
            config=config,
            method_lib=method,
            implementation=implementation,
            end_time=len(time_s) * integration_s,
            relative_time=True,
            output=output,
        )
        result, _, _, _ = load_analysed_data(output)
        range_limit_m = c / (2 * exp.sample_rate)
        range_rate_limit_mps = exp.wavelength / (2 * integration_s)
        # A noiseless estimate on the nearest grid point can differ by half a bin.
        acceleration_limit_mps2 = acceleration_bin_mps2 / 2
        tolerances = (
            (result.ranges, range_m, range_limit_m, "Two-way range [m]"),
            (result.range_rates, range_rate_mps, range_rate_limit_mps, "Two-way range rate [m/s]"),
            (result.range_accelerations, acceleration_mps2, acceleration_limit_mps2, "Acceleration [m/s^2]"),
        )
        np.testing.assert_allclose(
            result.t, time_s, rtol=0, atol=1e-12, err_msg="Integration timestamps or count are incorrect"
        )
        if plot:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(len(tolerances), 1, sharex=True, layout="constrained")
            for ax, (actual, expected, limit, label) in zip(axes, tolerances):
                ax.plot(result.t, actual - expected, ".-")
                ax.axhspan(-limit, limit, alpha=0.15)
                ax.set_ylabel(label)
            fig.suptitle("Residuals and tolerances")
            axes[-1].set_xlabel("Time [s]")
            plt.show()

        for actual, expected, limit, label in tolerances:
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=limit, err_msg=f"{label} outside its expected resolution"
            )


@pytest.mark.parametrize("tx_channel", [None, "rx", "monitor"])
def test_gmf_recovers_echo_with_recorded_or_modeled_tx(pulse_experiment, tmp_path, tx_channel):
    exp = pulse_experiment.copy(rx_channels=["rx"], tx_channel=tx_channel)
    range_m = 40 * c / exp.sample_rate
    duration_us = 2 * exp.t_ipp_usec
    noise_sigma = 1e-6
    path = tmp_path / "observation.drf"
    simulate_drf(
        output_path=path,
        range_function=lambda _: range_m,
        sim_params=DRFSimParams(
            end_time_us=duration_us, target_end_time_us=duration_us, noise_sigma=noise_sigma
        ),
        exp_def=exp,
        bounds_params=BoundParams(ts_start_usec=0, ts_end_usec=duration_us),
        snr_function=lambda _: 1 / (2 * noise_sigma**2),
    )

    # Invert the metadata code so the phase reveals accidental use of modeled TX.
    if tx_channel is not None:
        exp = exp.copy(code=-exp.code)
    results = target_estimation(
        data=path,
        exp_def=exp,
        config=GMFCfgParams(
            n_ipp=2,
            min_range_gate=33,
            max_range_gate=52,
            min_acceleration=0,
            max_acceleration=0,
            cache=False,
        ),
        implementation=Impl.numpy,
        method_lib=TargetEstimationMethod.fgmf,
        end_time=duration_us * 1e-6,
        relative_time=True,
    )
    [(result, _, _, _)] = results["data"].values()
    np.testing.assert_allclose(
        result.ranges, range_m, rtol=0, atol=1e-6, err_msg="Echo range changed with TX source"
    )
    expected_phase = np.exp(2j * np.pi * (range_m % exp.wavelength) / exp.wavelength)
    np.testing.assert_allclose(
        np.exp(1j * result.phases),
        expected_phase,
        rtol=0,
        atol=1e-5,
        err_msg="Analysis used the wrong TX reference",
    )
