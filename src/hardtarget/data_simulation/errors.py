"""
Errors

Error estimations
"""

import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import numpy.typing as npt
from radardef.radar_stations.eiscat.experiments import load_radar_code
from radardef.types import BoundParams, ExpDef
from scipy import constants

from hardtarget import load_analysed_data
from hardtarget.analyse import target_estimation
from hardtarget.constants import Impl, ReceiverChainModel, TargetEstimationMethod
from hardtarget.target_estimation.types import MFOutArgs, TargetEstimationCfgParams, TargetEstimationProParams

from .simulate_drf import DRFSimParams, simulate_drf
from .utils import noise_generator


def numerical_voltage_jacobian(
    simulate: Callable[[npt.NDArray], npt.NDArray],
    parameters: npt.NDArray,
    steps: npt.NDArray,
) -> npt.NDArray:
    """Differentiate the recorded complex voltages with respect to real parameters."""
    columns = [
        (simulate(parameters + offset).ravel() - simulate(parameters - offset).ravel()) / (2 * step)
        for step, offset in zip(steps, np.diag(steps))
    ]
    return np.column_stack(columns)


def linearized_fit_jacobian(voltage_jacobian: npt.NDArray) -> npt.NDArray:
    """Map perturbations in stacked real and imaginary voltages to the local flat-prior MAP fit."""
    real_jacobian = np.vstack((voltage_jacobian.real, voltage_jacobian.imag))
    # Scale the columns before solving because delay, frequency and phase have different units.
    scale = np.linalg.norm(real_jacobian, axis=0)
    if np.any(scale == 0):
        raise np.linalg.LinAlgError("A fit parameter has zero voltage derivative")
    normalized = real_jacobian / scale
    if np.linalg.matrix_rank(normalized) < normalized.shape[1]:
        raise np.linalg.LinAlgError("The voltage derivatives do not identify all fit parameters")
    # QR gives the fit sensitivity K after undoing the column scaling.
    # For white quadrature noise, sigma**2 * (K @ K.T) equals inv(J.T @ Sigma_inv @ J).
    # The QR solve avoids squaring the condition number of the real Jacobian J.
    q, r = np.linalg.qr(normalized)
    return np.linalg.solve(r, q.T) / scale[:, None]


def monte_carlo_fit_errors(
    simulate: Callable[[npt.NDArray], npt.NDArray],
    fit: Callable[[npt.NDArray], npt.NDArray],
    truth: npt.NDArray,
    simulated_parameters: npt.NDArray,
    noise_sigma: npt.NDArray,
    rng: np.random.Generator,
    phase_index: int | None = None,
) -> npt.NDArray:
    """Recover parameter errors by passing noisy, simulated voltage records to the configured fit."""
    estimates = np.empty_like(truth, dtype=float)
    for index, (parameters, sigma) in enumerate(zip(simulated_parameters, noise_sigma, strict=True)):
        voltage = simulate(parameters)
        estimates[index] = fit(voltage + noise_generator(sigma, voltage.shape, rng=rng))
    errors = estimates - truth
    if phase_index is not None:
        errors[:, phase_index] = np.angle(np.exp(1j * errors[:, phase_index]))
    return errors


def linearized_mle_covariance(
    snr_db: float,
    range0: float,
    vel0: float,
    acel0: float,
    n_ipp: int = 10,
    dr: float = 10.0,
    dv: float = 1.0,
    da: float = 1.0,
) -> npt.NDArray[np.floating]:
    """TODO Docstring"""
    exp_def = ExpDef(
        name="leo_bpark",
        radar_frequency=929.6,
        t_ipp_usec=20000,
        t_samp_usec=1,
        rx_channels=["sim"],
        t_tx_start_usec=82,
        t_tx_end_usec=2002,
        t_rx_start_usec=0,
        t_rx_end_usec=20000,
        baud_length_usec=10,
        tx_channel="sim",
        t_cal_on_usec=19900.0,
        t_cal_off_usec=19997.0,
        code=load_radar_code("leo_bpark"),
        samples_per_file=12800000,
        fir_filter=ReceiverChainModel.b414d15_gaus,
    )
    snr = 10.0 ** (snr_db * 0.1)
    simulation_params = DRFSimParams(
        epoch="2021-04-12T12:15:40",
        start_time_us=0,
        end_time_us=int(n_ipp * exp_def.t_ipp_usec),
        target_start_time_us=0,
        target_end_time_us=int(n_ipp * exp_def.t_ipp_usec),
        noise_sigma=0,
        tx_amp=1,
    )

    def range_function(t: float) -> float:
        return range0 + vel0 * t + acel0 * 0.5 * t**2

    def range_function_dr(t: float) -> float:
        return range0 + dr + vel0 * t + acel0 * 0.5 * t**2

    def range_function_dv(t: float) -> float:
        return range0 + (vel0 + dv) * t + acel0 * 0.5 * t**2

    def range_function_da(t: float) -> float:
        return range0 + vel0 * t + (acel0 + da) * 0.5 * t**2

    z0 = simulate_drf(
        output_path=None,
        range_function=range_function,
        sim_params=simulation_params,
        bounds_params=BoundParams(),
        exp_def=exp_def,
        snr_function=None,
        include_tx_signal=False,
        dtype=np.complex64,
    )
    z_dr = simulate_drf(
        output_path=None,
        range_function=range_function_dr,
        sim_params=simulation_params,
        bounds_params=BoundParams(),
        exp_def=exp_def,
        snr_function=None,
        include_tx_signal=False,
        dtype=np.complex64,
    )
    z_dv = simulate_drf(
        output_path=None,
        range_function=range_function_dv,
        sim_params=simulation_params,
        bounds_params=BoundParams(),
        exp_def=exp_def,
        snr_function=None,
        include_tx_signal=False,
        dtype=np.complex64,
    )
    z_da = simulate_drf(
        output_path=None,
        range_function=range_function_da,
        sim_params=simulation_params,
        bounds_params=BoundParams(),
        exp_def=exp_def,
        snr_function=None,
        include_tx_signal=False,
        dtype=np.complex64,
    )

    z_diff_r = (z0 - z_dr) / dr
    z_diff_v = (z0 - z_dv) / dv
    z_diff_a = (z0 - z_da) / da

    A = np.zeros((len(z0), 3), dtype=np.complex64)
    A[:, 0] = z_diff_r
    A[:, 1] = z_diff_v
    A[:, 2] = z_diff_a

    tx_pulse_length = int((exp_def.t_tx_end_usec - exp_def.t_tx_start_usec) / exp_def.t_samp_usec)

    tx_pulse_samps = np.round(tx_pulse_length * 1e-6 * exp_def.sample_rate).astype(np.int64)
    coh_samples = tx_pulse_samps * n_ipp
    fit_jacobian = linearized_fit_jacobian(A)
    return (2 * coh_samples / snr) * (fit_jacobian @ fit_jacobian.T)


def monte_carlo_sample_errors(
    snr_db: npt.NDArray | float,
    range0: float,
    vel0: float,
    acel0: float,
    samples: int,
    output_path: str | Path,
    clobber: bool = True,
    mf_method: TargetEstimationMethod = TargetEstimationMethod.fgmf,
    mf_implementation: Impl = Impl.c,
    n_ipp: int = 5,
    sample_rate: float = 1_000_000,
    t_ipp_s: float = 2e-2,
    tx_pulse_length: float = 2e-3,
    radar_frequency: float = 930e6,
) -> dict[str, npt.NDArray]:

    tx_start = 0
    tx_end = int(tx_pulse_length * 1e6 - 1)
    rx_start = 0
    rx_end = int(t_ipp_s * 1e6)
    tx_pulse_length = int(tx_pulse_length * 1e6) - 1  # should be (end-start) - t_samp_usec
    t_samp_usec = int((1 / sample_rate) * 1e6)
    exp_def = ExpDef(
        name="simulation",
        radar_frequency=radar_frequency * 1e-6,
        t_ipp_usec=int(t_ipp_s * 1e6),
        t_samp_usec=t_samp_usec,
        rx_channels=["sim"],
        t_tx_start_usec=tx_start,
        t_tx_end_usec=tx_end,
        t_rx_start_usec=rx_start,
        t_rx_end_usec=rx_end,
        baud_length_usec=10,  # TODO
        tx_channel="sim",
        t_cal_on_usec=0,
        t_cal_off_usec=0,
        code=load_radar_code("leo_bpark"),
        samples_per_file=12800000,
        fir_filter=ReceiverChainModel.b414d15_gaus,
    )

    bounds_params = BoundParams()

    rg0 = np.round((range0 / constants.c) * exp_def.sample_rate).astype(np.int64)
    rg1 = rg0 + len(exp_def.code[0])
    rg_padding = 100

    if not isinstance(output_path, Path):
        output_path = Path(output_path)

    if output_path.is_file():
        raise FileExistsError("..")
    elif not output_path.is_dir():
        output_path.mkdir()

    config_str = f"""
    [processing]
        n_ipp={n_ipp}
        ipp_offset=0
        min_range_gate={rg0 - rg_padding}
        max_range_gate={rg1 + rg_padding}
        range_gate_step=1
        num_cohints_per_file=10
        node_gpus=1
    [target_estimation]
        min_acceleration=-300.0
        max_acceleration=300.0
        frequency_decimation=8
    [dpt]
        ipp_delay_parameter={int(n_ipp // 2)}
    [gmf]
        acceleration_steps = 20
    """

    config_path = output_path / "conf.cfg"
    drf_path = output_path / "data_drf"
    analysed_path = output_path / "analysed_data"

    with open(config_path, "w") as fh:
        fh.write(config_str)

    tx_pulse_samps = tx_pulse_length / t_samp_usec
    coh_samples = tx_pulse_samps * n_ipp
    snr = 10.0 ** (snr_db * 0.1)
    if not isinstance(snr, np.ndarray):
        snr = np.array([snr])
    snr_len = len(snr)

    coh_int_time = n_ipp * exp_def.t_ipp_usec
    step_size = coh_int_time * samples
    sim_len = step_size * snr_len

    simulation_params = DRFSimParams(
        epoch="2021-04-12T12:15:40",
        start_time_us=0,
        end_time_us=int(sim_len),
        target_start_time_us=0,
        target_end_time_us=int(sim_len),
        noise_sigma=1,
        tx_amp=10000,
    )

    def range_function(t: float) -> float:
        _t = t % coh_int_time
        return range0 + vel0 * _t + acel0 * 0.5 * _t**2

    try:
        simulate_drf(
            output_path=drf_path,
            range_function=range_function,
            sim_params=simulation_params,
            exp_def=exp_def,
            bounds_params=bounds_params,
            snr_function=lambda t: snr[np.floor(t / step_size).astype(np.int64)] / coh_samples,
            dtype=np.complex64,
            clobber=clobber,
        )
    except FileExistsError:
        pass

    if clobber and analysed_path.is_dir():
        shutil.rmtree(analysed_path)

    target_estimation(
        data=drf_path,
        config=config_path,
        exp_def=exp_def,
        method_lib=mf_method,
        implementation=mf_implementation,
        clobber=clobber,
        output=analysed_path,
        progress=True,
        # noise_power=2 * simulation_params["noise_sigma"] ** 2, # TODO ADD TO ANALYSE
    )

    results = {
        "delta_r": np.full((samples * snr_len,), np.nan, dtype=np.float64),
        "delta_v": np.full((samples * snr_len,), np.nan, dtype=np.float64),
        "delta_a": np.full((samples * snr_len,), np.nan, dtype=np.float64),
        "delta_snr": np.full((samples * snr_len,), np.nan, dtype=np.float64),
    }

    output: tuple[MFOutArgs, ExpDef, TargetEstimationCfgParams, TargetEstimationProParams] = (
        load_analysed_data(analysed_path)
    )
    out_data, exp_def, _, _ = output

    results["range"] = out_data.ranges
    results["range_rate"] = out_data.range_rates
    results["acceleration"] = out_data.range_accelerations
    results["snr"] = np.max(out_data.snr, axis=1)
    dsnr = np.max(out_data.snr, axis=1)
    for ind in range(snr_len):
        dsnr[(ind * samples) : ((ind + 1) * samples)] = -snr[ind]
    results["delta_r"] = out_data.ranges - range0
    results["delta_v"] = out_data.range_rates - vel0
    results["delta_a"] = out_data.range_accelerations - acel0
    results["delta_snr"] = dsnr
    results["cov"] = np.cov(np.stack([out_data.ranges, out_data.range_rates, out_data.range_accelerations]))

    return results
