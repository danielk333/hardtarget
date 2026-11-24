"""The Numpy Implementation of the Discrete Polynomial-phase Transform, or DPT"""

import numpy as np
import numpy.typing as npt
from radardef.types import ExpDef
from scipy import fft

from hardtarget.target_estimation.dpt.types import DPTCfgParams, DPTProParams
from hardtarget.target_estimation.dtft_solvers import dtft_solve, dtft_solve_with_acceleration
from hardtarget.target_estimation.types import MFVariables
from hardtarget.target_estimation.utils import (
    default_mf_vars_items,
    estimate_range_dependant_noise,
)


def fast_dpt_np(
    tx: npt.NDArray[np.complexfloating],
    rx: npt.NDArray[np.complexfloating],
    tx_pwr: npt.NDArray[np.floating],
    exp_def: ExpDef,
    cfg_params: DPTCfgParams,
    pro_params: DPTProParams,
) -> MFVariables:
    """
    Development version of GMF using discrete ambiguity function spectrum to speed up acceleration search

    Args:
        tx: Transmitted signal
        rx: Recived signal
        tx_pwr: Power of the transmission
        cfg_params: DPT configuration parameters
        pro_params: DPT processing parameters

    Returns
        MFVariables from the analysis
    """

    frequency_decimation = cfg_params.frequency_decimation

    size = (len(pro_params.ranges),)
    mf_responses, noise_power, doppler_frequencies, range_accelerations, phases, correlation = (
        default_mf_vars_items(size)
    )

    for ri, rg in enumerate(pro_params.rel_rgs):
        full_indices = pro_params.il0_rx_window_indices + rg
        full_sample_rate = exp_def.sample_rate / pro_params.decimation
        full_times = full_indices / full_sample_rate
        for sub_res in range(cfg_params.range_gate_sub_resolution):
            drg = int(rg // cfg_params.frequency_decimation)
            zr = rx[pro_params.il1_rx_window_indices + rg]
            # Matched filter output, stacked IPPs, bandwidth-reduced (boxcar filter), decimate
            decoded_signal = zr * np.conj(tx[:, sub_res])
            echo = np.sum(decoded_signal.reshape(-1, cfg_params.frequency_decimation), axis=-1)
            dec_signal = np.zeros((pro_params.decimated_read_length,), dtype=np.complex64)
            dec_signal[pro_params.il0_dec_rx_window_indices + drg] = echo
            index = sub_res + ri * cfg_params.range_gate_sub_resolution

            dpt2 = dec_signal[pro_params.decimated_ipp_delay_parameter :] * np.conj(
                dec_signal[: -pro_params.decimated_ipp_delay_parameter]
            )
            dpt2_spec = np.abs(fft.fftshift(fft.fft(dpt2)))
            dspec_peak = np.argmax(dpt2_spec)

            block_times = full_times.reshape(-1, frequency_decimation).mean(axis=1)
            acceleration_phasor = np.exp(
                -1j * np.pi * pro_params.accelerations[dspec_peak] * block_times**2 / exp_def.wavelength
            ).astype(np.complex64)

            dec_signal[pro_params.il0_dec_rx_window_indices + drg] = acceleration_phasor * echo

            ft = fft.fftshift(fft.fft(dec_signal))
            ft2 = np.abs(ft) ** 2
            spec_peak = np.argmax(ft2)

            mf_responses[index] = ft2[spec_peak]
            doppler_frequencies[index] = pro_params.fft_frequencies[spec_peak]
            range_accelerations[index] = pro_params.accelerations[dspec_peak]
            phases[index] = np.angle(ft[spec_peak])

            # Refine acceleration and phase
            v_index_p = spec_peak
            if spec_peak < len(pro_params.fft_frequencies) - 1:
                v_index_p += 1
            v_index_m = spec_peak
            if spec_peak > 0:
                v_index_m = spec_peak - 1

            full_decoded_signal = decoded_signal * np.exp(
                -1j * np.pi * range_accelerations[index] * full_times**2 / exp_def.wavelength
            )

            if cfg_params.refine_acceleration:
                pwr, f_est, a_est, phi_est = dtft_solve_with_acceleration(
                    decoded_signal=full_decoded_signal,
                    sample_rate=full_sample_rate,
                    start_freq=pro_params.fft_frequencies[spec_peak],
                    # TODO: i think this accel is the wrong variable and the wrong units, verify
                    start_accel=pro_params.accelerations[dspec_peak],
                    freq_limits=(
                        pro_params.fft_frequencies[v_index_m],
                        pro_params.fft_frequencies[v_index_p],
                    ),
                    accel_limits=(
                        pro_params.accelerations[dspec_peak - 1],
                        pro_params.accelerations[dspec_peak + 1],
                    ),
                )
                mf_responses[index] = pwr
                doppler_frequencies[index] = f_est
                range_accelerations[index] = a_est
                phases[index] = phi_est
            elif cfg_params.refine_doppler:
                pwr, f_est, phi_est = dtft_solve(
                    decoded_signal=full_decoded_signal,
                    sample_rate=full_sample_rate,
                    freq_bracket=(
                        pro_params.fft_frequencies[v_index_m],
                        pro_params.fft_frequencies[v_index_p],
                    ),
                    sample_indices=full_indices,
                )
                mf_responses[index] = pwr
                doppler_frequencies[index] = f_est
                phases[index] = phi_est

            # Correlation
            tx_energy = np.sum(np.abs(tx[:, sub_res]) ** 2)
            rx_energy = np.sum(np.abs(zr) ** 2)
            corrected_signal = full_decoded_signal * np.exp(
                -2j * np.pi * doppler_frequencies[index] * full_times
            )
            correlation[index] = np.abs(np.sum(corrected_signal)) / np.sqrt(tx_energy * rx_energy)

    if correlation.max() >= cfg_params.noise_corr_limit:
        object_index = int(np.argmax(correlation) // cfg_params.range_gate_sub_resolution)
        object_start = pro_params.rel_rgs[object_index]
    else:
        object_start = None

    noise_power = estimate_range_dependant_noise(
        rx=rx.reshape(-1, cfg_params.n_ipp),
        tx_len=int(tx.shape[0] / cfg_params.n_ipp),
        tx_pulse_len=int((exp_def.t_tx_end_usec - exp_def.t_tx_start_usec) / exp_def.t_samp_usec),
        object_start=object_start,
        window_size=int(tx.shape[0] * cfg_params.noise_window_scale),
    )

    return MFVariables(
        mf_responses=mf_responses,
        doppler_frequencies=doppler_frequencies,
        range_accelerations=range_accelerations,
        phases=phases,
        correlation=correlation,
        noise_power=noise_power,
        tx_pwr=tx_pwr,
    )
