"""Wrapper for the C implementation of the Discrete Polynomial-phase Transform, or DPT"""

import numpy as np
import numpy.typing as npt
from radardef.types import ExpDef

from hardtarget.libs import load_c_lib
from hardtarget.target_estimation.dpt.types import DPTCfgParams, DPTProParams
from hardtarget.target_estimation.types import MFVariables
from hardtarget.target_estimation.utils import default_mf_vars_items, estimate_range_dependant_noise

mfclib = load_c_lib()


def fast_dpt_c(
    tx: npt.NDArray[np.complex64],
    rx: npt.NDArray[np.complex64],
    tx_pwr: npt.NDArray,
    exp_def: ExpDef,
    cfg_params: DPTCfgParams,
    pro_params: DPTProParams,
) -> MFVariables:
    """
    Wrapper for the Fast DPT C implementation

    Args:
        tx: Transmitted signal
        rx: Recived signal
        tx_pwr: Power of the transmission
        cfg_params: DPT configuration parameters
        pro_params: DPT processing parameters

    Returns
        MFVariables from the analysis
    """

    size = (len(pro_params.ranges),)
    mf_responses, noise_power, doppler_frequencies, range_accelerations, phases, correlation = (
        default_mf_vars_items(size)
    )
    tx = tx.flatten()
    # Below comments are for ctypes argument error debugging
    error_code = mfclib.fdpt(
        tx,  # 1
        int(tx.size / cfg_params.range_gate_sub_resolution),  # 2
        rx,  # 2
        rx.size,  # 4
        cfg_params.range_gate_sub_resolution,  # 5
        pro_params.acceleration_phasors,  # 6
        pro_params.accelerations,  # 7
        pro_params.rel_rgs,  # 8
        pro_params.rel_rgs.size,  # 9
        cfg_params.frequency_decimation,  # 10
        pro_params.decimation,  # 11
        exp_def.wavelength,  # 12
        mf_responses,  # 13
        doppler_frequencies,  # 14
        range_accelerations,  # 15
        phases,  # 16
        correlation,  # 17
        pro_params.il0_rx_window_indices,  # 18
        pro_params.il1_rx_window_indices,  # 19
        pro_params.il0_dec_rx_window_indices.astype("i4"),  # 20
        pro_params.decimated_read_length,  # 21
        pro_params.decimated_ipp_delay_parameter,  # 22
        pro_params.fft_frequencies,  # 23
        len(pro_params.fft_frequencies),  # 24
        exp_def.sample_rate,  # 25
        cfg_params.refine_acceleration,  # 26
        cfg_params.refine_doppler,  # 27
    )

    if error_code != 0:
        raise RuntimeError(f"DPT C-function returned error {error_code}")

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
