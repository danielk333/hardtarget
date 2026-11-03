"""Wrapper for the C implementation of the General Matched Filter, or GMF"""

import numpy as np
import numpy.typing as npt
from radardef.types import ExpDef

from hardtarget.libs import load_c_lib
from hardtarget.target_estimation.gmf.types import GMFCfgParams, GMFProParams
from hardtarget.target_estimation.types import MFVariables
from hardtarget.target_estimation.utils import default_mf_vars_items

mfclib = load_c_lib()


def fast_gmf_c(
    tx: npt.NDArray[np.complex64],
    rx: npt.NDArray[np.complex64],
    tx_pwr: npt.NDArray,
    exp_def: ExpDef,
    cfg_params: GMFCfgParams,
    pro_params: GMFProParams,
) -> MFVariables:
    """
    Wrapper for the Fast GMF C implementation

    Args:
        tx: Transmitted signal
        rx: Recived signal
        tx_pwr: Power of the transmission
        cfg_params: GMF configuration parameters
        pro_params: GMF processing parameters

    Returns
        MFVariables from the analysis
    """

    size = (len(pro_params.ranges),)
    noise_estimate, mf_responses, doppler_frequencies, range_accelerations, phases = default_mf_vars_items(
        size
    )

    tx = tx.flatten()

    # Below comments are for ctypes argument error debugging
    error_code = mfclib.fgmf(
        tx,  # 1
        int(tx.size / cfg_params.range_gate_sub_resolution),  # 2
        rx,  # 3
        rx.size,  # 4
        cfg_params.range_gate_sub_resolution,  # 5
        pro_params.fgmf_acceleration_phasors,  # 6
        pro_params.fgmf_acceleration_phasors.shape[0],  # 7
        pro_params.accelerations,  # 8
        pro_params.rel_rgs,  # 9
        pro_params.rel_rgs.size,  # 10
        cfg_params.frequency_decimation,  # 11
        pro_params.decimation,  # 12
        mf_responses,  # 13
        noise_estimate,  # 14
        doppler_frequencies,  # 15
        range_accelerations,  # 16
        phases,  # 17
        pro_params.il1_rx_window_indices,  # 18
        pro_params.il0_dec_rx_window_indices.astype("i4"),  # 19
        pro_params.decimated_read_length,  # 20
        pro_params.fft_frequencies,  # 21
        len(pro_params.fft_frequencies),  # 22
        exp_def.sample_rate,  # 23
        cfg_params.refine_acceleration,  # 24
        cfg_params.refine_doppler,  # 25
    )
    assert error_code == 0, f"GMF C-function returned error {error_code}"

    return MFVariables(
        mf_responses=mf_responses,
        noise_estimate=noise_estimate,
        doppler_frequencies=doppler_frequencies,
        range_accelerations=range_accelerations,
        phases=phases,
        tx_pwr=tx_pwr,
    )
