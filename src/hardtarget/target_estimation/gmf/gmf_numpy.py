"""The Numpy Implementations of the General Matched Filter, or GMF"""

import numpy as np
import numpy.typing as npt
from radardef.types import ExpDef
from scipy import fft

from hardtarget.target_estimation.dtft_solvers import dtft_solve, dtft_solve_with_acceleration
from hardtarget.target_estimation.gmf.types import GMFCfgParams, GMFProParams
from hardtarget.target_estimation.types import MFVariables
from hardtarget.target_estimation.utils import (
    default_mf_vars_items,
    estimate_range_dependant_noise,
)


def fast_gmf_np(
    tx: npt.NDArray[np.complexfloating],
    rx: npt.NDArray[np.complexfloating],
    tx_pwr: npt.NDArray[np.floating],
    exp_def: ExpDef,
    cfg_params: GMFCfgParams,
    pro_params: GMFProParams,
) -> MFVariables:
    """
    Compute the output of the Generalized Matched Filter GMF

    Args:
        tx: Transmitted signal
        rx: Recived signal
        tx_pwr: Power of the transmission
        cfg_params: GMF configuration parameters
        pro_params: GMF processing parameters

    Returns
        MFVariables from the analysis
    """
    acceleration_indices = pro_params.inds_accelerations
    trial_accelerations = pro_params.accelerations[acceleration_indices]
    has_nonzero_acceleration = np.any(trial_accelerations)
    frequency_decimation = cfg_params.frequency_decimation

    size = (len(pro_params.ranges),)
    mf_responses, noise_power, doppler_frequencies, range_accelerations, phases, correlation = (
        default_mf_vars_items(size)
    )

    # Recorded sample rate after any optional prefilter decimation.
    full_sample_rate = exp_def.sample_rate / pro_params.decimation
    for ri, rg in enumerate(pro_params.rel_rgs):
        full_indices = pro_params.il0_rx_window_indices + rg
        full_times = full_indices / full_sample_rate
        fft_indices = full_indices[::frequency_decimation] // frequency_decimation
        coarse_phasors = None
        if has_nonzero_acceleration:
            # The sum and decimation changes the time for phase, so we use the block center time for
            # the acceleration. We now use the integration start as time zero all computations
            block_times = full_times.reshape(-1, frequency_decimation).mean(axis=1)
            coarse_phasors = np.exp(
                -1j * np.pi * np.outer(trial_accelerations, block_times**2) / exp_def.wavelength
            ).astype(np.complex64)
        for sub_res in range(cfg_params.range_gate_sub_resolution):
            zr = rx[pro_params.il1_rx_window_indices + rg]

            # Matched filter output, stacked IPPs, bandwidth-reduced (boxcar filter), decimate
            decoded_signal = zr * np.conj(tx[:, sub_res])
            echo = np.sum(decoded_signal.reshape(-1, frequency_decimation), axis=-1)
            dec_signal = np.zeros((pro_params.decimated_read_length,), dtype=np.complex64)
            # zero-frequency (DC) is used to get range-dependent noise floor
            index = sub_res + ri * cfg_params.range_gate_sub_resolution
            a_index = -1
            v_index = -1
            best_spectrum = None
            for ai, acceleration in enumerate(trial_accelerations):
                dec_signal[fft_indices] = echo if coarse_phasors is None else coarse_phasors[ai] * echo
                ft = fft.fftshift(fft.fft(dec_signal))
                ft2 = np.abs(ft) ** 2
                mi = np.argmax(ft2)
                pwr, f_est, phi_est = ft2[mi], pro_params.fft_frequencies[mi], np.angle(ft[mi])

                # always trigger first iteration as this is a running "max"
                if ai == 0 or pwr > mf_responses[index]:
                    mf_responses[index] = pwr
                    # TODO: the convention should be that these are signal specific numbers, i.e.
                    # doppler frequency and cycle acceleration (i.e. cycle/s and cycle/s^2), not
                    # physical units like m/s och m/s^2

                    # doppler that gives highest integrated energy at this range gate
                    doppler_frequencies[index] = f_est
                    v_index = int(mi)
                    # acceleration that gives highest integrated energy at this range gate
                    range_accelerations[index] = acceleration
                    a_index = ai
                    # phase at the best acceleration and range rate
                    phases[index] = phi_est

            # Refine acceleration and phase
            dec_signal[pro_params.il0_dec_rx_window_indices + drg] = (
                pro_params.fgmf_acceleration_phasors[a_index] * echo
            )

            # Correct decoded signal
            full_decoded_signal = decoded_signal * np.exp(
                -1j * np.pi * range_accelerations[index] * full_times**2 / exp_def.wavelength
            )

            # Frequency bounds
            v_index_p = v_index
            if v_index < len(pro_params.fft_frequencies) - 1:
                v_index_p += 1
            v_index_m = v_index
            if v_index > 0:
                v_index_m = v_index - 1
            acceleration = trial_accelerations[a_index]
            full_decoded_signal = decoded_signal
            if acceleration:
                full_decoded_signal = decoded_signal * np.exp(
                    -1j * np.pi * acceleration * full_times**2 / exp_def.wavelength
                )
            if cfg_params.refine_acceleration:
                # TODO: Refine on full_indices like the other one, completly untested, dont know if
                # this even works! TEST!
                selected_accel = acceleration_indices[a_index]
                pwr, f_est, a_est, phi_est = dtft_solve_with_acceleration(
                    decoded_signal=echo if coarse_phasors is None else coarse_phasors[a_index] * echo,
                    sample_rate=exp_def.sample_rate
                    / (cfg_params.frequency_decimation * pro_params.decimation),
                    start_freq=pro_params.fft_frequencies[v_index],
                    # TODO: i think this accel is the wrong variable and the wrong units, verify
                    start_accel=trial_accelerations[a_index],
                    freq_limits=(
                        pro_params.fft_frequencies[v_index_m],
                        pro_params.fft_frequencies[v_index_p],
                    ),
                    accel_limits=(
                        pro_params.accelerations[selected_accel - 1],
                        pro_params.accelerations[selected_accel + 1],
                    ),
                )
                mf_responses[index] = pwr
                doppler_frequencies[index] = f_est
                range_accelerations[index] = a_est
                phases[index] = phi_est
            elif cfg_params.refine_doppler:
                # Refine using the original samples, not the decimated version for fast FFT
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
            else:
                # Evaluate phase at the selected FFT frequency using the actual
                # sample times, including IPP gaps
                phases[index] = np.angle(
                    np.sum(
                        full_decoded_signal * np.exp(-2j * np.pi * doppler_frequencies[index] * full_times)
                    )
                )

            # Correlate
            tx_energy = np.sum(np.abs(tx[:, sub_res]) ** 2)
            rx_energy = np.sum(np.abs(zr) ** 2)
            corrected_signal = full_decoded_signal * np.exp(
                -2j * np.pi * doppler_frequencies[index] * full_times
            )
            correlation[index] = np.abs(np.sum(corrected_signal)) / np.sqrt(tx_energy * rx_energy)
            # If tx divided by tx_pwr
            # correlation[index] = mf_responses[index] / np.sqrt(tx_energy * rx_energy)

    if correlation.max() >= cfg_params.noise_corr_limit:
        object_start = int(np.argmax(correlation) // cfg_params.range_gate_sub_resolution)
    else:
        object_start = None

    noise_power = estimate_range_dependant_noise(
        rx=rx.reshape(-1, cfg_params.n_ipp),
        tx_len=int(tx.shape[0] / cfg_params.n_ipp),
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


def fast_gmf_no_reduce_np(
    tx: npt.NDArray[np.complexfloating],
    rx: npt.NDArray[np.complexfloating],
    tx_pwr: npt.NDArray,
    exp_def: ExpDef,
    cfg_params: GMFCfgParams,
    pro_params: GMFProParams,
) -> MFVariables:
    """Slow development version of gmf to see otherwise reduced dimensions

    WARNING: Not working

    Args:
        tx: Transmitted signal
        rx: Recived signal
        tx_pwr: Power of the transmission
        cfg_params: DPT configuration parameters
        pro_params: DPT processing parameters

    Returns
        MFVariables from the analysis
    """

    # TODO: Correct this function, looks to not have worked in a while

    return MFVariables(
        mf_responses=np.empty((1), dtype=np.float64),
        doppler_frequencies=np.empty((1), dtype=np.float64),
        range_accelerations=np.empty((1), dtype=np.float64),
        phases=np.empty((1), dtype=np.float64),
        correlation=np.empty((1), dtype=np.float64),
        noise_power=np.empty((1), dtype=np.float64),
        tx_pwr=np.empty((1), dtype=np.float32),
    )


"""
    ra = params.pro.reduce_axis

    size = (params.pro.n_ranges,)
    dc, vals, v_ind, a_ind = default_mf_vars_items(size)
    r_ind = []

    # number of range gates is input from user
    n_acc = params.der.acceleration_phasors.shape[0]
    for ri, rg in enumerate(params.der.rgs):
        zr = rx[params.der.rx_window_indices + rg]
        # Matched filter output, stacked IPPs, bandwidth-reduced (boxcar filter), decimate
        echo = np.sum((zr * tx).reshape(-1, params.pro.frequency_decimation), axis=-1)
        decimated_signal = np.zeros(
            (params.der.dec_signal_length,), dtype=np.complex64
        )

        for ai in range(n_acc):
            decimated_signal[params.der.dec_rx_window_indices] = params.der.acceleration_phasors[ai] * echo
            _gmfo = np.abs(fft.fft(decimated_signal)) ** 2
            if ai == 0:
                # gmf_dc_vec is the range-dependent noise floor
                dc[ri] = _gmfo[0]
            if ra[1]:
                vi = np.argmax(_gmfo)
                new_val = _gmfo[vi]
                if ra[0]:
                    if new_val > vals[ai]:
                        vals[ai] = new_val
                        r_ind[ai] = ri
                        v_ind[ai] = vi
                elif ra[2]:
                    if new_val > vals[ri]:
                        vals[ri] = new_val
                        v_ind[ri] = vi
                        a_ind[ri] = ai
                else:
                    raise NotImplementedError("")
            else:
                inds = np.arange(len(_gmfo))
                if ra[0] and ra[2]:
                    vals_stack = np.stack([vals[:], _gmfo[:]])
                    mi = np.argmax(vals_stack, axis=0)
                    vals[:] = vals_stack[mi, inds]
                    sel = mi == 1
                    r_ind[sel] = ri
                    a_ind[sel] = ai
                elif ra[0]:
                    vals_stack = np.stack([vals[:, ai], _gmfo[:]])
                    mi = np.argmax(vals_stack, axis=0)
                    vals[:, ai] = vals_stack[mi, inds]
                    sel = mi == 1
                    r_ind[sel, ai] = ri
                else:
                    vals_stack = np.stack([vals[:, ri], _gmfo[:]])
                    mi = np.argmax(vals_stack, axis=0)
                    vals[:, ri] = vals_stack[mi, inds]
                    sel = mi == 1
                    a_ind[sel, ri] = ai

    return MFVariables(dc=dc, vals=vals, v_ind=v_ind, a_ind=a_ind, tx_pwr=tx_pwr)
"""
