"""Matched filter utilities"""

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view


def default_mf_vars_items(
    vector_size: tuple,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:

    mf_responses = np.zeros(vector_size, dtype=np.float64)
    noise_power = np.zeros(vector_size, dtype=np.float64)
    doppler_frequencies = np.zeros(vector_size, dtype=np.float64)
    range_accelerations = np.zeros(vector_size, dtype=np.float64)
    phases = np.zeros(vector_size, dtype=np.float64)
    correlation = np.zeros(vector_size, dtype=np.float64)

    return mf_responses, noise_power, doppler_frequencies, range_accelerations, phases, correlation


def filter_low_tx_signal(
    rx_window_indices: npt.NDArray[np.int32],
    tx: npt.NDArray[np.complexfloating],
    tx_power_limit: float = 1e-10,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.complexfloating]]:
    """A filter function that removes all samples with too low tx-signal power
    to matter for the matched filter, thereby reducing number of operations needed.
    """
    tx_p = np.real(tx * np.conj(tx))
    inds = tx_p > tx_power_limit
    return rx_window_indices[inds], tx[inds]


def estimate_noise_floor(
    spectrum: npt.NDArray[np.floating],
    peak_index: int,
    peak_threshold: float = 5.0,
    guard_cells: int = 3,
) -> float:
    """
    Filter out peaks and calculate background noise.

    Args:
        spectrum: spectrum array
        peak_index: Index of peak in spectrum
        peak_threshold: For a peak to be recognised as a true peak it must be spectrum
                        median times peak_threshold big.
        guard_cells: buffert around peak that is ignored when calculating the background noise.
    Returns:
        Noise floor.
    """

    reference = np.median(spectrum)
    peak = spectrum[peak_index]

    # If no significant peak return reference
    if peak < peak_threshold * reference:
        return float(reference)

    threshold = peak / 2

    # Find contiguous region around peak
    above_threshold = spectrum >= threshold
    left = peak_index
    while left > 0 and above_threshold[left - 1]:
        left -= 1

    right = peak_index
    while right < len(spectrum) - 1 and above_threshold[right + 1]:
        right += 1

    # Mask peak and guard cells
    noise_mask = np.ones(len(spectrum), dtype=bool)
    noise_mask[max(0, left - guard_cells) : min(len(spectrum), right + guard_cells + 1)] = False

    return float(np.nanmedian(spectrum[noise_mask]))


def estimate_range_dependant_noise(
    rx: npt.NDArray[np.complexfloating],
    tx_len: int,
    tx_pulse_len: int,
    window_size: int,
    object_start: int | npt.NDArray[np.integer] | list[int] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Estimate range dependant noise power.

    Args:
        rx: Received data, if over multiple ipps or channels separate in to a 2D array (rx_samps,N).
        tx_len: Length of the sampled transmitted data (over one ipp)
        tx_pulse_len: Length of the transmitted pulse.
        window_size: Size of sliding window, if set larger than rx it will default to rx len
        object_start (optional): If an object is present, mark its start. For multiple objects,
                                 add each start in a array or list.
    Returns:
        Range dependant noise power.
    """
    window_size = min(rx.shape[0], window_size)
    windows = list(sliding_window_view(np.arange(rx.shape[0]), window_shape=window_size))

    if object_start is not None:
        if not isinstance(object_start, (list, np.ndarray)):
            object_start = [object_start]

        for start_index in object_start:
            # If tx is padded (containing more data than the code) a guard is added
            guard = tx_len - tx_pulse_len
            # Mask object, make sure not out of bounds
            mask_start = max(start_index - guard, 0)
            mask_end = min(start_index + tx_len + guard, window_size)
            windows = [w[(w < mask_start) | (w > mask_end)] for w in windows]

    noise_power = np.full(rx.shape[0] - tx_len + 1, np.nan)
    for wi, window in enumerate(windows[: rx.shape[0] - window_size + 1]):
        noise_power[wi] = np.var(rx[window])
    noise_power[rx.shape[0] - window_size :] = noise_power[rx.shape[0] - window_size]

    return noise_power
