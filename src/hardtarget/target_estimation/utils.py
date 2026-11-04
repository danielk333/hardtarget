"""Matched filter utilities"""

import numpy as np
import numpy.typing as npt


def default_mf_vars_items(
    vector_size: tuple,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:

    vals = np.zeros(vector_size, dtype=np.float64)
    dc = np.zeros(vector_size, dtype=np.float64)
    v = np.zeros(vector_size, dtype=np.float64)
    a = np.zeros(vector_size, dtype=np.float64)
    phi = np.zeros(vector_size, dtype=np.float64)

    return vals, dc, v, a, phi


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
