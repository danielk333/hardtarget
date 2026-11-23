"""Model and fit filtered phase transitions [^1]

[^1]: Markkanen, J., Nygrén, T., Markkanen, M., Voiculescu, M. & Aikio, A. 
    High-precision measurement of satellite range and velocity using the EISCAT radar. 
    Ann. Geophys. 31, 859–870 (2013).
    https://doi.org/10.5194/angeo-31-859-2013.
"""

import numpy as np
import numpy.typing as npt
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

from hardtarget.data_simulation.receiver_chain import DigitalReceiverChain


def receiver_impulse_response(receiver: DigitalReceiverChain) -> npt.NDArray[np.float64]:
    """Compute the causal impulse response before receiver-delay compensation.

    Tries all decimation phases. Keep leading zeros to retain the causal delay.
    """
    output_length = int(np.ceil(2 * receiver.delay)) + 2
    response = np.zeros(output_length * receiver.decimation, dtype=np.float64)
    for phase in range(receiver.decimation):
        impulse = np.zeros(response.size, dtype=np.complex128)
        impulse[phase] = 1
        filtered = receiver.causal_model(impulse)
        indices = np.arange(filtered.size) * receiver.decimation - phase
        valid = indices >= 0
        response[indices[valid]] = filtered[valid].real
    return response / response.sum()


def phase_transition_model(impulse_response: npt.NDArray[np.float64], decimation: int) -> interp1d:
    """Return a rising -1 to +1 step response, evaluated in output samples.

    A falling transition is its negative. The cumulative sum includes the tap at time zero, matching
    a causal step applied on the input samples.
    """
    taps = impulse_response / np.sum(impulse_response)
    return interp1d(
        np.arange(taps.size) / decimation,
        -1 + 2 * np.cumsum(taps),
        kind="linear",
        fill_value=(-1, 1),
        bounds_error=False,
    )


def fit_transition(
    points: npt.NDArray[np.float64],
    response: interp1d,
    offset_limits: tuple[float, float] = (0, 1),
    sample_indices: npt.NDArray[np.float64] | None = None,
    variances: npt.NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    """Fit one transition offset by unweighted least squares.

    Predict point i as response(sample_indices[i] - offset). By default the samples are numbered 0,
    1, ..., typically three neighboring points. Return (offset, offset_variance), in output samples
    and output samples squared. Variances only propagate independent input noise through the fit,
    they are currently not included in the fit (#TODO maybe they should be?). Without input
    variances, return NaN uncertainty.
    """
    samples = np.arange(points.size) if sample_indices is None else sample_indices

    def objective(offset: float) -> float:
        return float(np.sum((response(samples - offset) - points) ** 2))

    result = minimize_scalar(objective, bounds=offset_limits, method="bounded", options={"xatol": 1e-10})
    if not result.success:
        return np.nan, np.nan
    if variances is None:
        return float(result.x), np.nan

    # Derivatives of the same piecewise-linear model, with zero slope outside
    # its support. Propagate noise through the scalar least-squares solution.
    # With equal sample variances this reduces to Eq. (33) of Markkanen et al.
    # (2013) for a linearized delay fit. One sample gives their Eq. (29).
    # https://conference.sdo.esoc.esa.int/proceedings/sdc6/paper/194/SDC6-paper194.pdf
    cells = np.searchsorted(response.x, samples - result.x, side="right") - 1
    inside = (cells >= 0) & (cells < response.x.size - 1)
    slopes = np.zeros(points.size)
    slopes[inside] = np.diff(response.y)[cells[inside]] / np.diff(response.x)[cells[inside]]
    information = np.sum(slopes**2)
    variance = np.sum(slopes**2 * variances) / information**2 if information > 0 else np.inf
    return float(result.x), float(variance)
