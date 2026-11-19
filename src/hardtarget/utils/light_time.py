from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.constants import c


def solve_light_time(
    epoch_s: npt.ArrayLike,
    separation_m: Callable[[npt.ArrayLike], npt.ArrayLike],
    transmission: bool = False,
    tolerance_s: float = 1e-10,
    max_iterations: int = 16,
) -> npt.NDArray[np.float64]:
    """Solve one-way Newtonian light time for a fixed local epoch in seconds.

    `separation_m(t)` returns the distance in metres between the local endpoint
    at `epoch_s` and the remote endpoint at `t`. Both positions must use the
    same inertial frame. For pulse reflection, solve each leg at its appropriate
    local epoch. With `transmission=True` the remote event follows the local
    epoch.

    This fixed-point iteration follows JPL NAIF's SPICE light-time calculation.
    https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/spk.html#The%20Computation%20of%20Light%20Time
    """
    epoch = np.asarray(epoch_s, dtype=np.float64)
    direction = 1 if transmission else -1
    light_time = np.zeros_like(epoch)
    for _ in range(max_iterations):
        remote_epoch = epoch + direction * light_time
        updated = np.broadcast_to(np.asarray(separation_m(remote_epoch), dtype=np.float64), epoch.shape) / c
        if np.any(~np.isfinite(updated) | (updated < 0)):
            raise ValueError("Light-time separation must be finite and nonnegative")

        if np.all(np.abs(updated - light_time) <= tolerance_s):
            return np.asarray(updated)
        light_time = updated
    raise RuntimeError(f"Light time did not converge in {max_iterations} iterations")
