import numpy as np
from numpy.testing import assert_allclose

from hardtarget.data_simulation.receiver_chain import triangular_fir_chain
from hardtarget.target_estimation.phase_transition_solvers import (
    fit_transition,
    phase_transition_model,
    receiver_impulse_response,
)


def test_impulse_response_retains_adc_delay_and_decimation_phases():
    # The triangular chain at D=2 is two two-point averages followed by
    # one ADC sample of delay. So impluse response must give out all three taps.
    response = receiver_impulse_response(triangular_fir_chain(2))
    expected = np.zeros_like(response)
    expected[1:4] = np.convolve([0.5, 0.5], [0.5, 0.5])
    assert_allclose(response, expected, atol=1e-15)


def test_transition_fit_recovers_known_offset_and_three_point_noise_variance():
    # A seven-tap boxcar produces a linear interior step slope of 4/7 per
    # output sample at D=2. For three independent equal-variance points,
    # Var(offset) = sigma**2 / (3 * slope**2).
    model = phase_transition_model(np.ones(7) / 7, decimation=2)
    samples = np.array([0.0, 0.5, 1.0])
    true_offset = -0.125
    slope = 4 / 7
    points = -1 + 2 / 7 + slope * (samples - true_offset)
    sigma = 0.02
    offset, variance = fit_transition(points, model, (-0.375, 0.125), samples, np.full(3, sigma**2))
    assert_allclose(offset, true_offset, atol=1e-7, err_msg="Offset is wrong")
    assert_allclose(
        variance,
        sigma**2 / (3 * slope**2),
        rtol=1e-12,
        err_msg="Timing variance got it wrong",
    )
