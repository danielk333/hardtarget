"""Check the physical effects in the simulated voltages."""

import numpy as np
from scipy.constants import c

from hardtarget.constants import ReceiverChainModel
from hardtarget.data_simulation.pulse_simulator import PulseSimulator
from hardtarget.data_simulation.receiver_chain import get_reciver_chain


def record_echo(exp, range_function):
    simulator = PulseSimulator(exp, lambda t: (range_function(t), None))
    return simulator.record_rx(0, 0, exp.t_ipp_usec)[0]


def test_filter_rounds_transitions_at_the_compensated_delay(pulse_experiment):
    exp = pulse_experiment
    delay_samples = 40
    delay_s = delay_samples / exp.sample_rate
    echo_start = round(exp.t_tx_start_usec / exp.t_samp_usec) + delay_samples
    baud = exp.baud_length_usec // exp.t_samp_usec
    decimation = get_reciver_chain(exp.fir_filter).decimation
    range_m = c * delay_s
    signal = record_echo(exp, lambda _: range_m)

    # The triangular FIR is symmetric with unity sum and centre weight 1 / decimation.
    # At a sample-aligned edge the centre tap is already on the new side of the edge.
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    offsets = np.array([-1, 0, 2, baud, baud + 2, 2 * baud, 3 * baud, 3 * baud + 1])
    centre = 1 / decimation
    expected = [0, (1 + centre) / 2, 1, -centre, -1, centre, (1 - centre) / 2, 0]
    carrier = np.exp(2j * np.pi * (range_m % exp.wavelength) / exp.wavelength)
    np.testing.assert_allclose(
        signal[echo_start + offsets - rx_start],
        carrier * np.asarray(expected),
        rtol=0,
        atol=1e-12,
        err_msg="Receiver changed the compensated timing, gain, or shape of the recorded transitions",
    )


def test_adc_delay_cell_leaves_echo_envelope_unchanged(pulse_experiment):
    exp = pulse_experiment
    decimation = get_reciver_chain(exp.fir_filter).decimation
    adc_period_s = 1 / (exp.sample_rate * decimation)
    gate = 40
    gate_adc = gate * decimation
    delays_s = adc_period_s * (gate_adc + np.array([0.2, 0.8, 1.2]))
    echoes = [record_echo(exp, lambda _: c * delay) for delay in delays_s]

    # A constant range change rotates the carrier even within one delay cell.
    # The known propagation phase is removed so the test measures envelope timing.
    envelopes = [
        echo * np.exp(-2j * np.pi * ((c * delay) % exp.wavelength) / exp.wavelength)
        for echo, delay in zip(echoes, delays_s)
    ]
    np.testing.assert_allclose(
        envelopes[0],
        envelopes[1],
        rtol=0,
        atol=1e-12,
        err_msg="A delay change within one ADC cell moved the code",
    )
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    first_edge = round(exp.t_tx_start_usec / exp.t_samp_usec) + gate - rx_start
    # Crossing the edge delays the first occupied ADC tick by one. The removed
    # tap is one tick away from the centre of the triangular impulse response.
    np.testing.assert_allclose(
        envelopes[0][first_edge] - envelopes[2][first_edge],
        (decimation - 1) / decimation**2,
        rtol=0,
        atol=1e-12,
        err_msg="Crossing one ADC tick did not move the filtered echo",
    )


def test_doppler_goes_through_the_receiver_filter(pulse_experiment):
    exp = pulse_experiment
    decimation = get_reciver_chain(exp.fir_filter).decimation
    adc_rate = exp.sample_rate * decimation
    frequency_hz = exp.sample_rate / 4
    range_m = 40 * c / exp.sample_rate
    velocity_mps = frequency_hz * exp.wavelength
    signal = record_echo(exp, lambda t: range_m + velocity_mps * t)

    # The triangular filter is a cascade of two equal boxcars. Test on the
    # first baud plateau, where the filter acts on a single complex tone.
    samples = np.arange(51, 55)
    omega = np.pi * frequency_hz / adc_rate
    gain = (np.sin(decimation * omega) / (decimation * np.sin(omega))) ** 2
    expected = gain * np.exp(
        2j * np.pi * (range_m / exp.wavelength + frequency_hz * samples / exp.sample_rate)
    )
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    np.testing.assert_allclose(
        signal[samples - rx_start],
        expected,
        rtol=0,
        atol=1e-10,
        err_msg="Recorded Doppler lacks the expected FIR loss or phase",
    )


def test_accelerating_phase_uses_receive_time_across_ipps(pulse_experiment):
    exp = pulse_experiment.copy(fir_filter=ReceiverChainModel.none)
    range_m = 40 * c / exp.sample_rate
    doppler_hz = -80_000
    doppler_rate_hz_per_s = 3e8
    velocity_mps = doppler_hz * exp.wavelength
    acceleration_mps2 = doppler_rate_hz_per_s * exp.wavelength

    def trajectory(t):
        return range_m + velocity_mps * t + 0.5 * acceleration_mps2 * t**2, None

    simulator = PulseSimulator(exp, trajectory)
    signals = np.stack([simulator.record_rx(ipp, 0, 2 * exp.t_ipp_usec)[0] for ipp in range(2)])

    # Use samples inside the positive first baud in both IPPs.
    samples = np.arange(50, 55)
    times = (samples + exp.ipp_samps * np.arange(2)[:, None]) / exp.sample_rate
    expected_phase_cycles = (
        range_m / exp.wavelength + doppler_hz * times + 0.5 * doppler_rate_hz_per_s * times**2
    )
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    np.testing.assert_allclose(
        signals[:, samples - rx_start],
        np.exp(2j * np.pi * expected_phase_cycles),
        rtol=0,
        atol=1e-10,
        err_msg="The recorded phase does not follow the accelerating trajectory on the receive timeline",
    )


def test_range_migration_moves_a_later_baud_across_an_adc_tick(pulse_experiment):
    exp = pulse_experiment.copy(fir_filter=ReceiverChainModel.none)
    gate = 40
    first_baud = exp.t_tx_start_usec // exp.t_samp_usec + gate
    second_baud = first_baud + exp.baud_length_usec // exp.t_samp_usec
    mid_time_s = (first_baud + second_baud) / (2 * exp.sample_rate)
    velocity_mps = 80_000 * exp.wavelength

    def apparent_range(time_s):
        return c * gate / exp.sample_rate + velocity_mps * (time_s - mid_time_s)

    signal = record_echo(exp, apparent_range)
    samples = np.array([first_baud - 1, first_baud, second_baud - 1, second_baud, second_baud + 1])
    phase_cycles = apparent_range(samples / exp.sample_rate) / exp.wavelength
    # The delay is below 40 samples when the first baud arrives and above
    # 40 when the second arrives, so only the second edge misses its tick.
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    np.testing.assert_allclose(
        signal[samples - rx_start],
        np.exp(2j * np.pi * phase_cycles) * [0, 1, 1, 1, -1],
        rtol=0,
        atol=1e-10,
        err_msg="Baud timing did not follow the changing propagation delay",
    )


def test_target_bounds_gate_rx_and_tx_codes_cycle(pulse_experiment):
    exp = pulse_experiment.copy(
        fir_filter=ReceiverChainModel.none,
        code=np.stack((pulse_experiment.code, -pulse_experiment.code)),
    )
    delay_samples = 40
    range_m = delay_samples * c / exp.sample_rate
    simulator = PulseSimulator(exp, lambda _: (range_m, None))
    tx_start = exp.t_tx_start_usec // exp.t_samp_usec
    tx_stop = exp.t_tx_end_usec // exp.t_samp_usec
    rx_start = exp.t_rx_start_usec // exp.t_samp_usec
    rx_stop = exp.t_rx_end_usec // exp.t_samp_usec
    baud_samples = exp.baud_length_usec // exp.t_samp_usec

    # The target is only present for the middle pulse. TX follows the code throughout.
    expected_tx = np.zeros(exp.ipp_samps, dtype=complex)
    expected_tx[tx_start:tx_stop] = np.repeat(exp.code[0], baud_samples)
    expected_rx = np.zeros(rx_stop - rx_start, dtype=complex)
    echo_start = tx_start + delay_samples - rx_start
    echo_phase = np.exp(2j * np.pi * (range_m % exp.wavelength) / exp.wavelength)
    expected_rx[echo_start : echo_start + tx_stop - tx_start] = -echo_phase * expected_tx[tx_start:tx_stop]

    for ipp, sign in enumerate((1, -1, 1)):
        tx = simulator.record_tx(ipp)
        rx = simulator.record_rx(ipp, exp.t_ipp_usec, 2 * exp.t_ipp_usec)[0]
        np.testing.assert_array_equal(tx, sign * expected_tx, err_msg=f"Incorrect TX code for IPP {ipp}")
        np.testing.assert_allclose(
            rx, expected_rx if ipp == 1 else 0, rtol=0, atol=1e-12, err_msg=f"Incorrect RX for IPP {ipp}"
        )
