"""Test that the single-coherent integration actually recovers correct parameters without passing
trough the more advanced simulate signal system. This can show more detailed errors on things like
range and doppler labeling (i.e. which RX index actually correspond to what range) or faulty TX
signal "decoding".

Some assumptions:
- The simple model "freezes" envelope delay and puts motion just in carrier Doppler.
- Receiver-delay tests use stationary targets so filter response to Doppler cannot be confused with timing errors.
- All synthetic echoes apply Doppler before the receiver filter and decimator.
- TX and RX have the same IQ convention and clock, with no additional delays.
- Signals are noiseless except in the noise and power tests.
- Away-positive velocity doppler convention.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from radardef.radar_stations.mu.experiments import mu_exp
from radardef.types import ExpDef
from scipy.constants import c

from hardtarget.constants import Impl, ReceiverChainModel
from hardtarget.data_simulation.receiver_chain import get_reciver_chain
from hardtarget.target_estimation.dpt.dpt_process import DPTProcess
from hardtarget.target_estimation.dpt.types import DPTCfgParams
from hardtarget.target_estimation.gmf.gmf_process import GMFProcess
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.target_estimation.types import MFOutArgs

# Shared inputs, timing counts refer to recorded (decimated) samples.
CODE = np.array([1, -1, 1, 1, -1, -1, 1, -1, 1, -1])  # TODO: use radardef code generator when merged
IPP_SAMPLES = 1000
TX_START_SAMPLES = 10
SAMPLES_PER_BAUD = 10
PROPAGATION_SAMPLES = 209

# net echo phase at file time t=0, including propagation and scattering phase
ECHO_PHASE_RAD = 0.37
# numerical tolerances for these noiseless tests
RANGE_ATOL_M = 1e-6
DOPPLER_ATOL_HZ = 1e-3
PHASE_ATOL_RAD = 1e-4
IMPLEMENTATIONS = [Impl.numpy, Impl.c]
ESTIMATORS = [(GMFProcess, GMFCfgParams), (DPTProcess, DPTCfgParams)]
RECEIVERS = [
    ReceiverChainModel.b414d15_gaus,
    ReceiverChainModel.mu2004,
    ReceiverChainModel.triangular_fir,
]
NOISE_IPPS = 128
GAUSSIAN_GATE_HALF_WIDTHS = [
    pytest.param(0, id="single_gate"),
    pytest.param(CODE.size * SAMPLES_PER_BAUD // 2, id="wide_search"),
]


def _experiment(receiver_model: ReceiverChainModel = ReceiverChainModel.none) -> ExpDef:
    # Use these numbers to be close to the real cases
    sample_interval_us = 6 if receiver_model == ReceiverChainModel.mu2004 else 1
    carrier_mhz = 46.5 if receiver_model == ReceiverChainModel.mu2004 else 927.2
    return ExpDef(
        name="analytic_echo",
        radar_frequency=carrier_mhz,
        t_ipp_usec=IPP_SAMPLES * sample_interval_us,
        t_samp_usec=sample_interval_us,
        t_tx_start_usec=TX_START_SAMPLES * sample_interval_us,
        t_tx_end_usec=(TX_START_SAMPLES + CODE.size * SAMPLES_PER_BAUD) * sample_interval_us,
        t_rx_start_usec=0,
        t_rx_end_usec=IPP_SAMPLES * sample_interval_us,
        baud_length_usec=SAMPLES_PER_BAUD * sample_interval_us,
        rx_channels=["sim"],
        tx_channel="sim",
        fir_filter=receiver_model,
        samples_per_file=IPP_SAMPLES,
        # To add a known pulse-to-pulse phase reversal (code selection is tested differently).
        code=np.stack([CODE, -CODE]),
    )


def _recording(
    exp: ExpDef,
    delay_samples: float,
    doppler_hz: float = 0.0,
    phase_rad: float = ECHO_PHASE_RAD,
    n_ipp: int = 1,
    tx_phase_rad: float = 0.0,
    tx_offset_hz: float = 0.0,
    tx_delay_samples: float = 0.0,
    compensate_receiver_delay: bool = True,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Sample and filter the TX and echo, returning TX, RX, and their sum."""

    receiver = get_reciver_chain(exp.fir_filter)

    adc_per_sample = receiver.decimation
    adc_interval_s = exp.t_samp_usec * 1e-6 / adc_per_sample
    adc_delay = round(delay_samples * adc_per_sample)

    if not np.isclose(adc_delay, delay_samples * adc_per_sample, rtol=0, atol=1e-9):
        raise ValueError("gah! its outside the rx box")

    adc_count = n_ipp * exp.ipp_samps * adc_per_sample
    adc_pulse_samples = CODE.size * SAMPLES_PER_BAUD * adc_per_sample

    pulse_time_s = np.arange(adc_pulse_samples) * adc_interval_s
    tx_input = np.zeros(adc_count, dtype=np.complex128)
    for ipp in range(n_ipp):
        first = round((ipp * exp.ipp_samps + TX_START_SAMPLES + tx_delay_samples) * adc_per_sample)
        tx_input[first : first + adc_pulse_samples] = np.repeat(
            exp.code[ipp % len(exp.code)], SAMPLES_PER_BAUD * adc_per_sample
        ) * np.exp(1j * (tx_phase_rad + 2 * np.pi * tx_offset_hz * pulse_time_s))

    rx_input = np.zeros_like(tx_input)
    rx_input[adc_delay:] = tx_input[:-adc_delay]
    adc_time_s = np.arange(adc_count) * adc_interval_s
    rx_input *= np.exp(1j * (phase_rad + 2 * np.pi * doppler_hz * adc_time_s))
    filter_signal = receiver.model if compensate_receiver_delay else receiver.causal_model
    recorded_tx = filter_signal(tx_input)
    recorded_rx = filter_signal(rx_input)
    return recorded_tx, recorded_rx, recorded_tx + recorded_rx


def _config(exp: ExpDef, delay_samples: float) -> GMFCfgParams:
    # One (TODO: maybe configurable?) baud of delay sweep on each side of the known propagation time
    coarse_gate = int(np.floor(delay_samples))
    baud_samples = round(exp.baud_length_usec / exp.t_samp_usec)
    return GMFCfgParams(
        n_ipp=1,
        min_range_gate=coarse_gate - baud_samples,
        max_range_gate=coarse_gate + baud_samples + 1,
        range_gate_step=1,
        range_gate_sub_resolution=1,
        min_acceleration=0,
        max_acceleration=0,
        refine_doppler=True,
    )


def _reader(exp: ExpDef, recorded: npt.NDArray) -> SimpleNamespace:
    return SimpleNamespace(
        exp_def=exp,
        cache_state=False,
        epoch_bounds=(0, recorded.size * exp.t_samp_usec),
        bounds=lambda channel: (0, recorded.size),
        read=lambda channel, start, length: recorded[start : start + length].copy(),
        pointing=lambda start: SimpleNamespace(azimuth=0.0, elevation=90.0),
    )


def _process(implementation: Impl, exp: ExpDef, cfg: GMFCfgParams, recorded: npt.NDArray) -> GMFProcess:
    return GMFProcess(cfg, _reader(exp, recorded), impl=implementation)


def _estimate(process: GMFProcess, first_sample: int = 0) -> tuple[float, float, float]:
    out = process.analyse_ipps(first_sample)
    peak = np.argmax(out.mf_responses)
    return (process.pro_params.ranges[peak], out.doppler_frequencies[peak], out.phases[peak])


def test_file_offset_preserves_integration_timestamps_and_bounds() -> None:
    exp = _experiment()
    _, _, recorded = _recording(exp, PROPAGATION_SAMPLES, n_ipp=2)
    samp_offset = 3
    # The file has room for three IPPs by size, but only two complete IPPs
    # after skipping the extra samples at the beginning.
    recording = np.pad(recorded, (samp_offset, exp.ipp_samps - samp_offset))
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(samp_offset=samp_offset)
    process = _process(Impl.numpy, exp, cfg, recording)
    result = process.run(comm_rank=0, comm_size=1)
    output, _, _, _ = result["data"][0]
    np.testing.assert_allclose(
        output.t,
        [0.0, exp.t_ipp_usec * 1e-6],
        rtol=0,
        atol=1e-10,
        err_msg="File with samp_offset shifted output times or it includs an incomplete IPP",
    )


def _gaussian_recovery(
    implementation: Impl, modeled_tx: bool, amplitude: float, sigma: float, range_gate_half_width: int
) -> MFOutArgs:
    """Process independent noisy echoes, with an exact TX reference and known range"""
    exp = _experiment()
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    # Keep the echo on the same range gate and Doppler bin for both search spans.
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        min_range_gate=PROPAGATION_SAMPLES - range_gate_half_width,
        max_range_gate=PROPAGATION_SAMPLES + range_gate_half_width + 1,
        tx_signal_model=modeled_tx,
        refine_doppler=False,
        num_cohints_per_file=NOISE_IPPS,
    )
    tx, unit_echo, _ = _recording(exp, PROPAGATION_SAMPLES, n_ipp=NOISE_IPPS)
    rng = np.random.default_rng(20240704)
    noise = sigma * (rng.standard_normal(tx.size) + 1j * rng.standard_normal(tx.size))
    recorded = tx + amplitude * unit_echo + noise
    # noise only in the RX channel, we assume no noise in the observed TX
    for ipp in range(NOISE_IPPS):
        first = ipp * exp.ipp_samps + TX_START_SAMPLES
        recorded[first : first + pulse_samples] = tx[first : first + pulse_samples]

    process = _process(implementation, exp, cfg, recorded)
    out, _, _, _ = process.run(comm_rank=0, comm_size=1)["data"][0]
    return out


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("amplitude", [0.25, 2.5])
@pytest.mark.parametrize("refine_doppler", [False, True])
@pytest.mark.parametrize(
    "sample_amplitudes, expected_corr",
    [((1.0, 1.0), 1.0), ((1.0, 3.0), 2 / np.sqrt(5))],
    ids=["perfect_match", "amplitude_mismatch"],
)
def test_noiseless_normalized_cross_correlation(
    implementation: Impl,
    modeled_tx: bool,
    amplitude: float,
    sample_amplitudes: tuple[float, float],
    expected_corr: float,
    refine_doppler: bool,
) -> None:
    """Test correlation magnitude is scale/phase invariant and within range [0, 1].

    Alternating echo amplitudes of 1 and 3 have mean 2 and RMS sqrt(5)
    With constant-modulus TX this gives correlation 2/sqrt(5), not its square.
    """

    exp = _experiment()
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        min_range_gate=PROPAGATION_SAMPLES,
        max_range_gate=PROPAGATION_SAMPLES + 1,
        tx_signal_model=modeled_tx,
        refine_doppler=refine_doppler,
        frequency_decimation=5,
    )
    # Exact FFT bin with appreciable phase rotation across a five-sample block.
    tx, rx, _ = _recording(exp, PROPAGATION_SAMPLES, doppler_hz=20_000)
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    echo_start = TX_START_SAMPLES + PROPAGATION_SAMPLES

    # if the sample amplitudes are different, we modulate the RX code in amplitude
    # which will affect the correlation, otherwise this is just * by amplitude
    rx[echo_start : echo_start + pulse_samples] *= amplitude * np.tile(sample_amplitudes, pulse_samples // 2)
    recorded = tx + rx

    process = _process(implementation, exp, cfg, recorded)
    process.data.pointing = lambda sample: SimpleNamespace(azimuth=0.0, elevation=90.0)
    variables = process.stack_vars([process.analyse_ipps(0)])
    out = process.generate_output(variables, 0, exp, cfg, process.pro_params)

    tolerance = 1e-6
    assert np.all((out.correlation >= 0) & (out.correlation <= 1 + tolerance)), (
        "Normalized correlation must lie in [0, 1]"
    )
    np.testing.assert_allclose(
        out.correlation,
        expected_corr,
        rtol=0,
        atol=tolerance,
        err_msg="Noiseless normalized correlation does not match the known analytical correlation",
    )
    mean_amplitude = amplitude * np.mean(sample_amplitudes)
    np.testing.assert_allclose(
        out.mf_response,
        pulse_samples * mean_amplitude**2,
        rtol=tolerance,
        err_msg="Coherent echo power differs from the analytical power at nonzero Doppler",
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("range_gate_half_width", GAUSSIAN_GATE_HALF_WIDTHS)
@pytest.mark.parametrize("sigma", [0.1, 0.2])
def test_gaussian_noise_power(
    implementation: Impl, modeled_tx: bool, sigma: float, range_gate_half_width: int
) -> None:
    # sigma is the standard deviation of EACH quadrature (units: ADC-normalized volts usually)
    expected_noise_power = 2 * sigma**2
    pulse_samples = CODE.size * SAMPLES_PER_BAUD

    # conservative tolerance based on number of input samples
    noise_rtol = 8 / np.sqrt(NOISE_IPPS * pulse_samples)

    out = _gaussian_recovery(
        implementation, modeled_tx, amplitude=0.0, sigma=sigma, range_gate_half_width=range_gate_half_width
    )
    assert np.mean(out.noise_power_grid) == pytest.approx(expected_noise_power, rel=noise_rtol)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("range_gate_half_width", GAUSSIAN_GATE_HALF_WIDTHS)
@pytest.mark.parametrize("amplitude, sigma", [(1.0, 0.1), (2.0, 0.1), (1.0, 0.2)])
def test_gaussian_echo_power_recovery(
    implementation: Impl, modeled_tx: bool, amplitude: float, sigma: float, range_gate_half_width: int
) -> None:
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    expected_noise_power = 2 * sigma**2
    # coherent signal energy sums over the signal samples while white-noise variance is the same,
    # i.e.: P_obs = N*A**2 + 2*sigma**2
    expected_signal_power = pulse_samples * amplitude**2
    expected_snr = expected_signal_power / expected_noise_power
    noise_rtol = 8 / np.sqrt(NOISE_IPPS * pulse_samples)

    # Variance of |s+n|**2 for circular Gaussian complex noise, divided by sample size
    power_sem = np.sqrt(
        (expected_noise_power**2 + 2 * expected_noise_power * expected_signal_power) / NOISE_IPPS
    )
    amplitude_atol = 6 * power_sem / (2 * pulse_samples * amplitude)
    snr_rtol = noise_rtol + 6 * power_sem / expected_signal_power

    out = _gaussian_recovery(implementation, modeled_tx, amplitude, sigma, range_gate_half_width)
    assert np.mean(out.noise_power_grid) == pytest.approx(expected_noise_power, rel=noise_rtol)

    # use the KNOWN injected noise power so a noise-estimator error cannot
    # compensate an incorrect signal normalization
    recovered_signal_power = np.mean(out.mf_response) - expected_noise_power
    recovered_amplitude = np.sqrt(recovered_signal_power / pulse_samples)
    assert recovered_amplitude == pytest.approx(amplitude, abs=amplitude_atol)

    assert np.mean(out.snr) == pytest.approx(expected_snr, rel=snr_rtol)


@pytest.mark.parametrize("process_type, config_type", ESTIMATORS, ids=["gmf", "dpt"])
def test_noise_and_snr_align_with_stepped_range_gates(process_type, config_type) -> None:
    """Return one local noise estimate per searched gate, including at both RX block edges.

    The sparse search spans two noise levels. Strong noise outside the selected
    RX block must stay out of the estimates. The echo uses the higher noise level.
    """
    _check_fast_time_noise_and_snr(
        process_type,
        config_type,
        search_gates=range(320, 2881, 8),
        background_gates=(320, 960, 2240, 2880),
        echoes={1600: 2.0},
        noise_window_scale=2.0,
    )


@pytest.mark.parametrize("process_type, config_type", ESTIMATORS, ids=["gmf", "dpt"])
def test_noise_estimation_excludes_multiple_echoes(process_type, config_type) -> None:
    """Exclude both above-threshold echoes from a window that covers both pulses.

    The echoes occupy distinct gates in a contiguous search. The noise estimate
    at the nearby background gate is sensitive to either echo leaking through.
    """
    _check_fast_time_noise_and_snr(
        process_type,
        config_type,
        search_gates=range(300, 1001),
        background_gates=(480,),
        echoes={500: 0.75, 660: 2.0},
        noise_window_scale=3.0,
    )


def _check_fast_time_noise_and_snr(
    process_type,
    config_type,
    search_gates: range,
    background_gates: tuple[int, ...],
    echoes: dict[int, float],
    noise_window_scale: float,
) -> None:
    exp = _experiment()
    n_ipp = 2
    n_trials = 32
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    noise_window_samples = int(noise_window_scale * n_ipp * pulse_samples)
    rx_start = TX_START_SAMPLES + search_gates.start
    rx_stop = TX_START_SAMPLES + search_gates[-1] + pulse_samples
    ipp_samples = rx_stop + noise_window_samples
    ipp_usec = ipp_samples * exp.t_samp_usec
    exp = exp.copy(t_ipp_usec=ipp_usec, t_rx_end_usec=ipp_usec, samples_per_file=ipp_samples, tx_channel=None)

    samples = np.arange(exp.ipp_samps)
    # The stepped search has a change in background between the early and late windows.
    noise_power_by_sample = np.where(samples < 1380, 0.01, 0.04)
    outside_rx = (samples < rx_start) | (samples >= rx_stop)
    noise_power_by_sample[outside_rx] = 4.0
    rng = np.random.default_rng(20261126)
    total_ipps = n_ipp * n_trials
    sigma = np.sqrt(noise_power_by_sample / 2)  # Standard deviation of each quadrature
    shape = (total_ipps, exp.ipp_samps)
    recorded = (sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))).ravel()
    for gate, amplitude in echoes.items():
        _, unit_echo, _ = _recording(exp, gate, n_ipp=total_ipps)
        recorded += amplitude * unit_echo

    cfg = config_type(
        n_ipp=n_ipp,
        min_range_gate=search_gates.start,
        max_range_gate=search_gates.stop,
        range_gate_step=search_gates.step,
        refine_doppler=False,
        tx_signal_model=True,
        min_acceleration=0,
        max_acceleration=0,
        num_cohints_per_file=n_trials,
        noise_window_scale=noise_window_scale,
    )
    process = process_type(cfg, _reader(exp, recorded), impl=Impl.numpy)
    out, _, _, _ = process.run(comm_rank=0, comm_size=1)["data"][0]
    assert out.noise_power_grid.shape == (n_trials, len(search_gates)), (
        "Expected one noise estimate per searched gate and coherent integration"
    )
    # TODO: below here is experimental - might need to change what we test depending on how we want
    # the implementation to behave

    echo_gates = list(echoes)
    noise_gates = [*background_gates, *echo_gates]
    noise_columns = [search_gates.index(gate) for gate in noise_gates]
    echo_columns = [search_gates.index(gate) for gate in echo_gates]
    np.testing.assert_array_less(
        cfg.noise_corr_limit,
        out.correlation_grid[:, echo_columns],
        err_msg="Injected echoes did not reach the correlation threshold for noise masking",
    )
    expected_noise_power = noise_power_by_sample[TX_START_SAMPLES + np.asarray(noise_gates)]
    # At least one pulse length of background per IPP is available at every
    # checked gate, including at block edges and in the window masking both echoes.
    # For zero-mean circular complex Gaussian noise, |z|**2 is exponential,
    # with standard deviation equal to its mean. Estimating one mean per IPP
    # costs one degree of freedom per IPP.
    noise_dof = n_ipp * (pulse_samples - 1)
    noise_rtol = 6 / np.sqrt(n_trials * noise_dof) + 1 / pulse_samples
    np.testing.assert_allclose(
        np.mean(out.noise_power_grid[:, noise_columns], axis=0),
        expected_noise_power,
        rtol=noise_rtol,
        err_msg=f"Wrong background power at gates {noise_gates}",
    )
    echo_noise_power = noise_power_by_sample[TX_START_SAMPLES + np.asarray(echo_gates)]
    expected_echo_power = n_ipp * pulse_samples * np.asarray(list(echoes.values())) ** 2
    # The variance of |signal + noise|**2 is P_noise**2 + 2*P_signal*P_noise.
    power_sem = np.sqrt((echo_noise_power**2 + 2 * expected_echo_power * echo_noise_power) / n_trials)
    # A gamma-distributed noise sum with shape noise_dof has inverse mean 1/(noise_dof - 1)
    # in units of the true noise power. Allow for this bias in the SNR ratio.
    inverse_noise_bias = n_ipp * pulse_samples / (noise_dof - 1) - 1
    snr_rtol = noise_rtol + np.max(6 * power_sem / expected_echo_power) + inverse_noise_bias
    np.testing.assert_allclose(
        np.mean(out.snr_grid[:, echo_columns], axis=0),
        expected_echo_power / echo_noise_power,
        rtol=snr_rtol,
        err_msg="SNR at the echo gates uses the wrong background power",
    )


@pytest.mark.parametrize("noise_window_ipps", [1, 10])
def test_noise_window_averages_per_ipp_variances(noise_window_ipps: int) -> None:
    """Aggregate the configured number of IPP variances with one IPP per matched filter.

    A loud IPP occurs every 20 IPPs. The highest local noise estimate should
    dilute its excess variance by the window length. Varying the DC offset
    between IPPs exposes pooling of raw samples across IPPs.
    """
    if "noise_window_ipps" not in GMFCfgParams.__dataclass_fields__:
        pytest.skip("The slow-time noise window option has not been merged")

    exp = _experiment().copy(tx_channel=None)
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    n_cycles = 32
    quiet_power, loud_power = 0.01, 0.10
    cycle_power = np.array([quiet_power] * 19 + [loud_power])
    ipp_power = np.tile(cycle_power, n_cycles)
    dc_offset = (-1.0) ** np.arange(ipp_power.size)
    rng = np.random.default_rng(20261126)
    shape = (ipp_power.size, exp.ipp_samps)
    sigma = np.sqrt(ipp_power / 2)[:, None]
    noise = sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    recorded = (noise + dc_offset[:, None]).ravel()

    gate = PROPAGATION_SAMPLES
    cfg = GMFCfgParams(
        n_ipp=1,
        min_range_gate=gate - 5,
        max_range_gate=gate + 6,
        tx_signal_model=True,
        min_acceleration=0,
        max_acceleration=0,
        num_cohints_per_file=ipp_power.size,
        noise_corr_limit=1.0,
        noise_window_scale=1.0,
        noise_window_ipps=noise_window_ipps,
    )
    process = _process(Impl.numpy, exp, cfg, recorded)
    out, _, _, _ = process.run(comm_rank=0, comm_size=1)["data"][0]

    # Exclude the record edges, as these depend on whether the
    # aggregation window is forward, trailing, or centered
    mid_gate = (gate - cfg.min_range_gate) // cfg.range_gate_step
    per_ipp = out.noise_power_grid[:, mid_gate].reshape(n_cycles, cycle_power.size)
    mean_cycle = np.mean(per_ipp[1:-1], axis=0)
    rtol = 6 / np.sqrt((n_cycles - 2) * (pulse_samples - 1)) + 1 / pulse_samples
    peak_power = quiet_power + (loud_power - quiet_power) / noise_window_ipps
    np.testing.assert_allclose(
        [mean_cycle.min(), mean_cycle.max()],
        [quiet_power, peak_power],
        rtol=rtol,
        err_msg=f"Wrong noise variance for a {noise_window_ipps}-IPP noise window",
    )


@pytest.mark.parametrize("process_type, config_type", ESTIMATORS, ids=["gmf", "dpt"])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_input_power_with_fractional_filtered_template(
    process_type,
    config_type,
    implementation,
) -> None:
    exp = _experiment(ReceiverChainModel.triangular_fir)
    n_ipp = 2
    amplitude = 1.7
    delay = PROPAGATION_SAMPLES + 1 / 3
    tx, unit_echo, _ = _recording(exp, delay, n_ipp=n_ipp)
    recorded = tx + amplitude * unit_echo
    cfg = config_type(
        n_ipp=n_ipp,
        min_range_gate=PROPAGATION_SAMPLES,
        max_range_gate=PROPAGATION_SAMPLES + 1,
        range_gate_sub_resolution=3,
        frequency_decimation=2,
        refine_doppler=True,
        tx_signal_model=True,
        min_acceleration=0,
        max_acceleration=0,
    )
    process = process_type(cfg, _reader(exp, recorded), impl=Impl.numpy)

    variables = process.analyse_ipps(0)
    peak = np.argmax(variables.mf_responses)
    assert process.pro_params.ranges[peak] == pytest.approx(c * delay / exp.sample_rate, abs=RANGE_ATOL_M)
    unit_energy = np.vdot(unit_echo, unit_echo).real
    assert variables.mf_responses[peak] == pytest.approx(amplitude**2 * unit_energy, rel=1e-6)
    assert variables.mf_responses[peak] / variables.tx_pwr[peak] == pytest.approx(amplitude**2, rel=1e-6)
    assert variables.correlation[peak] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("radial_velocity_m_s", [-200.0, 200.0])
def test_single_ipp_parameter_recovery(
    implementation: Impl, modeled_tx: bool, radial_velocity_m_s: float
) -> None:
    exp = _experiment()
    sample_interval_s = exp.t_samp_usec * 1e-6
    delay_s = PROPAGATION_SAMPLES * sample_interval_s
    doppler_hz = -2 * radial_velocity_m_s / exp.wavelength

    cfg = _config(exp, PROPAGATION_SAMPLES).copy(tx_signal_model=modeled_tx)
    _, _, recorded = _recording(exp, PROPAGATION_SAMPLES, doppler_hz)
    process = _process(implementation, exp, cfg, recorded)

    range_m, frequency_hz, phase_rad = _estimate(process)
    residuals = (
        range_m - c * delay_s,
        frequency_hz - doppler_hz,
        np.angle(np.exp(1j * (phase_rad - ECHO_PHASE_RAD))),
    )
    errors = {
        "range": (residuals[0], RANGE_ATOL_M),
        "doppler": (residuals[1], DOPPLER_ATOL_HZ),
        "phase": (residuals[2], PHASE_ATOL_RAD),
    }
    for parameter, (error, tolerance) in errors.items():
        assert abs(error) < tolerance, f"{parameter} residual: {error}"


@pytest.mark.parametrize("refine_doppler", [False, True])
def test_acceleration_correction_uses_each_range_gates_rx_times(refine_doppler: bool) -> None:
    exp = _experiment()
    n_ipp = 2
    doppler_hz = 2500.0  # An exact FFT bin for this integration length.
    # Create an extreme chirp so an incorrect time origin would shifts the coarse peak
    acceleration = 6e7
    tx, rx, _ = _recording(exp, PROPAGATION_SAMPLES, phase_rad=0, n_ipp=n_ipp)
    times = np.arange(rx.size) / exp.sample_rate
    phase = ECHO_PHASE_RAD + 2 * np.pi * doppler_hz * times + np.pi * acceleration * times**2 / exp.wavelength

    recording = tx + rx * np.exp(1j * phase)

    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        n_ipp=n_ipp,
        min_range_gate=PROPAGATION_SAMPLES - 30,
        min_acceleration=acceleration,
        max_acceleration=acceleration,
        refine_doppler=refine_doppler,
    )
    process = _process(Impl.numpy, exp, cfg, recording)
    range_m, frequency_hz, phase_rad = _estimate(process)
    assert range_m == pytest.approx(PROPAGATION_SAMPLES * c / exp.sample_rate, abs=RANGE_ATOL_M)
    assert frequency_hz == pytest.approx(doppler_hz, abs=DOPPLER_ATOL_HZ), (
        "Acceleration correction shifted Doppler away from its value at the integration start"
    )
    assert abs(np.angle(np.exp(1j * (phase_rad - ECHO_PHASE_RAD)))) < PHASE_ATOL_RAD


@pytest.mark.parametrize("range_step", [1, 3])
@pytest.mark.parametrize("frequency_decimation", [1, 2])
def test_range_and_doppler_labels(range_step: int, frequency_decimation: int) -> None:
    """Test if range and doppler labels are correct even with higher steps and decimation"""
    exp = _experiment()
    first_gate, stop_gate, subdivisions = 200, 224, 3

    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        min_range_gate=first_gate,
        max_range_gate=stop_gate,
        range_gate_step=range_step,
        range_gate_sub_resolution=subdivisions,
        frequency_decimation=frequency_decimation,
    )
    # no point in parameterizing over impl here as we are testing the config labels
    process = _process(Impl.numpy, exp, cfg, np.zeros(exp.ipp_samps, dtype=np.complex128))
    pro = process.pro_params
    fft_length = exp.ipp_samps // frequency_decimation
    fft_sample_rate = exp.sample_rate / frequency_decimation
    expected_frequencies = (np.arange(fft_length) - fft_length // 2) * fft_sample_rate / fft_length
    gate_delays = (
        np.arange(first_gate, stop_gate, range_step)[:, None]
        + np.arange(subdivisions)[None, :] / subdivisions
    )
    expected_ranges = gate_delays.ravel() * c / exp.sample_rate  # Total two-way range
    np.testing.assert_allclose(
        pro.ranges,
        expected_ranges,
        rtol=0,
        atol=RANGE_ATOL_M,
        err_msg="Range labels [m] do not match the configured range-gate propagation delays",
    )
    np.testing.assert_allclose(
        pro.fft_frequencies,
        expected_frequencies,
        rtol=0,
        atol=1e-9,
        err_msg="Doppler labels [Hz] do not match the FFT bins at the decimated sample rate",
    )
    np.testing.assert_allclose(
        pro.range_rates,
        expected_frequencies * exp.wavelength,
        rtol=0,
        atol=1e-9,
        err_msg="Range-rate labels [m/s] do not match Doppler frequency times wavelength",
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("tx_phase_rad", [0.3, 2.3])
def test_observed_tx_frequency_and_phase_cancel(implementation: Impl, tx_phase_rad: float) -> None:
    exp = _experiment()
    doppler_hz = -2 * (-200.0) / exp.wavelength
    tx_offset_hz = 80.0
    cfg = _config(exp, PROPAGATION_SAMPLES)
    _, _, recorded = _recording(
        exp, PROPAGATION_SAMPLES, doppler_hz, tx_phase_rad=tx_phase_rad, tx_offset_hz=tx_offset_hz
    )
    process = _process(implementation, exp, cfg, recorded)
    _, frequency_hz, phase_rad = _estimate(process)

    assert frequency_hz == pytest.approx(doppler_hz, abs=DOPPLER_ATOL_HZ)

    phase_error = np.angle(np.exp(1j * (phase_rad - ECHO_PHASE_RAD)))
    assert abs(phase_error) < PHASE_ATOL_RAD, f"Echo phase error {phase_error} rad"


def test_remove_tx_monitor_phase_ramp() -> None:
    exp = _experiment()
    doppler_hz = -2 * (-200.0) / exp.wavelength
    monitor_frequencies_hz = (80.0, -130.0)
    n_ipp = len(monitor_frequencies_hz)
    tx, rx, _ = _recording(exp, PROPAGATION_SAMPLES, doppler_hz, n_ipp=n_ipp)
    pulse_samples = CODE.size * SAMPLES_PER_BAUD
    pulse_times = np.arange(pulse_samples) / exp.sample_rate
    for ipp, frequency in enumerate(monitor_frequencies_hz):
        first = ipp * exp.ipp_samps + TX_START_SAMPLES
        tx[first : first + pulse_samples] *= np.exp(2j * np.pi * frequency * pulse_times)
    recorded = tx + rx

    cfg = _config(exp, PROPAGATION_SAMPLES).copy(n_ipp=n_ipp, remove_tx_phase_ramp=True)
    range_m, frequency_hz, phase_rad = _estimate(_process(Impl.numpy, exp, cfg, recorded))

    assert range_m == pytest.approx(PROPAGATION_SAMPLES * c / exp.sample_rate, abs=RANGE_ATOL_M)
    assert frequency_hz == pytest.approx(doppler_hz, abs=DOPPLER_ATOL_HZ)
    phase_error = np.angle(np.exp(1j * (phase_rad - ECHO_PHASE_RAD)))
    assert abs(phase_error) < PHASE_ATOL_RAD, f"Echo phase error after TX ramp removal: {phase_error} rad"


@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("receiver_model", [ReceiverChainModel.none, *RECEIVERS])
def test_tx_extraction_or_generation(modeled_tx: bool, receiver_model: ReceiverChainModel) -> None:
    exp = _experiment(receiver_model)
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(tx_signal_model=modeled_tx)
    # The modeled tx version is given only the code and expdef,
    # The observed tx must preserve the recorded complex reference, including its carrier offset and phase
    tx_phase_rad = 0.0 if modeled_tx else 2.3
    tx_offset_hz = 0.0 if modeled_tx else 80.0
    tx, _, recorded = _recording(
        exp, PROPAGATION_SAMPLES, tx_phase_rad=tx_phase_rad, tx_offset_hz=tx_offset_hz
    )
    process = _process(Impl.numpy, exp, cfg, recorded)
    extracted = process.get_data(0, process.pro_params.read_length)
    padding = int(np.ceil(get_reciver_chain(receiver_model).delay))
    expected_tx = tx[TX_START_SAMPLES - padding : TX_START_SAMPLES + CODE.size * SAMPLES_PER_BAUD + padding]

    # This checks GMFProcess extraction/generation
    # TODO: we probably dont want to enforce exact tx simulation replication with ours here? or do
    # we?
    np.testing.assert_allclose(
        extracted.tx[:, 0],
        expected_tx,
        rtol=0,
        atol=1e-7,
        err_msg=f"TX does not match the recorded waveform with receiver {receiver_model}",
    )
    # Since we have no noise, this actually checks if we got the entire pulse
    np.testing.assert_allclose(
        np.sum(np.abs(extracted.tx[:, 0]) ** 2),
        np.sum(np.abs(tx) ** 2),
        rtol=1e-6,
        err_msg="TX extraction discarded part of the filtered pulse",
    )


@pytest.mark.parametrize("receiver_model", RECEIVERS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("compensate_receiver_delay", [False, True], ids=["causal_data", "compensated_data"])
@pytest.mark.parametrize("read_offset", [0, 3])
def test_configured_tx_delay_recovers_propagation_range(
    receiver_model: ReceiverChainModel,
    modeled_tx: bool,
    compensate_receiver_delay: bool,
    read_offset: int,
) -> None:
    """A known TX trigger shift and acquisition delay must not become target range."""
    exp = _experiment(receiver_model)
    receiver = get_reciver_chain(receiver_model)
    trigger_delay = 2 + 1 / 3
    tx_delay = trigger_delay + (0 if compensate_receiver_delay else receiver.delay)
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        n_ipp=2,
        # Include some random float point error to check it does not break processing
        tx_delay=tx_delay + 1e-11,
        samp_offset=read_offset,
        tx_signal_model=modeled_tx,
        range_gate_sub_resolution=3,
    )
    recorded_tx, _, recorded = _recording(
        exp,
        PROPAGATION_SAMPLES,
        n_ipp=4,
        tx_delay_samples=trigger_delay,
        compensate_receiver_delay=compensate_receiver_delay,
    )
    process = _process(Impl.numpy, exp, cfg, np.pad(recorded, (read_offset, 0)))
    first_sample = exp.ipp_samps
    extracted = process.get_data(first_sample, process.pro_params.read_length)
    # Since we have no noise, this actually checks if we got the entire pulse
    np.testing.assert_allclose(
        np.sum(np.abs(extracted.tx[:, 0]) ** 2),
        np.sum(np.abs(recorded_tx[first_sample : first_sample + process.pro_params.read_length]) ** 2),
        rtol=1e-6,
        err_msg="Configured TX window discarded filtered pulse energy",
    )
    range_m, frequency_hz, phase_rad = _estimate(process, first_sample)
    np.testing.assert_allclose(
        range_m,
        PROPAGATION_SAMPLES * c / exp.sample_rate,
        rtol=0,
        atol=RANGE_ATOL_M,
        err_msg="TX trigger/filter delay leaked into the propagation range",
    )
    np.testing.assert_allclose(
        frequency_hz,
        0,
        rtol=0,
        atol=DOPPLER_ATOL_HZ,
        err_msg="TX alignment introduced spurious Doppler for a stationary target",
    )
    np.testing.assert_allclose(
        np.angle(np.exp(1j * (phase_rad - ECHO_PHASE_RAD))),
        0,
        atol=PHASE_ATOL_RAD,
        err_msg="TX alignment changed the recovered echo phase",
    )


def test_receive_only_mu_recovers_range_at_rx_start() -> None:
    exp = mu_exp
    receiver = get_reciver_chain(exp.fir_filter)
    rx_first = exp.t_rx_start_usec // exp.t_samp_usec
    subdivisions = 3
    delay_adc = rx_first * receiver.decimation + receiver.decimation // subdivisions
    adc_per_baud = exp.baud_length_usec * receiver.decimation // exp.t_samp_usec
    adc_pulse = np.repeat(exp.code, adc_per_baud)
    adc_echo = np.zeros(exp.ipp_samps * receiver.decimation, dtype=np.complex128)
    adc_echo[delay_adc : delay_adc + adc_pulse.size] = adc_pulse * np.exp(1j * ECHO_PHASE_RAD)

    # The MU loader zero-pads the unrecorded samples outside the receive interval.
    recorded = receiver.model(adc_echo)
    recorded[:rx_first] = 0
    recorded[exp.t_rx_end_usec // exp.t_samp_usec :] = 0
    delay_samples = delay_adc / receiver.decimation
    cfg = _config(exp, delay_samples).copy(
        min_range_gate=rx_first,
        max_range_gate=-1,
        range_gate_sub_resolution=subdivisions,
        frequency_decimation=4,
    )

    process = _process(Impl.numpy, exp, cfg, recorded)
    range_m, frequency_hz, phase_rad = _estimate(process)
    assert range_m == pytest.approx(c * delay_samples / exp.sample_rate, abs=RANGE_ATOL_M, rel=0)
    assert frequency_hz == pytest.approx(0, abs=DOPPLER_ATOL_HZ)
    assert phase_rad == pytest.approx(ECHO_PHASE_RAD, abs=PHASE_ATOL_RAD)


@pytest.mark.parametrize("modeled_tx", [False, True])
def test_default_range_limit_includes_last_complete_echo(modeled_tx: bool) -> None:
    exp = _experiment()
    delay = IPP_SAMPLES - TX_START_SAMPLES - CODE.size * SAMPLES_PER_BAUD
    _, _, recorded = _recording(exp, delay, n_ipp=2)
    # TODO: we should probably allow partial echoes in the future, then this test needs to change
    cfg = _config(exp, delay).copy(
        n_ipp=2,
        min_range_gate=delay - 2,
        max_range_gate=-1,
        tx_signal_model=modeled_tx,
    )
    process = _process(Impl.numpy, exp, cfg, recorded)
    range_m, frequency_hz, _ = _estimate(process)
    np.testing.assert_allclose(
        range_m,
        delay * c / exp.sample_rate,
        rtol=0,
        atol=RANGE_ATOL_M,
        err_msg="Default range limit omitted the last complete echo or crossed an IPP limit",
    )
    np.testing.assert_allclose(
        frequency_hz, 0, atol=DOPPLER_ATOL_HZ, err_msg=f"Frequency not within {DOPPLER_ATOL_HZ} hz tolerance"
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("n_ipp", [2, 3])
def test_pulse_phase_reversal_cancels(implementation: Impl, modeled_tx: bool, n_ipp: int) -> None:
    # A stationary target returns CODE, -CODE, CODE, ... with a fixed echo
    # phase. Correct decoding removes those known pi reversals and integrates
    # every pulse coherently, rather than interpreting them as doppler/phase shifts
    exp = _experiment()
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(n_ipp=n_ipp, tx_signal_model=modeled_tx)
    _, _, recorded = _recording(exp, PROPAGATION_SAMPLES, n_ipp=n_ipp)
    process = _process(implementation, exp, cfg, recorded)
    out = process.analyse_ipps(0)
    peak = np.argmax(out.mf_responses)
    expected_coherent_power = n_ipp * CODE.size * SAMPLES_PER_BAUD

    # check coherence directly: an unrelated range-label error should
    # not hide this failure to remove the transmitter pulse-to-pulse phase change
    assert out.doppler_frequencies[peak] == pytest.approx(0, abs=DOPPLER_ATOL_HZ)
    phase_error = np.angle(np.exp(1j * (out.phases[peak] - ECHO_PHASE_RAD)))
    assert abs(phase_error) < PHASE_ATOL_RAD

    # GMF uses a unit-energy TX template, unit echo amplitude should give power = N_TX
    assert out.mf_responses[peak] == pytest.approx(expected_coherent_power, rel=1e-6)


@pytest.mark.parametrize("first_ipp, n_ipp", [(0, 1), (1, 1), (2, 4)])
def test_modeled_tx_selects_distinct_codes(first_ipp: int, n_ipp: int) -> None:
    # try different code patterns, starting
    # at code 2 and reading four IPPs also tests code-cycle wraparound
    codes = np.stack([CODE, np.roll(CODE, 1), np.roll(CODE, 2)])
    exp = replace(_experiment(), code=codes)
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(n_ipp=n_ipp, tx_signal_model=True)
    first_sample = first_ipp * exp.ipp_samps
    recorded = np.zeros((first_ipp + n_ipp) * exp.ipp_samps, dtype=np.complex128)
    process = _process(Impl.numpy, exp, cfg, recorded)
    extracted = process.get_data(first_sample, process.pro_params.read_length)

    code_indices = (first_ipp + np.arange(n_ipp)) % len(codes)
    expected_tx = np.repeat(codes[code_indices], SAMPLES_PER_BAUD, axis=1).ravel()
    # test GMFProcess actual code selection and TX generator
    np.testing.assert_allclose(
        extracted.tx[:, 0],
        expected_tx,
        rtol=0,
        atol=1e-7,
        err_msg=f"Modeled TX code selection/order is incorrect: {first_ipp=}, expected {code_indices=}",
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("receiver_model", RECEIVERS)
@pytest.mark.parametrize("fractional_delay", [0.0, 1 / 3], ids=["whole_sample", "adc_subsample"])
def test_receiver_delay_range_recovery(
    implementation: Impl, modeled_tx: bool, receiver_model: ReceiverChainModel, fractional_delay: float
) -> None:
    exp = _experiment(receiver_model)
    delay_samples = PROPAGATION_SAMPLES + fractional_delay
    # Stationary echo: no doppler or migration ambiguity.
    cfg = _config(exp, delay_samples).copy(tx_signal_model=modeled_tx, range_gate_sub_resolution=3)
    _, _, recorded = _recording(exp, delay_samples)
    process = _process(implementation, exp, cfg, recorded)
    range_m, _, _ = _estimate(process)
    expected_range_m = delay_samples * c / exp.sample_rate
    assert range_m == pytest.approx(expected_range_m, abs=RANGE_ATOL_M), (
        f"Range error {range_m - expected_range_m} m; "
        f"{(range_m - expected_range_m) * exp.sample_rate / c} output samples"
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("modeled_tx", [False, True], ids=["observed_tx", "modeled_tx"])
@pytest.mark.parametrize("frequency_decimation", [1, 2])
@pytest.mark.parametrize("refine_doppler", [False, True])
@pytest.mark.parametrize(
    "n_ipp, read_offset, range_step",
    [(1, 3, 1), (3, 0, 1), (1, 0, 3), (3, 0, 3), (3, 3, 3)],
)
def test_read_origin_stepped_gates_and_ipp_gaps(
    implementation: Impl,
    modeled_tx: bool,
    frequency_decimation: int,
    refine_doppler: bool,
    n_ipp: int,
    read_offset: int,
    range_step: int,
) -> None:
    exp = _experiment()
    # Refined estimates can use an off-bin true value, coarse estimates use an exact FFT bin
    doppler_hz = (2.25 if refine_doppler else 5) * exp.sample_rate / exp.ipp_samps

    search_steps = int(np.ceil(SAMPLES_PER_BAUD / range_step))
    cfg = _config(exp, PROPAGATION_SAMPLES).copy(
        n_ipp=n_ipp,
        samp_offset=read_offset,
        tx_signal_model=modeled_tx,
        frequency_decimation=frequency_decimation,
        refine_doppler=refine_doppler,
        range_gate_step=range_step,
        min_range_gate=PROPAGATION_SAMPLES - search_steps * range_step,
        max_range_gate=PROPAGATION_SAMPLES + search_steps * range_step + 1,
    )
    first_sample = exp.ipp_samps
    _, _, recorded = _recording(exp, PROPAGATION_SAMPLES, doppler_hz, n_ipp=n_ipp + 2)
    process = _process(implementation, exp, cfg, np.pad(recorded, (read_offset, 0)))
    range_m, frequency_hz, phase_rad = _estimate(process, first_sample)
    expected_phase = ECHO_PHASE_RAD + 2 * np.pi * doppler_hz * first_sample / exp.sample_rate
    residuals = (
        range_m - PROPAGATION_SAMPLES * c / exp.sample_rate,
        frequency_hz - doppler_hz,
        np.angle(np.exp(1j * (phase_rad - expected_phase))),
    )
    errors = {
        "range": (residuals[0], RANGE_ATOL_M),
        "doppler": (residuals[1], DOPPLER_ATOL_HZ),
        "phase": (residuals[2], PHASE_ATOL_RAD),
    }
    for parameter, (error, tolerance) in errors.items():
        assert abs(error) < tolerance, f"{parameter} residual: {error}"
