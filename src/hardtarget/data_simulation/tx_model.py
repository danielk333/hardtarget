"""
Tx signal models, used to simulate tx signals when not available.
"""

import numpy as np
import numpy.typing as npt
from radardef.types import ExpDef
from scipy import interpolate
from scipy.fft import fft, fftfreq, ifft

from hardtarget.constants import ReceiverChainModel
from hardtarget.data_simulation.receiver_chain import (
    DigitalReceiverChain,
    get_reciver_chain,
)


def match_pulse_code(
    tx_signal: npt.NDArray[np.complex128],
    codes: npt.NDArray[np.float64],
    baud_length_usec: int,
    t_samp_usec: int,
    ipp_t_usec: int,
) -> npt.NDArray[np.float64]:

    matches = np.zeros((codes.shape[0],), dtype=np.float64)
    for ind in range(len(matches)):
        signal = simulate_pulse_code(
            code=codes[ind, :],
            baud_length_usec=baud_length_usec,
            t_samp_usec=t_samp_usec,
            ipp_t_usec=ipp_t_usec,
            signal_length=len(tx_signal),
        )
        matches[ind] = np.abs(np.sum(tx_signal * np.conj(signal)))
    return matches


def tx_modulation_model(
    tx_signal: npt.NDArray[np.complex128],
    tx_stencil: npt.NDArray[np.bool],
    sub_resolution: int | npt.NDArray[np.float64] = 1,
    kind: str = "linear",
    filt: ReceiverChainModel | DigitalReceiverChain | str = ReceiverChainModel.none,
) -> npt.NDArray[np.complex128]:
    """
    Extract subsamples from a existing tx signal

    """

    if isinstance(filt, (ReceiverChainModel, str)):
        filt = get_reciver_chain(filt)

    if isinstance(sub_resolution, int):
        offsets = np.linspace(0, 1, sub_resolution, endpoint=False)
    else:
        offsets = sub_resolution

    modulated_tx = np.zeros((tx_signal.size, len(offsets)), dtype=tx_signal.dtype)

    # Create interpolator for signal
    sample = np.arange(tx_signal.size)
    fun = interpolate.interp1d(
        sample,
        tx_signal,
        kind=kind,
        bounds_error=False,
        fill_value=0,
    )

    # Use the recorded timing, whether or not acquisition compensated the
    # receiver delay. Applying `.delay` here would shift the reference twice!
    super_sample = np.arange(tx_signal.size)

    for ind in range(len(offsets)):
        x = fun(super_sample - offsets[ind])
        modulated_tx[tx_stencil, ind] = x[tx_stencil]

    return modulated_tx


def simulate_pulse_code(
    code: npt.NDArray[np.float64],
    baud_length_usec: int,
    t_samp_usec: float,
    ipp_t_usec: int,
    signal_length: int,
    start_samp: float = 0,
) -> npt.NDArray[np.complex128]:

    # Keep a pulse that starts on an ADC tick aligned after unit conversion.
    nearest_sample = round(start_samp)
    if np.isclose(start_samp, nearest_sample, rtol=0, atol=1e-8):
        start_samp = nearest_sample
    t_usec = (np.arange(signal_length) - start_samp) * t_samp_usec
    return sample_pulse_code(code, t_usec, baud_length_usec, ipp_t_usec)


def sample_pulse_code(
    code: npt.NDArray[np.float64],
    t_usec: npt.NDArray[np.float64],
    baud_length_usec: int,
    ipp_t_usec: int,
) -> npt.NDArray[np.complex128]:
    """Sample the code at elapsed transmit times relative to the first baud."""
    code_2d = np.atleast_2d(code)
    num_pulses, code_length = code_2d.shape

    t_in_ipp_usec = t_usec % ipp_t_usec
    t_ind = (t_in_ipp_usec // baud_length_usec).astype(np.int64)

    signal = np.zeros(t_usec.shape, dtype=np.complex128)

    pulse_ind = (t_usec // ipp_t_usec).astype(np.int64)
    inds = np.logical_and.reduce(
        (
            t_in_ipp_usec >= 0,
            t_in_ipp_usec < baud_length_usec * code_length,
            pulse_ind >= 0,
            pulse_ind < num_pulses,
        )
    )

    signal[inds] = code_2d[pulse_ind[inds], t_ind[inds]]
    return signal


def phase_flip_model_impulse(
    filt: ReceiverChainModel | DigitalReceiverChain | str,
    sample_offset: float = 0.5,
) -> npt.NDArray[np.complex128]:
    if isinstance(filt, (ReceiverChainModel, str)):
        filt = get_reciver_chain(filt)

    offsets = np.linspace(-sample_offset, sample_offset, int(filt.decimation * 2 * sample_offset))

    res = np.full((len(offsets), 3), np.nan, dtype=np.complex128)
    for ind, offset in enumerate(offsets):
        signal = np.full((10 * filt.decimation,), -1, dtype=np.complex128)
        signal[: np.floor((5 + offset) * filt.decimation).astype(np.int64)] = 1
        fsignal = filt.model(signal)

        # The compensated receiver centers the transition near sample 5.
        res[ind, 0] = fsignal[5]
        res[ind, 1] = fsignal[6]
        res[ind, 2] = fsignal[4]
    return res


def phase_flip_model(
    filt: ReceiverChainModel | DigitalReceiverChain | str,
    sample_offset: float = 0.5,
) -> npt.NDArray[np.complex128]:

    if isinstance(filt, (ReceiverChainModel, str)):
        filt = get_reciver_chain(filt)

    offsets = np.linspace(-sample_offset, sample_offset, int(filt.decimation * 2 * sample_offset))

    res = np.full((len(offsets), 3), np.nan, dtype=np.complex128)
    for ind, offset in enumerate(offsets):
        signal = np.full((10 * filt.decimation,), -1, dtype=np.complex128)
        signal[: np.floor((5 + offset) * filt.decimation).astype(np.int64)] = 1
        fsignal = filt.model(signal)

        res[ind, 0] = fsignal[5]
        res[ind, 1] = fsignal[6]
        res[ind, 2] = fsignal[4]
    return res


def tx_signal_model(
    code: tuple[float] | tuple[tuple[float, ...], ...] | npt.NDArray[np.float64],
    baud_length_usec: int,
    t_samp_usec: int,
    ipp_samps: int,
    read_length: int,
    bandwidth: float | None,
    start_samp: float = 0,
    sub_resolution: int | npt.NDArray[np.float64] = 1,
    filt: ReceiverChainModel | DigitalReceiverChain | str = ReceiverChainModel.b414d15_gaus,
    normalize: bool = False,
    doppler_hz: float = 0.0,
    phase_rad: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """
    Tx signal simulation, based on a filtered version of a analytic coded finite bandwidth signal.

    Args:
        code: Transmitted code, single array for one code, multiple arrays if varying per ipp
        baud_length_usec: Transmission baud length
        t_samp_usec: Receiver sample time
        ipp_samps: interpulse period samples
        read_length: How many samples to generate
        bandwith: Bandwith of transmitter
        start_samp: start sample relative to the inter pulse period, the generated data will start at this point.
        sub_resolution: Datapoints per sample to use when upsampling the tx signal
        fir_filter: Downsampling filter used on transmitter
        normalize: Normalize the output signal (z-score transform)
        doppler_hz: Baseband frequency shift before receiver filtering
        phase_rad: Baseband phase at the first ADC sample

    Returns:
        Tx signal of size (read_length, sub resolution) containing the interpolated signal based on the code
    """
    # TODO: update docstring

    if isinstance(filt, (ReceiverChainModel, str)):
        filt = get_reciver_chain(filt)

    ipp_t_usec = ipp_samps * t_samp_usec

    if isinstance(code, tuple):
        code = np.array(code).astype(np.float64)

    if isinstance(sub_resolution, int):
        offsets = np.linspace(0, 1, sub_resolution, endpoint=False)
    else:
        offsets = sub_resolution

    signals = np.zeros((read_length, len(offsets)), dtype=np.complex128)

    for ind in range(len(offsets)):
        signal = simulate_pulse_code(
            code=code,
            baud_length_usec=baud_length_usec,
            t_samp_usec=t_samp_usec / filt.decimation,
            ipp_t_usec=ipp_t_usec,
            signal_length=read_length * filt.decimation,
            start_samp=(start_samp + offsets[ind]) * filt.decimation,
        )
        # filter to the initial bandwidth of the transmitter
        if bandwidth is not None:
            spectrum = fft(signal)
            freqs = fftfreq(len(signal), d=t_samp_usec * 1e-6 / filt.decimation)
            mask = np.abs(freqs) <= bandwidth / 2
            filtered_spectrum = spectrum * mask
            fsignal = ifft(filtered_spectrum)
            # TODO: Maybe use a finite transmitter impulse response and budget for
            # its tails in the TX window? This FFT cutoff is circular and this
            # approximation discards ringing outside the original pulse...
            # but probably good enough?
            inds = np.abs(signal) > 0
            signal[inds] = fsignal[inds]

        if doppler_hz != 0 or phase_rad != 0:
            time_s = np.arange(len(signal)) * (t_samp_usec * 1e-6 / filt.decimation)
            signal *= np.exp(1j * (phase_rad + 2 * np.pi * doppler_hz * time_s))

        # NOTE: receiver model already compensates its group delay
        signals[:, ind] = filt.model(signal)

    if normalize:
        mu = np.mean(signals, axis=0)
        sig = np.std(signals, axis=0)
        signals = (signals - mu[None, :]) / sig[None, :]

    return signals


def simulate_pulse(
    exp: ExpDef,
    delay_s: float,
    doppler_hz: float,
    phase_rad: float,
    amplitude: float = 1.0,
    tx_delay: float = 0.0,
) -> npt.NDArray[np.complex128]:
    """Simulate one recorded IPP with a fixed envelope delay and phase at IPP start.

    The code is sampled at the ADC rate. The receiver then filters and decimates
    the Doppler-shifted voltage. The return value includes the whole IPP, so a
    caller can apply the receive window of the experiment or processing method.
    """
    code = np.atleast_2d(exp.code)[0]
    recorded = tx_signal_model(
        code=code,
        baud_length_usec=exp.baud_length_usec,
        t_samp_usec=exp.t_samp_usec,
        ipp_samps=exp.ipp_samps,
        read_length=exp.ipp_samps,
        bandwidth=None,
        start_samp=exp.t_tx_start_usec / exp.t_samp_usec + tx_delay + delay_s * exp.sample_rate,
        filt=exp.fir_filter,
        doppler_hz=doppler_hz,
        phase_rad=phase_rad,
    )
    return amplitude * recorded[:, 0]
