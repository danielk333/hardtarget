"""Generate recorded complex voltages for the simulation output formats."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from pyant.models.array import Array, ArrayParams
from radardef.types import ExpDef
from scipy.constants import c

from .receiver_chain import get_reciver_chain
from .tx_model import sample_pulse_code
from .utils import noise_generator


class PulseSimulator:
    """Sample an unaliased echo on the ADC grid, then model the digital receiver."""

    def __init__(
        self,
        exp_def: ExpDef,
        trajectory: Callable[[npt.NDArray], tuple[npt.ArrayLike, npt.NDArray | None]],
        receiver_chain: str | None = None,
        noise_sigma: float | None = None,
        snr_function: Callable | None = None,
        n_channels: int = 1,
        beam: Array | None = None,
        beam_params: ArrayParams | None = None,
    ) -> None:
        self.exp = exp_def if receiver_chain is None else exp_def.copy(fir_filter=str(receiver_chain))
        self.receiver = get_reciver_chain(self.exp.fir_filter)
        self.trajectory = trajectory
        self.noise_sigma = noise_sigma
        self.snr_function = snr_function
        self.n_channels = n_channels
        self.beam = beam
        self.beam_params = beam_params
        self.code = np.atleast_2d(self.exp.code)

        self.adc_rate = self.exp.sample_rate * self.receiver.decimation
        self.adc_ticks = np.arange(self.exp.ipp_samps * self.receiver.decimation)
        self.adc_time_s = self.adc_ticks / self.adc_rate
        self.tx_start_adc = self.exp.t_tx_start_usec * self.receiver.decimation / self.exp.t_samp_usec
        self.pulse_duration_usec = self.exp.t_tx_end_usec - self.exp.t_tx_start_usec
        self.rx_start = round(self.exp.t_rx_start_usec / self.exp.t_samp_usec)
        self.rx_stop = round(self.exp.t_rx_end_usec / self.exp.t_samp_usec)
        self.rx_window = slice(self.rx_start, self.rx_stop)
        self.tx_waveforms: dict[int, npt.NDArray[np.complexfloating]] = {}

    def _sample_code(
        self, code_index: int, transmit_usec: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.complex128]:
        return sample_pulse_code(
            self.code[code_index], transmit_usec, self.exp.baud_length_usec, self.exp.t_ipp_usec
        )

    def record_tx(self, ipp_index: int) -> npt.NDArray[np.complexfloating]:
        """Return the filtered TX monitor voltage for a full IPP at unit amplitude (uses an internal
        cache in `self.tx_waveforms`)."""
        code_index = ipp_index % len(self.code)
        if code_index not in self.tx_waveforms:
            tx_usec = (self.adc_ticks - self.tx_start_adc) * self.exp.t_samp_usec / self.receiver.decimation
            inside = (tx_usec >= 0) & (tx_usec < self.pulse_duration_usec)
            adc_tx = np.zeros(self.adc_ticks.shape, dtype=np.complex128)
            adc_tx[inside] = self._sample_code(code_index, tx_usec[inside])
            self.tx_waveforms[code_index] = self.receiver.model(adc_tx)
        return self.tx_waveforms[code_index]

    def record_rx(
        self, ipp_index: int, target_start_usec: int, target_end_usec: int
    ) -> npt.NDArray[np.complex128]:
        """Return the recorded receive window for each channel, with output noise."""
        shape = (self.n_channels, self.rx_stop - self.rx_start)
        if self.noise_sigma:
            rx = noise_generator(self.noise_sigma, shape)
        else:
            rx = np.zeros(shape, dtype=np.complex128)
        ipp_start_usec = ipp_index * self.exp.t_ipp_usec
        if (
            ipp_start_usec + self.exp.t_tx_start_usec < target_start_usec
            or ipp_start_usec + self.exp.t_tx_end_usec > target_end_usec
        ):
            return rx

        time_s = ipp_start_usec * 1e-6 + self.adc_time_s
        ranges, directions = self.trajectory(time_s)
        paths = np.broadcast_to(ranges, time_s.shape)
        # The same apparent two-way path determines the code delay and carrier phase.
        arrival_adc = self.tx_start_adc + paths / c * self.adc_rate
        nearest_tick = np.rint(arrival_adc)
        arrival_adc = np.where(
            np.isclose(arrival_adc, nearest_tick, rtol=0, atol=1e-8), nearest_tick, arrival_adc
        )
        # Multiply by the recorded interval before division to keep aligned baud edges exact.
        tx_usec = (self.adc_ticks - arrival_adc) * self.exp.t_samp_usec / self.receiver.decimation
        valid = np.isfinite(paths) & (paths >= 0) & (tx_usec >= 0) & (tx_usec < self.pulse_duration_usec)
        if not np.any(valid):
            return rx

        phase = 2 * np.pi * np.remainder(paths[valid], self.exp.wavelength) / self.exp.wavelength
        snr = self.snr_function(time_s[valid]) if self.snr_function is not None else 1.0
        noise_power = 2 * self.noise_sigma**2 if self.noise_sigma else 1.0
        adc_voltage = (
            self._sample_code(ipp_index % len(self.code), tx_usec[valid])
            * np.sqrt(snr * noise_power)
            * np.exp(1j * phase)
        )
        adc_echo = np.zeros(self.adc_ticks.shape, dtype=np.complex128)
        # TODO: would be cool to be able to simulate changing the tx beam pointing direction with a
        # function and simulate the echo amplitude trough this, for now we can store it in the
        # output file like with DRF i guess?
        if self.beam is None or self.beam_params is None or directions is None:
            adc_echo[valid] = adc_voltage
            rx += self.receiver.model(adc_echo)[self.rx_window]
        else:
            if directions.ndim > 1:
                directions = np.broadcast_to(directions, (3, time_s.size))[:, valid]
            gains = self.beam.channel_signals(directions, self.beam_params)
            gains = np.asarray(gains).reshape(self.n_channels, -1)
            for channel, gain in enumerate(gains):
                adc_echo[valid] = gain * adc_voltage
                rx[channel] += self.receiver.model(adc_echo)[self.rx_window]
        return rx
