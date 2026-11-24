#include <complex.h>
#include <fftw3.h>
#include <stdio.h>
#include <stdlib.h>

#include "../optimize/solvers.h"
#include "../utils/fftw_utils.h"
#include "mf.h"

/*
Fast Discrete Polynomial Phase transform
*/
int fdpt(
    float* tx,                    // 1
    int tx_len,                   // 2
    float* rx,                    // 3
    int rx_len,                   // 4
    int sub_res_len,              // 5
    double* accelerations,        // 6
    int* rgs,                     // 7
    int n_rg,                     // 8
    int frequency_decimation,     // 9
    int decimation,               // 10
    float wavelength,             // 11
    double* mf_response,          // 12
    double* doppler_frequencies,  // 13
    double* range_accelerations,  // 14
    double* phases,               // 15
    double* correlation,          // 16
    int* il0_rx_window,           // 17
    int* il1_rx_window,           // 18
    int* dec_rx_inds,             // 19
    int dec_signal_len,           // 20
    int dec_tau_samp,             // 21
    double* fft_frequencies,      // 22
    int fft_frequencies_len,      // 23
    float sample_rate,            // 24
    int refine_acceleration,      // 25
    int refine_doppler            // 26
) {
    fftwf_complex* echo;
    fftwf_complex* in;
    fftwf_complex* in_tau;
    fftwf_complex* out;
    fftwf_complex* out_tau;
    fftwf_complex* decoded_signal;
    fftwf_complex* acceleration_phasor;
    fftwf_plan p;
    fftwf_plan p_tau;
    int echo_len;

    echo_len = (int)(tx_len / frequency_decimation);
    echo = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    in = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    out = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    in_tau = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_tau_samp);
    out_tau = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_tau_samp);
    decoded_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * tx_len);
    acceleration_phasor = fftwf_malloc(sizeof(fftwf_complex) * echo_len);

    double* full_times = (double*)malloc((size_t)tx_len * sizeof(double));
    double full_sample_rate = (double)sample_rate / (double)decimation;

    p = fftwf_plan_dft_1d(dec_signal_len, in, out, FFTW_FORWARD, FFT_PLAN_ID);
    p_tau = fftwf_plan_dft_1d(dec_tau_samp, in_tau, out_tau, FFTW_FORWARD, FFT_PLAN_ID);
    int in_tau_peak;
    int in_peak;

    // for each range gate
    for (int ri = 0; ri < n_rg; ri++) {
        int drg = rgs[ri] / frequency_decimation;

        for (int ti = 0; ti < tx_len; ti++) {
            int full_index = il0_rx_window[ti] + rgs[ri];
            full_times[ti] = (double)full_index / full_sample_rate;
        }

        for (int sri = 0; sri < sub_res_len; sri++) {
            int ind = sri + ri * sub_res_len;
            for (int fi = 0; fi < dec_signal_len; fi++) {
                in[fi] = 0.0 + 0.0 * I;
            }
            for (int fi = 0; fi < dec_tau_samp; fi++) {
                in_tau[fi] = 0.0 + 0.0 * I;
            }

            // Calculate decoded signal
            compute_decoded_signal(decoded_signal, tx, tx_len, rx, sri, sub_res_len, rgs[ri], il1_rx_window);
            // Calculate echo
            decimate_echo_signal(echo, echo_len, decoded_signal, tx_len, frequency_decimation);

            compute_phase_difference(in, dec_signal_len, in_tau, dec_tau_samp, echo, echo_len, dec_rx_inds, drg);
            fftwf_execute(p_tau);

            in_tau_peak = find_fftwf_peak(out_tau, dec_tau_samp);

            // FFT shift the tau peak
            in_tau_peak = (in_tau_peak + dec_tau_samp / 2) % dec_tau_samp;

            // Compute phasor for choosen acceleration
            compute_acceleration_phasor(
                acceleration_phasor, full_times, accelerations[in_tau_peak], echo_len, wavelength, frequency_decimation
            );
            // Echo * acceleration phasor
            multiply_acc_phasors(in, echo, echo_len, acceleration_phasor, 0, dec_rx_inds, drg);

            // fft in and store result in out
            fftwf_execute(p);
            // Shift ft
            fft_shift_1d(out, dec_signal_len);

            in_peak = find_fftwf_peak(out, dec_signal_len);

            float real = crealf(out[in_peak]);
            float imag = cimagf(out[in_peak]);
            mf_response[ind] = (real * real) + (imag * imag);
            doppler_frequencies[ind] = fft_frequencies[in_peak];
            range_accelerations[ind] = accelerations[in_tau_peak];
            phases[ind] = atan2f(imag, real);

            // Full decoded signal
            compensate_doppler_drift(
                decoded_signal, decoded_signal, full_times, range_accelerations[ind], wavelength, tx_len
            );

            int v_ind_p = in_peak;
            if (in_peak < fft_frequencies_len - 1) {
                v_ind_p += 1;
            }
            int v_ind_m = in_peak;
            if (in_peak > 0) {
                v_ind_m -= 1;
            }

            if (refine_acceleration) {
                // do stuff
            } else if (refine_doppler) {
                doppler_frequencies[ind] = dtft_solve(
                    decoded_signal,
                    full_times,
                    echo_len,
                    fft_frequencies[v_ind_m],
                    fft_frequencies[v_ind_p],
                    &mf_response[ind],
                    &phases[ind]
                );
            } else {
                double complex sum = dtft_fractor_sum(doppler_frequencies[ind], decoded_signal, full_times, tx_len);
                double real = creal(sum);
                double imag = cimag(sum);
                mf_response[ind] = (real * real) + (imag * imag);
                phases[ind] = atan2(imag, real);
            }

            // Calculate correlation
            double tx_energy = compute_signal_energy(tx, tx_len, sub_res_len, sri, NULL);
            double rx_energy = compute_signal_energy(rx, tx_len, 1, rgs[ri], il1_rx_window);
            if (tx_energy > 0 && rx_energy > 0) {
                correlation[ind] = compute_correlation(
                    decoded_signal, full_times, tx_len, doppler_frequencies[ind], tx_energy * rx_energy
                );
            }
        }
    }
    fftwf_free(decoded_signal);
    fftwf_free(in);
    fftwf_free(out);
    fftwf_free(in_tau);
    fftwf_free(out_tau);
    fftwf_free(echo);
    fftwf_free(acceleration_phasor);
    fftwf_free(full_times);
    fftwf_destroy_plan(p);
    fftwf_destroy_plan(p_tau);
    return 0;  // Success
}
