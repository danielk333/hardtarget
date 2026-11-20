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
    float* acc_phasors,           // 6
    double* accelerations,        // 7
    int* rgs,                     // 8
    int n_rg,                     // 9
    int frequency_decimation,     // 10
    int decimation,               // 11
    float wavelength,             // 12
    double* mf_response,          // 13
    double* doppler_frequencies,  // 14
    double* range_accelerations,  // 15
    double* phases,               // 16
    double* correlation,          // 17
    int* il0_rx_window,           // 18
    int* il1_rx_window,           // 19
    int* dec_rx_inds,             // 20
    int dec_signal_len,           // 21
    int dec_tau_samp,             // 22
    double* fft_frequencies,      // 23
    int fft_frequencies_len,      // 24
    float sample_rate,            // 25
    int refine_acceleration,      // 26
    int refine_doppler            // 27
) {
    fftwf_complex* echo;
    fftwf_complex* in;
    fftwf_complex* in_tau;
    fftwf_complex* out;
    fftwf_complex* out_tau;
    fftwf_complex* dec_opt_signal;
    fftwf_complex* decoded_signal;

    fftwf_plan p;
    fftwf_plan p_tau;
    int echo_len;

    echo_len = (int)(tx_len / frequency_decimation);
    echo = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    in = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    out = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    in_tau = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_tau_samp);
    out_tau = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_tau_samp);
    dec_opt_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    decoded_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * tx_len);

    float* ft2 = (float*)malloc(sizeof(float) * dec_signal_len);
    double* full_times = (double*)malloc((size_t)tx_len * sizeof(double));

    double full_sample_rate = (double)sample_rate / (double)decimation;

    p = fftwf_plan_dft_1d(dec_signal_len, in, out, FFTW_FORWARD, FFT_PLAN_ID);
    p_tau = fftwf_plan_dft_1d(dec_tau_samp, in_tau, out_tau, FFTW_FORWARD, FFT_PLAN_ID);
    int in_tau_peak;
    int in_peak;
    int phasor_i;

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
            // Calculate phasor location in array
            phasor_i = 2 * in_tau_peak * echo_len;

            multiply_acc_phasors(in, echo, echo_len, acc_phasors, phasor_i, dec_rx_inds, drg);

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
                array_acc_multiply(echo, echo_len, acc_phasors, phasor_i, dec_opt_signal);

                doppler_frequencies[ind] = dtft_solve(
                    dec_opt_signal,
                    full_times,
                    echo_len,
                    fft_frequencies[v_ind_m],
                    fft_frequencies[v_ind_p],
                    &mf_response[ind],
                    &phases[ind]
                );
            } else {
                // Evaluate phase
            }

            // Calculate correlation
            double tx_energy = compute_signal_energy(tx, tx_len, sub_res_len, sri, NULL);
            double rx_energy = compute_signal_energy(rx, tx_len, 1, rgs[ri], il1_rx_window);
            correlation[ind] = compute_correlation(
                decoded_signal, full_times, tx_len, doppler_frequencies[ind], tx_energy * rx_energy
            );
        }
    }
    free(ft2);
    fftwf_free(decoded_signal);
    fftwf_free(in);
    fftwf_free(out);
    fftwf_free(in_tau);
    fftwf_free(out_tau);
    fftwf_free(echo);
    fftwf_free(dec_opt_signal);
    fftwf_destroy_plan(p);
    fftwf_destroy_plan(p_tau);
    return 0;  // Success
}
