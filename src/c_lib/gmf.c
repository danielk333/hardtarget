#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mf.h"
#include "optimize/solvers.h"
#include "utils/fftw_utils.h"

/*
  Range-Velocity-Acceleration matched filter
  The commented numbers are the argument numbers, useful for debugging the ctypes interface.
 */

int fgmf(
    float* tx,                    // 1
    int tx_len,                   // 2
    float* rx,                    // 3
    int rx_len,                   // 4
    int sub_res_len,              // 5
    float* acc_phasors,           // 6
    int n_accs,                   // 7
    double* accelerations,        // 8
    int* rgs,                     // 9
    int n_rg,                     // 10
    int frequency_decimation,     // 11
    int decimation,               // 12
    double* mf_response,          // 13
    double* noise_estimate,       // 14
    double* doppler_frequencies,  // 15
    double* range_accelerations,  // 16
    double* phases,               // 17
    int* rx_window,               // 18
    int* dec_rx_inds,             // 19
    int dec_signal_len,           // 20
    double* fft_frequencies,      // 21
    int fft_frequencies_len,      // 22
    float sample_rate,            // 23
    int refine_acceleration,      // 24
    int refine_doppler            // 25
) {
    fftwf_complex* echo;
    fftwf_complex* dec_signal;
    fftwf_complex* ft;
    fftwf_complex* best_ft;
    fftwf_complex* dec_opt_signal;
    fftwf_plan p;
    int echo_len;
    float* ft2 = (float*)malloc(sizeof(float) * dec_signal_len);

    echo_len = (int)(tx_len / frequency_decimation);
    echo = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    dec_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    ft = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    best_ft = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    dec_opt_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    p = fftwf_plan_dft_1d(dec_signal_len, dec_signal, ft, FFTW_FORWARD, FFT_PLAN_ID);

    // for each range gate
    for (int ri = 0; ri < n_rg; ri++) {
        int drg = rgs[ri] / frequency_decimation;
        // For each sub resolution
        for (int sri = 0; sri < sub_res_len; sri++) {
            int ind = sri + ri * sub_res_len;

            // Reset dec_signal
            memset(dec_signal, 0, sizeof(*dec_signal) * dec_signal_len);

            compute_echo_signal(
                echo, echo_len, tx, tx_len, rx, rx_len, sri, sub_res_len, frequency_decimation, rgs[ri], rx_window
            );

            // for all accelerations
            // add range gate dependent accelerations
            int v_ind = -1;
            int a_ind = -1;
            float best_real = 0.0f;
            float best_imag = 0.0f;
            for (int ai = 0; ai < n_accs; ai++) {
                int phasor_i = 2 * ai * echo_len;

                multiply_acc_phasors(dec_signal, echo, echo_len, acc_phasors, phasor_i, dec_rx_inds, drg);

                // execute fft in and store result in out
                fftwf_execute(p);
                // Shift ft
                fft_shift_1d(ft, dec_signal_len);

                float acc_best_pwr = 0.0f;
                int acc_best_ind = 0;
                float acc_best_real = 0.0f;
                float acc_best_imag = 0.0f;

                for (int ti = 0; ti < dec_signal_len; ti++) {
                    float real = crealf(ft[ti]);
                    float imag = cimagf(ft[ti]);
                    float pwr = (real * real) + (imag * imag);
                    if (pwr > acc_best_pwr) {
                        acc_best_pwr = pwr;
                        acc_best_ind = ti;
                        acc_best_real = real;
                        acc_best_imag = imag;
                    }
                }

                // This is to not memcpy too many times
                if (acc_best_pwr > mf_response[ind]) {
                    mf_response[ind] = acc_best_pwr;
                    v_ind = acc_best_ind;
                    a_ind = ai;
                    best_real = acc_best_real;
                    best_imag = acc_best_imag;
                    memcpy(best_ft, ft, sizeof(fftwf_complex) * dec_signal_len);
                }
            }

            noise_estimate[ind] = estimate_noise_floor(best_ft, dec_signal_len, v_ind, 5, 3, ft2);

            // Store best results
            doppler_frequencies[ind] = fft_frequencies[v_ind];
            range_accelerations[ind] = accelerations[a_ind];
            phases[ind] = atan2f(best_imag, best_real);

            int v_ind_p = v_ind;
            if (v_ind < fft_frequencies_len - 1) {
                v_ind_p += 1;
            }
            int v_ind_m = v_ind;
            if (v_ind > 0) {
                v_ind_m -= 1;
            }

            if (refine_acceleration) {
                // do stuff
            } else if (refine_doppler) {
                double pwr = 0;

                array_acc_multiply(echo, echo_len, acc_phasors, 2 * a_ind * echo_len, dec_opt_signal);

                doppler_frequencies[ind] = dtft_solve(
                    dec_opt_signal,
                    echo_len,
                    sample_rate / (frequency_decimation * decimation),
                    fft_frequencies[v_ind_m],
                    fft_frequencies[v_ind_p],
                    &pwr,
                    &phases[ind]
                );
            }
        }
    }
    free(ft2);
    fftwf_free(dec_signal);
    fftwf_free(dec_opt_signal);
    fftwf_free(ft);
    fftwf_free(best_ft);
    fftwf_free(echo);
    fftwf_destroy_plan(p);
    return 0;  // Success
}
