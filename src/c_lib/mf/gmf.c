#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../optimize/solvers.h"
#include "../utils/fftw_utils.h"
#include "mf.h"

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
    double* accelerations,        // 6
    int n_accs,                   // 7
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
    double* fft_frequencies,      // 22
    int fft_frequencies_len,      // 23
    float sample_rate,            // 24
    int refine_acceleration,      // 25
    int refine_doppler            // 26
) {
    fftwf_complex* echo;
    fftwf_complex* dec_signal;
    fftwf_complex* ft;
    fftwf_complex* best_ft;
    fftwf_complex* decoded_signal;
    fftwf_complex* acceleration_phasors;

    fftwf_plan p;
    int echo_len;
    float* ft2 = (float*)malloc(sizeof(float) * dec_signal_len);
    double* full_times = (double*)malloc((size_t)tx_len * sizeof(double));
    double full_sample_rate = (double)sample_rate / (double)decimation;

    echo_len = (int)(tx_len / frequency_decimation);
    echo = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * echo_len);
    dec_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    ft = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    best_ft = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * dec_signal_len);
    decoded_signal = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * tx_len);
    acceleration_phasors = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * n_accs * echo_len);
    p = fftwf_plan_dft_1d(dec_signal_len, dec_signal, ft, FFTW_FORWARD, FFT_PLAN_ID);

    // for each range gate
    for (int ri = 0; ri < n_rg; ri++) {
        int drg = rgs[ri] / frequency_decimation;

        // Calculate full times
        for (int ti = 0; ti < tx_len; ti++) {
            int full_index = il0_rx_window[ti] + rgs[ri];
            full_times[ti] = (double)full_index / full_sample_rate;
        }

        // Calculate acceleration phasors
        compute_acceleration_phasors(
            acceleration_phasors, full_times, accelerations, n_accs, echo_len, wavelength, frequency_decimation
        );

        // For each sub resolution
        for (int sri = 0; sri < sub_res_len; sri++) {
            int ind = sri + ri * sub_res_len;

            // Reset dec_signal
            memset(dec_signal, 0, sizeof(*dec_signal) * dec_signal_len);

            // Calculate decoded signal
            compute_decoded_signal(decoded_signal, tx, tx_len, rx, sri, sub_res_len, rgs[ri], il1_rx_window);
            // Calculate echo
            decimate_echo_signal(echo, echo_len, decoded_signal, tx_len, frequency_decimation);

            // for all accelerations
            // add range gate dependent accelerations
            int v_ind = -1;
            int a_ind = -1;
            float best_real = 0.0f;
            float best_imag = 0.0f;
            for (int ai = 0; ai < n_accs; ai++) {
                int phasor_i = ai * echo_len;

                // acc_phasor * echo
                multiply_acc_phasors(dec_signal, echo, echo_len, acceleration_phasors, phasor_i, dec_rx_inds, drg);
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

            // Store best results
            doppler_frequencies[ind] = fft_frequencies[v_ind];
            range_accelerations[ind] = accelerations[a_ind];
            phases[ind] = atan2f(best_imag, best_real);

            // Full decoded signal
            compensate_doppler_drift(
                decoded_signal, decoded_signal, full_times, range_accelerations[ind], wavelength, tx_len
            );

            // Doppler brackets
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
                doppler_frequencies[ind] = dtft_solve(
                    decoded_signal,
                    full_times,
                    tx_len,
                    fft_frequencies[v_ind_m],
                    fft_frequencies[v_ind_p],
                    &mf_response[ind],
                    &phases[ind]
                );
            }
            /* else {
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
             */

            double complex sum = dtft_fractor_sum(doppler_frequencies[ind], decoded_signal, full_times, tx_len);

            double real = creal(sum);
            double imag = cimag(sum);
            double magnitude = hypot(real, imag);

            if (!refine_doppler && !refine_acceleration) {
                mf_response[ind] = magnitude * magnitude;
                phases[ind] = atan2(imag, real);
            }

            double tx_energy = compute_signal_energy(tx, tx_len, sub_res_len, sri, NULL);
            double rx_energy = compute_signal_energy(rx, tx_len, 1, rgs[ri], il1_rx_window);
            if (tx_energy > 0.0 && rx_energy > 0.0) {
                correlation[ind] = magnitude / sqrt(tx_energy * rx_energy);
            }
        }
    }

    free(ft2);
    free(full_times);
    fftwf_free(dec_signal);
    fftwf_free(decoded_signal);
    fftwf_free(ft);
    fftwf_free(acceleration_phasors);
    fftwf_free(best_ft);
    fftwf_free(echo);
    fftwf_destroy_plan(p);
    return 0;  // Success
}
