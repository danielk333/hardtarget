#include "fftw_utils.h"

#include <fftw3.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
// complex arrays are indexed as tx[2*index] = real part, tx[2*index+1] = imaginary part

void compute_decoded_signal(
    fftwf_complex* decoded_signal,
    const float* tx,
    int tx_len,
    const float* rx,
    int sub_res,
    int sub_res_len,
    int rg,
    const int* rx_window
) {
    /*
        Computes the decoded signal
    */

    for (int ti = 0; ti < tx_len; ti++) {
        int tx_real_i = 2 * (ti * sub_res_len + sub_res);
        int tx_imag_i = tx_real_i + 1;

        int rx_i = 2 * (rx_window[ti] + rg);

        float tx_re = tx[tx_real_i];
        float tx_im = tx[tx_imag_i];
        float rx_re = rx[rx_i];
        float rx_im = rx[rx_i + 1];

        // rx * conj(tx)
        decoded_signal[ti][0] = tx_re * rx_re + tx_im * rx_im;
        decoded_signal[ti][1] = tx_re * rx_im - tx_im * rx_re;
    }
}

void decimate_echo_signal(
    fftwf_complex* echo,
    int echo_len,
    const fftwf_complex* decoded_signal,
    int tx_len,
    int decimation
) {
    double echo_re[echo_len];
    double echo_im[echo_len];

    memset(echo_re, 0, (size_t)echo_len * sizeof(double));
    memset(echo_im, 0, (size_t)echo_len * sizeof(double));

    for (int ti = 0; ti < tx_len; ti++) {
        int tidx = ti / decimation;
        echo_re[tidx] += (double)decoded_signal[ti][0];
        echo_im[tidx] += (double)decoded_signal[ti][1];
    }

    for (int i = 0; i < echo_len; i++) {
        echo[i][0] = (float)echo_re[i];
        echo[i][1] = (float)echo_im[i];
    }
}

void compute_echo_signal(
    fftwf_complex* echo,
    int echo_len,
    float* tx,
    int tx_len,
    float* rx,
    int rx_len,
    int sub_res,
    int sub_res_len,
    int decimation,
    int rg,
    int* rx_window
) {
    /*
        Computes the decoded signal and then sums right away
    */

    // Temporary double-precision accumulators.
    double echo_re[echo_len];
    double echo_im[echo_len];

    memset(echo_re, 0, (size_t)echo_len * sizeof(double));
    memset(echo_im, 0, (size_t)echo_len * sizeof(double));

    for (int ti = 0; ti < tx_len; ti++) {
        int tidx = ti / decimation;

        int tx_real_i = 2 * (ti * sub_res_len + sub_res);
        int tx_imag_i = tx_real_i + 1;

        int rx_i = 2 * (rx_window[ti] + rg);

        float tx_re = tx[tx_real_i];
        float tx_im = tx[tx_imag_i];
        float rx_re = rx[rx_i];
        float rx_im = rx[rx_i + 1];

        float p1 = tx_re * rx_re;
        float p2 = tx_im * rx_im;

        // rx * conj(tx)
        float product_re = tx_re * rx_re + tx_im * rx_im;
        float product_im = tx_re * rx_im - tx_im * rx_re;

        // Accumulate in float64 to not accumulate any errors.
        echo_re[tidx] += (double)product_re;
        echo_im[tidx] += (double)product_im;
    }

    // Convert to float32 only once, after all accumulation.
    for (int i = 0; i < echo_len; i++) {
        echo[i][0] = (float)echo_re[i];
        echo[i][1] = (float)echo_im[i];
    }
}

double compute_echo_power(fftwf_complex* echo, int echo_len) {
    double sum_re = 0.0;
    double sum_im = 0.0;

    for (int i = 0; i < echo_len; i++) {
        sum_re += (double)echo[i][0];
        sum_im += (double)echo[i][1];
    }

    return sum_re * sum_re + sum_im * sum_im;
}

void multiply_acc_phasors(
    fftwf_complex* in,
    fftwf_complex* echo,
    int echo_len,
    const fftwf_complex* acc_phasors,
    int phasor_index,
    int* dec_rx_inds,
    int drg
) {
    const fftwf_complex* phasors = acc_phasors + phasor_index;

    for (int i = 0; i < echo_len; i++) {
        const float er = echo[i][0];
        const float ei = echo[i][1];
        const float pr = phasors[i][0];
        const float pi = phasors[i][1];

        const int out = dec_rx_inds[i] + drg;

        in[out][0] = er * pr - ei * pi;
        in[out][1] = er * pi + ei * pr;
    }
}

void array_acc_multiply(fftwf_complex* arr1, int arr_len, float* acc_phasors, int phasor_index, fftwf_complex* out) {
    for (int tidx = 0; tidx < arr_len; tidx++) {
        float rep = acc_phasors[phasor_index + 2 * tidx];
        float imp = acc_phasors[phasor_index + 2 * tidx + 1];

        out[tidx][0] = arr1[tidx][0] * rep - arr1[tidx][1] * imp;

        out[tidx][1] = arr1[tidx][0] * imp + arr1[tidx][1] * rep;
    }
}

void compute_phase_difference(
    fftwf_complex* in,
    int dec_signal_len,
    fftwf_complex* in_tau,
    int dec_tau_samp,
    fftwf_complex* echo,
    int echo_len,
    int* dec_rx_inds,
    int drg
) {
    for (int tidx = 0; tidx < echo_len; tidx++) {
        int out_index = dec_rx_inds[tidx] + drg;

        in[out_index][0] = echo[tidx][0];
        in[out_index][1] = echo[tidx][1];
    }

    for (int ti = 0; ti < dec_tau_samp; ti++) {
        int ti_inv = dec_tau_samp + ti;

        in_tau[ti][0] = in[ti_inv][0] * in[ti][0] + in[ti_inv][1] * in[ti][1];
        in_tau[ti][1] = -in[ti_inv][0] * in[ti][1] + in[ti_inv][1] * in[ti][0];
    }
}

int find_fftwf_peak(fftwf_complex* arr, int len) {
    int index = 0;
    float abs_val;
    float max_val = 0;
    for (int i = 0; i < len; i++) {
        abs_val = arr[i][0] * arr[i][0] + arr[i][1] * arr[i][1];
        if (abs_val > max_val) {
            max_val = abs_val;
            index = i;
        }
    }
    return index;
}

void fft_shift_1d(fftwf_complex* data, int len) {
    // Determine the split point
    int mid = (len + 1) / 2;
    fftwf_complex* tmp = (fftwf_complex*)malloc((size_t)len * sizeof(fftwf_complex));

    memcpy(tmp, data + mid, (size_t)(len - mid) * sizeof(fftwf_complex));
    memcpy(tmp + (len - mid), data, (size_t)mid * sizeof(fftwf_complex));

    memcpy(data, tmp, (size_t)len * sizeof(fftwf_complex));

    free(tmp);
}

double calc_median_float(float* scratch, int n) {
    if (n <= 0) return 0.0;

    int k = n / 2;
    int l = 0;
    int m = n - 1;

    while (l < m) {
        float x = scratch[k];
        int i = l;
        int j = m;

        do {
            while (scratch[i] < x) i++;
            while (x < scratch[j]) j--;

            if (i <= j) {
                float a = scratch[i];
                scratch[i] = scratch[j];
                scratch[j] = a;
                i++;
                j--;
            }
        } while (i <= j);

        if (j < k) l = i;
        if (k < i) m = j;
    }

    return (double)scratch[k];
}

double calc_median_wirth(fftwf_complex* ft, int n, float* scratch) {
    if (n <= 0) return 0.0;

    // Caclulate magnitudes
    for (int i = 0; i < n; i++) {
        float r = ft[i][0];
        float im = ft[i][1];
        scratch[i] = (r * r) + (im * im);
    }

    return calc_median_float(scratch, n);
}

double
estimate_noise_floor(fftwf_complex* ft, int n, int peak_index, float peak_threshold, int guard_cells, float* scratch) {
    float real = ft[peak_index][0];
    float imag = ft[peak_index][1];
    float peak_power = real * real + imag * imag;

    // Threshold for peak ends
    float threshold = peak_power * 0.5f;

    int left = peak_index;
    while (left > 0) {
        float r = ft[left - 1][0];
        float im = ft[left - 1][1];

        if (r * r + im * im < threshold) break;
        left--;
    }

    int right = peak_index;
    while (right < n - 1) {
        float r = ft[right + 1][0];
        float im = ft[right + 1][1];

        if (r * r + im * im < threshold) break;
        right++;
    }

    left = (left > guard_cells) ? left - guard_cells : 0;
    right = (right + guard_cells < n) ? right + guard_cells : n - 1;

    // Collect remaining samples
    int count = 0;

    for (int i = 0; i < left; i++) {
        float r = ft[i][0];
        float im = ft[i][1];
        scratch[count++] = r * r + im * im;
    }

    for (int i = right + 1; i < n; i++) {
        float r = ft[i][0];
        float im = ft[i][1];
        scratch[count++] = r * r + im * im;
    }

    if (count < 10) {
        return calc_median_wirth(ft, n, scratch);
    }

    double noise = calc_median_float(scratch, count);

    // If peak is not significant, use original spectrum
    if (peak_power < peak_threshold * noise) {
        return calc_median_wirth(ft, n, scratch);
    }

    return noise;
}

void compensate_doppler_drift(
    fftwf_complex* out,
    const fftwf_complex* in,
    const double* t,
    float acceleration,
    float wavelength,
    int length
) {
    double phase_factor = -M_PI * acceleration / (double)wavelength;

    for (int i = 0; i < length; i++) {
        double phase = phase_factor * (t[i] * t[i]);

        // Euler: e^(i * phase) = cos(phase) + i * sin(phase)
        float c = (float)cos(phase);
        float s = (float)sin(phase);

        float re = in[i][0];
        float im = in[i][1];

        out[i][0] = re * c - im * s;
        out[i][1] = re * s + im * c;
    }
}

double compute_signal_energy(float* signal, int length, int stride, int offset, const int* indices) {
    double sum = 0.0;

    for (int i = 0; i < length; i++) {
        int elem_idx = (indices != NULL) ? (indices[i] + offset) : (i * stride + offset);
        int real_i = 2 * elem_idx;
        int imag_i = real_i + 1;

        double re = (double)signal[real_i];
        double im = (double)signal[imag_i];

        sum += re * re + im * im;
    }

    return sum;
}

float compute_correlation(
    const fftwf_complex* signal,
    const double* t,
    int length,
    double doppler_freq,
    double energy_product
) {
    if (energy_product <= 0.0) {
        return 0.0f;
    }

    const float* sig = (const float*)signal;

    double phase_factor = -2.0 * M_PI * doppler_freq;
    double sum_re = 0.0;
    double sum_im = 0.0;

    for (int i = 0; i < length; i++) {
        double phase = phase_factor * t[i];

        double c = cos(phase);
        double s = sin(phase);

        double re = (double)sig[2 * i];
        double im = (double)sig[2 * i + 1];

        sum_re += re * c - im * s;
        sum_im += re * s + im * c;
    }

    double magnitude = hypot(sum_re, sum_im);
    return (float)(magnitude / sqrt(energy_product));
}

float compute_phase(const fftwf_complex* signal, const double* t, int length, double doppler_freq) {
    const float* sig = (const float*)signal;

    double phase_factor = -2.0 * M_PI * doppler_freq;
    double sum_re = 0.0;
    double sum_im = 0.0;

    for (int i = 0; i < length; i++) {
        double phase = phase_factor * t[i];

        double c = cos(phase);
        double s = sin(phase);

        double re = (double)sig[2 * i];
        double im = (double)sig[2 * i + 1];

        sum_re += re * c - im * s;
        sum_im += re * s + im * c;
    }

    return (float)atan2(sum_im, sum_re);
}

void compute_acceleration_phasor(
    fftwf_complex* phasor,
    const double* times,
    double acceleration,
    int length,
    float wavelength,
    int frequency_decimation
) {
    double phase_factor = -M_PI * acceleration / (double)wavelength;

    for (int i = 0; i < length; i++) {
        double block_time = 0.0;

        for (int j = 0; j < frequency_decimation; j++) {
            block_time += times[i * frequency_decimation + j];
        }

        block_time /= (double)frequency_decimation;

        double phase = phase_factor * block_time * block_time;

        phasor[i][0] = (float)cos(phase);
        phasor[i][1] = (float)sin(phase);
    }
}

void compute_acceleration_phasors(
    fftwf_complex* phasors,
    const double* times,
    const double* accelerations,
    int n_accs,
    int length,
    float wavelength,
    int frequency_decimation
) {
    for (int ai = 0; ai < n_accs; ai++) {
        compute_acceleration_phasor(
            phasors + ai * length, times, accelerations[ai], length, wavelength, frequency_decimation
        );
    }
}
