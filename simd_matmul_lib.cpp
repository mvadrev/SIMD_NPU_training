/*
 * simd_matmul_lib.cpp
 *
 * Standalone C-API shared library exposing our AVX2+FMA matrix multiply.
 * TensorFlow (or any caller) links against this via ctypes / dlopen.
 *
 * Compile (Windows, GCC):
 *   g++ -O2 -std=c++17 -mavx2 -mfma -shared -fPIC
 *       -o simd_matmul.dll simd_matmul_lib.cpp
 */

#include <immintrin.h>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {

// ── float32 path  (AVX2: 8 floats per __m256) ─────────────

void simd_matmul_f32(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, n * n * sizeof(float));
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            __m256 a_ik = _mm256_set1_ps(A[i * n + k]);
            int j = 0;
            for (; j <= n - 8; j += 8) {
                __m256 b = _mm256_loadu_ps(B + k * n + j);
                __m256 c = _mm256_loadu_ps(C + i * n + j);
                c = _mm256_fmadd_ps(a_ik, b, c);
                _mm256_storeu_ps(C + i * n + j, c);
            }
            for (; j < n; j++)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
        }
    }
}

void simd_matmul_threaded_f32(const float* A, const float* B, float* C, int n) {
    std::memset(C, 0, n * n * sizeof(float));
    const int nt = (int)std::thread::hardware_concurrency();
    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            for (int k = 0; k < n; k++) {
                __m256 a_ik = _mm256_set1_ps(A[i * n + k]);
                int j = 0;
                for (; j <= n - 8; j += 8) {
                    __m256 b = _mm256_loadu_ps(B + k * n + j);
                    __m256 c = _mm256_loadu_ps(C + i * n + j);
                    c = _mm256_fmadd_ps(a_ik, b, c);
                    _mm256_storeu_ps(C + i * n + j, c);
                }
                for (; j < n; j++)
                    C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    };
    std::vector<std::thread> threads;
    int rpt = (n + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        int s = t * rpt, e = (s + rpt < n) ? s + rpt : n;
        if (s < n) threads.emplace_back(worker, s, e);
    }
    for (auto& t : threads) t.join();
}

// ── float64 path  (AVX2: 4 doubles per __m256d) ───────────

/*
 * simd_matmul(A, B, C, n)
 *   C = A @ B   where all three are row-major flat double[n*n] arrays.
 *   Uses AVX2 + FMA: 4 doubles per instruction.
 */
void simd_matmul(const double* A, const double* B, double* C, int n) {
    std::memset(C, 0, n * n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            __m256d a_ik = _mm256_set1_pd(A[i * n + k]);
            int j = 0;
            for (; j <= n - 4; j += 4) {
                __m256d b = _mm256_loadu_pd(B + k * n + j);
                __m256d c = _mm256_loadu_pd(C + i * n + j);
                c = _mm256_fmadd_pd(a_ik, b, c);
                _mm256_storeu_pd(C + i * n + j, c);
            }
            for (; j < n; j++)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
        }
    }
}

/*
 * simd_matmul_threaded(A, B, C, n)
 *   Same as above but splits the i-dimension across hardware threads.
 *   Worthwhile for large n (>= ~256).
 */
void simd_matmul_threaded(const double* A, const double* B, double* C, int n) {
    std::memset(C, 0, n * n * sizeof(double));
    const int nt = (int)std::thread::hardware_concurrency();

    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; i++) {
            for (int k = 0; k < n; k++) {
                __m256d a_ik = _mm256_set1_pd(A[i * n + k]);
                int j = 0;
                for (; j <= n - 4; j += 4) {
                    __m256d b = _mm256_loadu_pd(B + k * n + j);
                    __m256d c = _mm256_loadu_pd(C + i * n + j);
                    c = _mm256_fmadd_pd(a_ik, b, c);
                    _mm256_storeu_pd(C + i * n + j, c);
                }
                for (; j < n; j++)
                    C[i * n + j] += A[i * n + k] * B[k * n + j];
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nt);
    int rpt = (n + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        int s = t * rpt, e = (s + rpt < n) ? s + rpt : n;
        if (s < n) threads.emplace_back(worker, s, e);
    }
    for (auto& t : threads) t.join();
}

} // extern "C"
