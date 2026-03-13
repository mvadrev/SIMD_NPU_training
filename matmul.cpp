/*
 * matmul.cpp  —  five implementations of N×N matrix multiply
 *
 *  1. Naive            O(n^3) scalar triple loop
 *  2. Systolic         serial diagonal-skew simulation
 *  3. SIMD             AVX2 + FMA, 4 doubles per instruction, flat row-major
 *  4. SIMD + Threads   row-parallel: hardware_concurrency threads, each owns
 *                      a contiguous slice of rows → no synchronisation needed
 *  5. Systolic+Threads one thread per PE (shown for completeness, slow at n=100)
 *
 * Compile:
 *   g++ -O2 -std=c++20 -mavx2 -mfma -o matmul matmul.cpp
 */

#include <barrier>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <immintrin.h>     // AVX2 / FMA intrinsics
#include <iostream>
#include <random>
#include <thread>
#include <vector>

constexpr int N = 100;

// ──────────────────────────────────────────────────────────
// Data types
//   Matrix  — vector-of-vectors, used by naive / systolic
//   Flat    — aligned 1-D array,  used by SIMD variants
// ──────────────────────────────────────────────────────────

using Matrix = std::vector<std::vector<double>>;

struct Flat {
    int n;
    std::vector<double> data;  // row-major, 32-byte aligned via vector + padding

    explicit Flat(int n_) : n(n_), data(n_ * n_, 0.0) {}
    double& operator()(int i, int j)       { return data[i * n + j]; }
    double  operator()(int i, int j) const { return data[i * n + j]; }
    double* row(int i) { return data.data() + i * n; }
    const double* row(int i) const { return data.data() + i * n; }
};

// ──────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────

Matrix make_matrix(int n, std::mt19937& rng) {
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    Matrix m(n, std::vector<double>(n));
    for (auto& row : m)
        for (auto& v : row)
            v = dist(rng);
    return m;
}

Flat to_flat(const Matrix& M, int n) {
    Flat f(n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            f(i, j) = M[i][j];
    return f;
}

bool matrices_close(const Matrix& C1, const Matrix& C2, double tol = 1e-6) {
    for (int i = 0; i < (int)C1.size(); i++)
        for (int j = 0; j < (int)C1[0].size(); j++)
            if (std::abs(C1[i][j] - C2[i][j]) > tol)
                return false;
    return true;
}

bool flat_close(const Flat& F, const Matrix& M, double tol = 1e-6) {
    int n = F.n;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (std::abs(F(i, j) - M[i][j]) > tol)
                return false;
    return true;
}

// ──────────────────────────────────────────────────────────
// 1. Naive  O(n^3)  scalar
// ──────────────────────────────────────────────────────────

Matrix matmul_naive(const Matrix& A, const Matrix& B, int n) {
    Matrix C(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

// ──────────────────────────────────────────────────────────
// 2. Systolic  serial
// ──────────────────────────────────────────────────────────

Matrix matmul_systolic(const Matrix& A, const Matrix& B, int n) {
    Matrix C(n, std::vector<double>(n, 0.0));
    for (int t = 0; t < 3 * n - 2; t++)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                int k = t - i - j;
                if (k >= 0 && k < n)
                    C[i][j] += A[i][k] * B[k][j];
            }
    return C;
}

// ──────────────────────────────────────────────────────────
// 3. SIMD  (AVX2 + FMA)
//
//  Layout: flat row-major doubles.
//  Inner j-loop vectorised: 4 doubles per __m256d register.
//    C[i][j:j+4] += A[i][k] * B[k][j:j+4]
//  _mm256_fmadd_pd fuses the multiply-add into a single instruction.
//  Remainder (n % 4) handled with scalar fallback.
// ──────────────────────────────────────────────────────────

Flat matmul_simd(const Flat& A, const Flat& B, int n) {
    Flat C(n);   // zero-initialised

    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            __m256d a_ik = _mm256_set1_pd(A(i, k));   // broadcast A[i][k]

            int j = 0;
            for (; j <= n - 4; j += 4) {
                __m256d b = _mm256_loadu_pd(B.row(k) + j);
                __m256d c = _mm256_loadu_pd(C.row(i) + j);
                c = _mm256_fmadd_pd(a_ik, b, c);       // c += a * b
                _mm256_storeu_pd(C.row(i) + j, c);
            }
            for (; j < n; j++)                          // scalar remainder
                C(i, j) += A(i, k) * B(k, j);
        }
    }
    return C;
}

// ──────────────────────────────────────────────────────────
// 4. SIMD + Threads
//
//  Split the i (row) dimension across hardware threads.
//  Each thread owns a contiguous block of rows of C and
//  reads all of A and B — NO shared writes, NO barriers.
//  This is embarrassingly parallel: near-linear scaling.
// ──────────────────────────────────────────────────────────

Flat matmul_simd_threaded(const Flat& A, const Flat& B, int n) {
    Flat C(n);
    const int num_threads = (int)std::thread::hardware_concurrency();

    auto worker = [&](int i_start, int i_end) {
        for (int i = i_start; i < i_end; i++) {
            for (int k = 0; k < n; k++) {
                __m256d a_ik = _mm256_set1_pd(A(i, k));
                int j = 0;
                for (; j <= n - 4; j += 4) {
                    __m256d b = _mm256_loadu_pd(B.row(k) + j);
                    __m256d c = _mm256_loadu_pd(C.row(i) + j);
                    c = _mm256_fmadd_pd(a_ik, b, c);
                    _mm256_storeu_pd(C.row(i) + j, c);
                }
                for (; j < n; j++)
                    C(i, j) += A(i, k) * B(k, j);
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    int rows_per = (n + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; t++) {
        int s = t * rows_per;
        int e = std::min(s + rows_per, n);
        if (s < n)
            threads.emplace_back(worker, s, e);
    }
    for (auto& t : threads) t.join();
    return C;
}

// ──────────────────────────────────────────────────────────
// 5. Systolic + Threads  (one thread per PE)
//    Included for comparison — very slow at n=100 due to
//    10 000 thread launches + 596 barrier syncs per run.
// ──────────────────────────────────────────────────────────

Matrix matmul_systolic_threaded(const Matrix& A, const Matrix& B, int n) {
    const int T = 3 * n - 2;
    std::vector<Matrix> a_buf(2, Matrix(n, std::vector<double>(n, 0.0)));
    std::vector<Matrix> b_buf(2, Matrix(n, std::vector<double>(n, 0.0)));
    int cur = 0;
    Matrix C(n, std::vector<double>(n, 0.0));

    std::barrier<> barrier1(n * n + 1);
    std::barrier<> barrier2(n * n + 1);

    for (int i = 0; i < n; i++) { int k=-i; a_buf[0][i][0]=(k>=0&&k<n)?A[i][k]:0.0; }
    for (int j = 0; j < n; j++) { int k=-j; b_buf[0][0][j]=(k>=0&&k<n)?B[k][j]:0.0; }

    auto pe_worker = [&](int i, int j) {
        double acc = 0.0;
        for (int cycle = 0; cycle < T; cycle++) {
            int c=cur, nxt=1-c;
            double av=a_buf[c][i][j], bv=b_buf[c][i][j];
            acc += av * bv;
            if (j+1<n) a_buf[nxt][i][j+1]=av;
            if (i+1<n) b_buf[nxt][i+1][j]=bv;
            barrier1.arrive_and_wait();
            barrier2.arrive_and_wait();
        }
        C[i][j] = acc;
    };

    std::vector<std::thread> threads;
    threads.reserve(n * n);
    for (int i=0;i<n;i++) for (int j=0;j<n;j++) threads.emplace_back(pe_worker,i,j);

    for (int tc=0; tc<T; tc++) {
        barrier1.arrive_and_wait();
        int nxt=1-cur, tn=tc+1;
        for (int i=0;i<n;i++) { int k=tn-i; a_buf[nxt][i][0]=(k>=0&&k<n)?A[i][k]:0.0; }
        for (int j=0;j<n;j++) { int k=tn-j; b_buf[nxt][0][j]=(k>=0&&k<n)?B[k][j]:0.0; }
        cur=nxt;
        barrier2.arrive_and_wait();
    }
    for (auto& t : threads) t.join();
    return C;
}

// ──────────────────────────────────────────────────────────
// Benchmark driver
// ──────────────────────────────────────────────────────────

template <typename Fn>
double time_ms(Fn fn, int repeats) {
    fn();  // warm-up
    double total = 0.0;
    for (int r = 0; r < repeats; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        total += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return total / repeats;
}

int main() {
    constexpr int REPEATS = 20;
    int n = N;

    std::mt19937 rng(42);
    auto A  = make_matrix(n, rng);
    auto B  = make_matrix(n, rng);
    auto Af = to_flat(A, n);
    auto Bf = to_flat(B, n);

    // Correctness
    auto C_naive   = matmul_naive(A, B, n);
    auto C_sys     = matmul_systolic(A, B, n);
    auto C_simd    = matmul_simd(Af, Bf, n);
    auto C_simd_th = matmul_simd_threaded(Af, Bf, n);

    int hw = (int)std::thread::hardware_concurrency();
    std::cout << "\n" << std::string(62, '=') << "\n";
    std::cout << "  C++ Matrix Multiply Benchmark  ("
              << n << "x" << n << ",  " << REPEATS << " runs)\n";
    std::cout << std::string(62, '=') << "\n";
    std::cout << "  Naive vs Systolic        : " << (matrices_close(C_naive, C_sys)    ? "PASS":"FAIL") << "\n";
    std::cout << "  Naive vs SIMD            : " << (flat_close(C_simd,    C_naive)    ? "PASS":"FAIL") << "\n";
    std::cout << "  Naive vs SIMD+Threads    : " << (flat_close(C_simd_th, C_naive)    ? "PASS":"FAIL") << "\n\n";

    double t_naive = time_ms([&]{ matmul_naive(A,B,n); },             REPEATS);
    double t_sys   = time_ms([&]{ matmul_systolic(A,B,n); },          REPEATS);
    double t_simd  = time_ms([&]{ matmul_simd(Af,Bf,n); },            REPEATS);
    double t_st    = time_ms([&]{ matmul_simd_threaded(Af,Bf,n); },   REPEATS);

    // Systolic+Threads is too slow at n=100 for 20 repeats; do 1 timed run
    double t_sth;
    { auto t0=std::chrono::high_resolution_clock::now();
      matmul_systolic_threaded(A,B,n);
      auto t1=std::chrono::high_resolution_clock::now();
      t_sth = std::chrono::duration<double,std::milli>(t1-t0).count(); }

    std::cout << std::fixed << std::setprecision(4);
    auto row = [&](const char* label, double ms, double ref) {
        std::cout << "  " << std::left << std::setw(26) << label
                  << std::right << std::setw(9) << ms << " ms   "
                  << std::setprecision(2) << std::setw(7) << ms/ref << "x vs naive\n"
                  << std::setprecision(4);
    };

    row("Naive (scalar)",        t_naive, t_naive);
    row("Systolic (serial)",     t_sys,   t_naive);
    row("SIMD (AVX2+FMA)",       t_simd,  t_naive);
    row("SIMD + Threads",        t_st,    t_naive);
    row("Systolic + Threads*",   t_sth,   t_naive);

    std::cout << "\n  * Systolic+Threads: 1 run only (too slow for 20)\n";
    std::cout << "  AVX2 width  : 4 doubles per instruction\n";
    std::cout << "  HW threads  : " << hw << " logical cores\n";
    std::cout << std::string(62, '=') << "\n\n";
    return 0;
}
