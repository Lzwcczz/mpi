#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>

/* ========== 平台检测与 SIMD 头文件 ========== */
#if defined(__x86_64__) || defined(_M_X64)
  #define PLATFORM_X86
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define PLATFORM_ARM
  #include <arm_neon.h>
#endif

using namespace std;

/* ========== 工具函数 ========== */

/* 计算当前进程负责的行范围 [r1, r2]（闭区间） */
void get_range(int n, int numprocs, int myid, int& r1, int& r2) {
    int base = n / numprocs;
    int rem  = n % numprocs;
    if (myid < rem) {
        r1 = myid * (base + 1);
        r2 = r1 + base;
    } else {
        r1 = rem * (base + 1) + (myid - rem) * base;
        r2 = r1 + base - 1;
    }
    if (base == 0 && myid >= rem) {
        r1 = n;
        r2 = n - 1; /* 空分区 */
    }
}

/* 检查矩阵中是否存在 inf / nan */
bool has_inf_nan(const float* A, int n) {
    for (int i = 0; i < n * n; i++) {
        if (isinf(A[i]) || isnan(A[i])) return true;
    }
    return false;
}

/* 打印矩阵（调试用，小矩阵时启用） */
void print_matrix(const float* A, int n, const char* name) {
    cout << "\n" << name << ":" << endl;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            cout << setw(10) << fixed << setprecision(4) << A[i * n + j];
        }
        cout << endl;
    }
}

/* ========== 串行 LU 分解（Doolittle，原地覆盖） ========== */
void lu_serial(float* A, int n) {
    for (int k = 0; k < n; k++) {
        for (int j = k + 1; j < n; j++) {
            A[k * n + j] /= A[k * n + k];
        }
        A[k * n + k] = 1.0f;
        for (int i = k + 1; i < n; i++) {
            for (int j = k + 1; j < n; j++) {
                A[i * n + j] -= A[i * n + k] * A[k * n + j];
            }
            A[i * n + k] = 0.0f;
        }
    }
}

/* ========== SIMD 辅助函数（强制内联） ========== */
#ifdef PLATFORM_X86
static inline __attribute__((always_inline))
void simd_update_row(float* row, const float* pivot_row, float factor, int n, int sc) {
    __m256 f = _mm256_set1_ps(factor);
    int j = sc;
    for (; j + 7 < n; j += 8) {
        __m256 a = _mm256_loadu_ps(&row[j]);
        __m256 b = _mm256_loadu_ps(&pivot_row[j]);
        a = _mm256_sub_ps(a, _mm256_mul_ps(f, b));
        _mm256_storeu_ps(&row[j], a);
    }
    for (; j < n; j++) row[j] -= factor * pivot_row[j];
}
#elif defined(PLATFORM_ARM)
static inline __attribute__((always_inline))
void simd_update_row(float* row, const float* pivot_row, float factor, int n, int sc) {
    float32x4_t f = vdupq_n_f32(factor);
    int j = sc;
    for (; j + 3 < n; j += 4) {
        float32x4_t a = vld1q_f32(&row[j]);
        float32x4_t b = vld1q_f32(&pivot_row[j]);
        a = vsubq_f32(a, vmulq_f32(f, b));
        vst1q_f32(&row[j], a);
    }
    for (; j < n; j++) row[j] -= factor * pivot_row[j];
}
#else
static inline __attribute__((always_inline))
void simd_update_row(float* row, const float* pivot_row, float factor, int n, int sc) {
    for (int j = sc; j < n; j++) row[j] -= factor * pivot_row[j];
}
#endif

/* ========== 1) MPI 并行 LU（点对点 Send/Recv，与 PDF Algorithm 1 一致） ========== */
void lu_mpi_sendrecv(float* A, int n, int myid, int numprocs) {
    int r1, r2;
    get_range(n, numprocs, myid, r1, r2);

    /* 预计算每行属于哪个进程，避免每轮重复计算 */
    vector<int> row_owner(n, -1);
    for (int p = 0; p < numprocs; p++) {
        int pr1, pr2;
        get_range(n, numprocs, p, pr1, pr2);
        for (int i = pr1; i <= pr2; i++) row_owner[i] = p;
    }

    vector<float> row_k(n);

    for (int k = 0; k < n; k++) {
        int owner = row_owner[k];

        if (myid == owner) {
            for (int j = k + 1; j < n; j++) A[k * n + j] /= A[k * n + k];
            A[k * n + k] = 1.0f;
            memcpy(row_k.data(), &A[k * n], n * sizeof(float));
            for (int p = 0; p < numprocs; p++) {
                if (p != myid) {
                    MPI_Send(row_k.data(), n, MPI_FLOAT, p, k, MPI_COMM_WORLD);
                }
            }
        } else {
            MPI_Recv(row_k.data(), n, MPI_FLOAT, owner, k, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        for (int i = r1; i <= r2; i++) {
            if (i > k) {
                float factor = A[i * n + k];
                for (int j = k + 1; j < n; j++) {
                    A[i * n + j] -= factor * row_k[j];
                }
                A[i * n + k] = 0.0f;
            }
        }
    }
}

/* ========== 2) MPI 并行 LU（MPI_Bcast 优化广播） ========== */
void lu_mpi_bcast(float* A, int n, int myid, int numprocs) {
    int r1, r2;
    get_range(n, numprocs, myid, r1, r2);

    vector<int> row_owner(n, -1);
    for (int p = 0; p < numprocs; p++) {
        int pr1, pr2;
        get_range(n, numprocs, p, pr1, pr2);
        for (int i = pr1; i <= pr2; i++) row_owner[i] = p;
    }

    vector<float> row_k(n);

    for (int k = 0; k < n; k++) {
        int owner = row_owner[k];

        if (myid == owner) {
            for (int j = k + 1; j < n; j++) A[k * n + j] /= A[k * n + k];
            A[k * n + k] = 1.0f;
            memcpy(row_k.data(), &A[k * n], n * sizeof(float));
        }
        MPI_Bcast(row_k.data(), n, MPI_FLOAT, owner, MPI_COMM_WORLD);

        for (int i = r1; i <= r2; i++) {
            if (i > k) {
                float factor = A[i * n + k];
                for (int j = k + 1; j < n; j++) {
                    A[i * n + j] -= factor * row_k[j];
                }
                A[i * n + k] = 0.0f;
            }
        }
    }
}

/* ========== 3) MPI + SIMD 融合优化 ========== */
void lu_mpi_simd(float* A, int n, int myid, int numprocs) {
    int r1, r2;
    get_range(n, numprocs, myid, r1, r2);

    vector<int> row_owner(n, -1);
    for (int p = 0; p < numprocs; p++) {
        int pr1, pr2;
        get_range(n, numprocs, p, pr1, pr2);
        for (int i = pr1; i <= pr2; i++) row_owner[i] = p;
    }

    vector<float> row_k(n);

    for (int k = 0; k < n; k++) {
        int owner = row_owner[k];

        if (myid == owner) {
            for (int j = k + 1; j < n; j++) A[k * n + j] /= A[k * n + k];
            A[k * n + k] = 1.0f;
            memcpy(row_k.data(), &A[k * n], n * sizeof(float));
        }
        MPI_Bcast(row_k.data(), n, MPI_FLOAT, owner, MPI_COMM_WORLD);

        for (int i = r1; i <= r2; i++) {
            if (i > k) {
                float factor = A[i * n + k];
                simd_update_row(&A[i * n], row_k.data(), factor, n, k + 1);
                A[i * n + k] = 0.0f;
            }
        }
    }
}

/* ========== 单次规模测试封装 ========== */
void run_benchmark(int n, int myid, int numprocs) {
    if (myid == 0) {
        cout << "========================================" << endl;
        cout << "  Matrix size: " << n << " x " << n << endl;
        cout << "  Processes  : " << numprocs << endl;
        cout << "========================================" << endl;
    }

    vector<float> A(n * n);
    vector<float> A_serial(n * n);

    /* 进程 0 生成矩阵，广播给所有进程 */
    if (myid == 0) {
        srand(42);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A[i * n + j] = static_cast<float>(rand() % 100 + 1);
            }
        }
    }
    MPI_Bcast(A.data(), n * n, MPI_FLOAT, 0, MPI_COMM_WORLD);
    memcpy(A_serial.data(), A.data(), n * n * sizeof(float));

    /* 串行基准（仅进程 0） */
    double t_serial = 0.0;
    if (myid == 0) {
        double t1 = MPI_Wtime();
        lu_serial(A_serial.data(), n);
        double t2 = MPI_Wtime();
        t_serial = t2 - t1;
        cout << "[Serial] LU time: " << fixed << setprecision(3)
             << t_serial * 1000.0 << " ms" << endl;
        if (has_inf_nan(A_serial.data(), n)) {
            cout << "[Serial] WARNING: result contains inf/nan!" << endl;
        }
    }

    auto benchmark = [&](const char* name, auto func,
                         float* buf, vector<float>& ref) -> double {
        MPI_Barrier(MPI_COMM_WORLD);
        memcpy(buf, A.data(), n * n * sizeof(float));
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        func(buf, n, myid, numprocs);
        double t2 = MPI_Wtime();
        double t = t2 - t1;

        if (myid == 0) {
            cout << "[" << setw(18) << name << "] Time: "
                 << fixed << setprecision(3) << t * 1000.0 << " ms";
            if (t_serial > 0) {
                cout << "  Speedup: " << fixed << setprecision(3)
                     << t_serial / t << "x";
            }
            cout << endl;
        }

        /* 收集结果到进程 0 并验证 */
        int r1, r2;
        get_range(n, numprocs, myid, r1, r2);
        if (myid != 0) {
            for (int i = r1; i <= r2; i++) {
                MPI_Send(&buf[i * n], n, MPI_FLOAT, 0, i, MPI_COMM_WORLD);
            }
        } else {
            for (int p = 1; p < numprocs; p++) {
                int pr1, pr2;
                get_range(n, numprocs, p, pr1, pr2);
                for (int i = pr1; i <= pr2; i++) {
                    MPI_Recv(&buf[i * n], n, MPI_FLOAT, p, i, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                }
            }
        }

        if (myid == 0) {
            if (has_inf_nan(buf, n)) {
                cout << "[" << setw(18) << name << "] WARNING: inf/nan!" << endl;
            }
            float max_diff = 0.0f;
            for (int i = 0; i < n * n; i++) {
                float d = fabsf(buf[i] - ref[i]);
                if (d > max_diff) max_diff = d;
            }
            cout << "[" << setw(18) << name << "] Max diff: "
                 << scientific << max_diff;
            if (max_diff < 1e-3f) cout << "  PASS";
            else                   cout << "  FAIL";
            cout << endl;
        }
        return t;
    };

    vector<float> buf(n * n);

    benchmark("MPI_SendRecv", lu_mpi_sendrecv, buf.data(), A_serial);
    benchmark("MPI_Bcast",    lu_mpi_bcast,    buf.data(), A_serial);
    benchmark("MPI_SIMD",     lu_mpi_simd,     buf.data(), A_serial);

    if (myid == 0 && n <= 8) {
        print_matrix(A_serial.data(), n, "Serial Result");
        print_matrix(buf.data(), n, "MPI Result");
    }
}

/* ========== 主函数 ========== */
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int myid, numprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &myid);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    if (myid == 0) {
        cout << "========================================" << endl;
        cout << "  MPI Lab: LU Decomposition" << endl;
        cout << "  Processes  : " << numprocs << endl;
        cout << "========================================" << endl;
    }

    /* 如果命令行传了参数，只跑指定规模；否则默认跑 1024,2048,4096 */
    if (argc > 1) {
        int n = atoi(argv[1]);
        run_benchmark(n, myid, numprocs);
    } else {
        const int sizes[] = {1024, 2048, 4096};
        for (int n : sizes) {
            run_benchmark(n, myid, numprocs);
            if (myid == 0) cout << endl;
        }
    }

    MPI_Finalize();
    return 0;
}
