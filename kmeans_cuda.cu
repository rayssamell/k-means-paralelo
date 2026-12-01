/*
 *  K-MEANS - VERSÃO PARALELA CUDA
 *
 *  TEMPOS DE EXECUÇÃO
 *  Base: US Census 1990 | N=2458285 D=68 K=32 | 51 iterações | Google Colab (2 vCPUs, GPU Tesla T4)
 *
 *  Versão                          Tempo (s)    Speedup (T_seq / T_par)
 *  Sequencial                      280,251      1,00
 *  OpenMP  1 thread                269,507      1,04
 *  OpenMP  2 threads               190,014      1,47
 *  OpenMP  4 threads               188,793      1,48
 *  OpenMP  8 threads               189,655      1,48
 *  OpenMP 16 threads               193,955      1,44
 *  OpenMP 32 threads               195,540      1,43
 *  CUDA (somente kernels)            6,573      42,6
 *  CUDA (com transferências)         6,726      41,7
 *
 *  MUDANÇAS PARA A PARALELIZAÇÃO
 *  [CUDA-1] ASSIGN: 1 thread por ponto (assign_kernel).
 *  [CUDA-2] Centróides copiados para a memória compartilhada do bloco.
 *  [CUDA-3] Dados transpostos (XT[d*N+i]) para acesso coalescido à memória global.
 *  [CUDA-4] Contagem de mudanças com __syncthreads_count + 1 atomicAdd por bloco.
 *  [CUDA-5] UPDATE: update_accum_kernel (atomicAdd em double) e finalize_kernel.
 *  [CUDA-6] Dados permanecem na GPU; só o contador "changed" volta ao host por iteração.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#define MAXC 4096
#define BLOCK 256

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA erro %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float *load_csv(const char *path, int skip, int *n_out, int *d_out) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0;
    float tmp[MAXC];
    size_t rows = 0, rcap = 1 << 16;
    int cols = -1;
    float *data = NULL;

    while (getline(&line, &cap, f) > 0) {
        char *p = line; int c = 0, ok = 1;
        while (1) {
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '\0' || *p == '\n' || *p == '\r') break;
            char *end; double v = strtod(p, &end);
            if (end == p) { ok = 0; break; }
            if (c < MAXC) tmp[c] = (float)v;
            c++;
            p = end;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == ',' || *p == ';') p++;
            else if (*p != '\0' && *p != '\n' && *p != '\r') { ok = 0; break; }
        }
        int nc = c - skip;
        if (!ok || c == 0 || c > MAXC || nc <= 0) continue;
        if (cols < 0) { cols = nc; data = (float *)malloc(rcap * cols * sizeof(float)); }
        if (nc != cols) continue;
        if (rows == rcap) { rcap *= 2; data = (float *)realloc(data, rcap * cols * sizeof(float)); }
        memcpy(&data[rows * cols], &tmp[skip], cols * sizeof(float));
        rows++;
    }
    free(line); fclose(f);
    if (!data || rows == 0) { fprintf(stderr, "Nenhum dado lido de %s\n", path); exit(1); }
    *n_out = (int)rows; *d_out = cols;
    return data;
}

__global__ void assign_kernel(const float *XT, const float *C, int *labels,
                              int *changed, int N, int D, int K) {

    extern __shared__ float sC[];

    for (int t = threadIdx.x; t < K * D; t += blockDim.x) sC[t] = C[t];

    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = 0;

    if (i < N) {
        int best = 0; float bestd = 3.4e38f;
        for (int k = 0; k < K; k++) {
            float dist = 0.f;
            for (int d = 0; d < D; d++) {

                float diff = XT[(size_t)d * N + i] - sC[k * D + d];

                dist += diff * diff;
            }
            if (dist < bestd) { bestd = dist; best = k; }
        }
        if (labels[i] != best) { labels[i] = best; ch = 1; }
    }

    int cnt = __syncthreads_count(ch);
    if (threadIdx.x == 0 && cnt) atomicAdd(changed, cnt);
}

__global__ void update_accum_kernel(const float *XT, const int *labels,
                                    double *sums, int *counts, int N, int D) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * D) return;
    int d = (int)(idx / N), i = (int)(idx % N);

    int k = labels[i];

    atomicAdd(&sums[(size_t)k * D + d], (double)XT[idx]);

    if (d == 0) atomicAdd(&counts[k], 1);
}

__global__ void finalize_kernel(float *C, const double *sums, const int *counts, int K, int D) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= K * D) return;
    int k = t / D;
    if (counts[k] > 0) C[t] = (float)(sums[t] / counts[k]);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo.csv> <K> <max_iter> [colunas_a_ignorar]\n", argv[0]);
        return 1;
    }
    int K = atoi(argv[2]), max_iter = atoi(argv[3]);
    int skip = argc > 4 ? atoi(argv[4]) : 0;
    int N, D;

    double t0 = now();
    float *X = load_csv(argv[1], skip, &N, &D);
    double t_load = now() - t0;
    if (K < 1 || K > N) { fprintf(stderr, "K inválido\n"); return 1; }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t shmem = (size_t)K * D * sizeof(float);
    if (shmem > prop.sharedMemPerBlock) {
        fprintf(stderr, "K*D*4 = %zu bytes excede a shared memory por bloco (%zu)\n",
                shmem, prop.sharedMemPerBlock);
        return 1;
    }

    float *C = (float *)malloc((size_t)K * D * sizeof(float));
    for (int k = 0; k < K; k++)
        memcpy(&C[(size_t)k * D], &X[(size_t)k * (N / K) * D], D * sizeof(float));

    float *XT = (float *)malloc((size_t)N * D * sizeof(float));
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++) XT[(size_t)d * N + i] = X[(size_t)i * D + d];
    free(X);

    CUDA_CHECK(cudaFree(0));

    float *dXT, *dC; int *dlabels, *dcounts, *dchanged; double *dsums;
    CUDA_CHECK(cudaMalloc(&dXT, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, (size_t)K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dlabels, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dcounts, K * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dchanged, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dsums, (size_t)K * D * sizeof(double)));

    double t_start = now();

    CUDA_CHECK(cudaMemcpy(dXT, XT, (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dC, C, (size_t)K * D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(dlabels, 0xFF, N * sizeof(int)));
    double t_kernels0 = now();

    int gridN = (N + BLOCK - 1) / BLOCK;
    size_t total = (size_t)N * D;
    int gridND = (int)((total + BLOCK - 1) / BLOCK);
    int gridKD = (K * D + BLOCK - 1) / BLOCK;
    int it = 0;

    while (it < max_iter) {

        CUDA_CHECK(cudaMemset(dchanged, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(dsums, 0, (size_t)K * D * sizeof(double)));
        CUDA_CHECK(cudaMemset(dcounts, 0, K * sizeof(int)));

        assign_kernel<<<gridN, BLOCK, shmem>>>(dXT, dC, dlabels, dchanged, N, D, K);
        update_accum_kernel<<<gridND, BLOCK>>>(dXT, dlabels, dsums, dcounts, N, D);
        finalize_kernel<<<gridKD, BLOCK>>>(dC, dsums, dcounts, K, D);

        int changed;
        CUDA_CHECK(cudaMemcpy(&changed, dchanged, sizeof(int), cudaMemcpyDeviceToHost));
        it++;
        if (changed == 0) break;
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double t_kernels1 = now();

    int *labels = (int *)malloc(N * sizeof(int));
    CUDA_CHECK(cudaMemcpy(labels, dlabels, N * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(C, dC, (size_t)K * D * sizeof(float), cudaMemcpyDeviceToHost));
    double t_end = now();

    double sse = 0.0;
    for (int d = 0; d < D; d++)
        for (int i = 0; i < N; i++) {
            double diff = XT[(size_t)d * N + i] - C[(size_t)labels[i] * D + d];
            sse += diff * diff;
        }

    printf("N=%d D=%d K=%d iteracoes=%d  GPU=%s\n", N, D, K, it, prop.name);
    printf("SSE=%.6e\n", sse);
    printf("Tempo leitura (nao medido): %.3f s\n", t_load);

    printf("TEMPO_K-MEANS (CUDA, somente kernels): %.3f s\n", t_kernels1 - t_kernels0);
    printf("TEMPO_K-MEANS (CUDA, total com transferencias): %.3f s\n", t_end - t_start);

    cudaFree(dXT); cudaFree(dC); cudaFree(dlabels); cudaFree(dcounts);
    cudaFree(dchanged); cudaFree(dsums);
    free(XT); free(C); free(labels);
    return 0;
}
