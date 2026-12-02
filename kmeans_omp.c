/*
 *  K-MEANS - VERSÃO PARALELA OpenMP
 *
 *  TEMPOS DE EXECUÇÃO
 *  Base: US Census 1990 | N=2458285 D=68 K=32 | 51 iterações | Google Colab (2 vCPUs, GPU Tesla T4)
 *
 *  Versão                      Tempo (s)   Speedup (T_seq / T_par)
 *  Sequencial (PC)             126,803     1,00
 *  OpenMP  1 thread            128,482     0,99
 *  OpenMP  2 threads            68,799     1,84
 *  OpenMP  4 threads            37,030     3,42
 *  OpenMP  8 threads            22,482     5,64
 *  OpenMP 16 threads            18,179     6,98
 *  OpenMP 32 threads            17,522     7,24
 *
 *  MUDANÇAS PARA A PARALELIZAÇÃO
 *  [PAR-1] Laço sobre os N pontos (ASSIGN + acumulação) paralelizado com "parallel for".
 *  [PAR-2] Condição de corrida em sums/counts/changed resolvida com "reduction"
 *          (inclusive sobre arrays), sem atomic/critical.
 *  [PAR-3] schedule(static): custo por ponto uniforme.
 *  [PAR-4] labels[i] escrito só pela thread dona de i; C é somente leitura.
 *  [PAR-5] UPDATE (K*D operações) mantido sequencial.
 *  [PAR-6] Número de threads definido pelo argumento [threads].
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define MAXC 4096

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
        if (cols < 0) { cols = nc; data = malloc(rcap * cols * sizeof(float)); }
        if (nc != cols) continue;
        if (rows == rcap) { rcap *= 2; data = realloc(data, rcap * cols * sizeof(float)); }
        memcpy(&data[rows * cols], &tmp[skip], cols * sizeof(float));
        rows++;
    }
    free(line); fclose(f);
    if (!data || rows == 0) { fprintf(stderr, "Nenhum dado lido de %s\n", path); exit(1); }
    *n_out = (int)rows; *d_out = cols;
    return data;
}

static int kmeans(const float *X, int N, int D, int K, int max_iter,
                  float *C, int *labels) {
    double *sums = malloc((size_t)K * D * sizeof(double));
    int *counts = malloc(K * sizeof(int));
    int it = 0;
    const int KD = K * D;

    while (it < max_iter) {
        memset(sums, 0, (size_t)KD * sizeof(double));
        memset(counts, 0, K * sizeof(int));
        long changed = 0;

        #pragma omp parallel for schedule(static) \
                reduction(+:changed, counts[:K], sums[:KD])
        for (int i = 0; i < N; i++) {

            const float *x = &X[(size_t)i * D];
            int best_cluster = 0; 
            float best_dist = 3.4e38f;

            for (int k = 0; k < K; k++) {
                const float *c = &C[(size_t)k * D];
                float dist = 0.f;
                for (int d = 0; d < D; d++) {
                    float diff = x[d] - c[d];
                    dist += diff * diff;
                }
                if (dist < best_dist) { 
                    best_dist = dist; 
                    best_cluster = k; }
            }

            if (labels[i] != best_cluster) { 
                labels[i] = best_cluster; 
                changed++; }

            counts[best_cluster]++;
            double *s = &sums[(size_t)best_cluster * D];
            for (int d = 0; d < D; d++) s[d] += x[d];
        }

        for (int k = 0; k < K; k++)
            if (counts[k] > 0)
                for (int d = 0; d < D; d++)
                    C[(size_t)k * D + d] = (float)(sums[(size_t)k * D + d] / counts[k]);

        it++;
        if (changed == 0) break;
    }
    free(sums); free(counts);
    return it;
}

static double compute_sse(const float *X, int N, int D, const float *C, const int *labels) {
    double sse = 0.0;
    #pragma omp parallel for reduction(+:sse)
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++) {
            double diff = X[(size_t)i * D + d] - C[(size_t)labels[i] * D + d];
            sse += diff * diff;
        }
    return sse;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo.csv> <K> <max_iter> [colunas_a_ignorar] [threads]\n", argv[0]);
        return 1;
    }
    int K = atoi(argv[2]), max_iter = atoi(argv[3]);
    int skip = argc > 4 ? atoi(argv[4]) : 0;

    if (argc > 5) omp_set_num_threads(atoi(argv[5]));
    int N, D;

    double t0 = now();
    float *X = load_csv(argv[1], skip, &N, &D);
    double t_load = now() - t0;
    if (K < 1 || K > N) { fprintf(stderr, "K inválido\n"); return 1; }

    float *C = malloc((size_t)K * D * sizeof(float));
    int *labels = malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) labels[i] = -1;

    for (int k = 0; k < K; k++)
        memcpy(&C[(size_t)k * D], &X[(size_t)k * (N / K) * D], D * sizeof(float));

    int nthreads = omp_get_max_threads();

    double t1 = now();
    int iters = kmeans(X, N, D, K, max_iter, C, labels);
    double t_exec = now() - t1;

    printf("N=%d D=%d K=%d iteracoes=%d threads=%d\n", N, D, K, iters, nthreads);
    printf("SSE=%.6e\n", compute_sse(X, N, D, C, labels));
    printf("Tempo leitura (nao medido): %.3f s\n", t_load);
    printf("TEMPO_K-MEANS (OpenMP, %d threads): %.3f s\n", nthreads, t_exec);

    free(X); free(C); free(labels);
    return 0;
}
