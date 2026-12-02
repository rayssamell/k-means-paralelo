=====================================================================
 K-MEANS PARALELO (OpenMP + CUDA)  -  Computacao Paralela
 Dupla: Ana Clara Lonczynski (860668) e Rayssa Mell de Souza Silva (860210)
=====================================================================

1. ARQUIVOS
-----------
 kmeans_seq.c     versao sequencial
 kmeans_omp.c     versao paralela OpenMP (multicore CPU)
 kmeans_cuda.cu   versao paralela CUDA (GPU)
 kmeans_colab.ipynb notebook para executar no colab 
 readme.txt       

2. A APLICACAO
--------------
K-means e um algoritmo de agrupamento (clustering) nao supervisionado: divide
N pontos de dimensao D em K grupos, de modo que cada ponto pertenca ao grupo
cujo centroide (media do grupo) e o mais proximo. Usamos o algoritmo de Lloyd:

  1) Inicializa K centroides (pontos igualmente espacados no dataset: o
     centroide k comeca no ponto de indice k*(N/K)). A mesma inicializacao e
     usada nas 3 versoes, o que permite comparar os resultados.
  2) ASSIGN: para cada ponto, calcula a distancia euclidiana ao quadrado ate
     cada um dos K centroides e escolhe o menor. Custo O(N*K*D) por iteracao.
  3) UPDATE: cada centroide passa a ser a media dos pontos do seu grupo.
     Custo O(N*D) para acumular + O(K*D) para dividir.
  4) Repete 2-3 ate nenhum ponto mudar de grupo ou ate max_iter.

Saida do programa: iteracoes, SSE (soma das distancias^2 dos pontos aos seus
centroides, metrica de qualidade) e o tempo do K-means. A leitura do arquivo
NAO entra no tempo medido.

3. BASE DE DADOS
----------------
 Base: US Census Data (1990) - UCI Machine Learning Repository
 Fonte: https://archive.ics.uci.edu/dataset/116/us+census+data+1990
 N (pontos) = 2.458.285     D (dimensoes lidas) = 68
 Parametros usados: K = 32, max_iter = 100 (o algoritmo convergiu em 51
 iteracoes nas tres versoes).
 Observacao: os atributos sao inteiros que codificam categorias; a distancia
 euclidiana e usada por convencao de benchmark para K-means nessa base.
 O programa le CSV numerico (virgula ou ponto e virgula), ignora linhas de
 cabecalho automaticamente e permite ignorar as primeiras colunas (ex.: id)
 pelo ultimo argumento [colunas_a_ignorar].
 O tempo sequencial (280 s) e muito superior ao minimo exigido de 10 s.

4. COMPILACAO
-------------
 Sequencial:  gcc -O3 -march=native -o kmeans_seq kmeans_seq.c -lm
 OpenMP:      gcc -O3 -march=native -fopenmp -o kmeans_omp kmeans_omp.c -lm
 CUDA:        nvcc -O3 -arch=sm_75 -o kmeans_cuda kmeans_cuda.cu
              (sm_75 = GPU Tesla T4. Para outra GPU use o sm_XX dela; e
               necessario compute capability >= 6.0 por causa do atomicAdd
               em double. "-arch=native" tambem funciona em CUDA recentes.)
 OpenMP requer compilador com suporte a OpenMP >= 4.5 (reducao sobre arrays).

5. EXECUCAO
-----------
 ./kmeans_seq  <arquivo.csv> <K> <max_iter> [colunas_a_ignorar]
 ./kmeans_omp  <arquivo.csv> <K> <max_iter> [colunas_a_ignorar] [threads]
 ./kmeans_cuda <arquivo.csv> <K> <max_iter> [colunas_a_ignorar]

 Exemplos usados nos testes:
   ./kmeans_seq  census.csv 32 100 0
   ./kmeans_omp  census.csv 32 100 0 8      (8 threads)
   ./kmeans_cuda census.csv 32 100 0
 Se [threads] for omitido, o OpenMP usa a variavel OMP_NUM_THREADS.
 Execucao no Google Colab: ver o notebook kmeans_colab.ipynb (subir os
 arquivos, baixar a base, compilar e executar as celulas em ordem).

6. AMBIENTE DE TESTE
--------------------
 Plataforma: Google Colab
 CPU: 2 vCPUs (nproc = 2)          GPU: NVIDIA Tesla T4

  PC pessoal:
    CPU(s):                                    16
    CPU(s) MHz de escala:                      75%
    CPU(s) de nó0 NUMA:                        0-15
    gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0


7. RESULTADOS (tempo do K-means em segundos; speedup = T_seq / T_par)
----------------------------------------------------------------------
 N=2458285  D=68  K=32  51 iteracoes  SSE final = 1.616081e+08 (igual nas 3 versoes)

 Versao                          Tempo (s)    Speedup
 Sequencial                      280,251      1,00
 OpenMP  1 thread                269,507      1,04
 OpenMP  2 threads               190,014      1,47
 OpenMP  4 threads               188,793      1,48
 OpenMP  8 threads               189,655      1,48
 OpenMP 16 threads               193,955      1,44
 OpenMP 32 threads               195,540      1,43
 CUDA (somente kernels)            6,573      42,6
 CUDA (com transferencias)         6,726      41,7

 Analise:
 - CUDA: speedup de aproximadamente 42x sobre o sequencial. As transferencias
   CPU<->GPU custam apenas ~2% do tempo total (os dados sao copiados uma vez e
   permanecem na GPU durante as iteracoes), logo o programa e limitado pelo
   calculo e nao pelo barramento PCIe.
 - OpenMP: o speedup satura em ~1,48x a partir de 2 threads. A maquina de teste
   (Colab) tem apenas 2 vCPUs; com 4, 8, 16 ou 32 threads o sistema operacional
   apenas reparte os mesmos 2 vCPUs entre mais threads, sem ganho adicional,
   e o overhead de gerenciamento de threads causa a leve queda em 16 e 32.
   Portanto o platô observado reflete o limite de hardware do ambiente e nao do
   algoritmo: o laco principal e paralelo e nao tem dependencia entre pontos.
   Para observar escalabilidade ate 32 threads e necessario uma maquina com
   esse numero de nucleos (ex.: PARCODE).
 - A versao OpenMP com 1 thread ficou ligeiramente mais rapida que a
   sequencial; atribuimos a variacao de desempenho entre execucoes no
   ambiente compartilhado do Colab.
 - Os tres programas produzem o mesmo SSE e o mesmo numero de iteracoes, o
   que valida a corretude das versoes paralelas.

8. ESTRATEGIA DE PARALELIZACAO
------------------------------
 Hotspot: o laco sobre os N pontos (ASSIGN + acumulacao), com custo
 O(N*K*D) por iteracao. Os pontos sao independentes entre si. O laco
 externo de iteracoes NAO e paralelizavel (a iteracao t+1 depende dos
 centroides calculados na iteracao t).

 OpenMP:
  - "#pragma omp parallel for schedule(static)" no laco dos pontos. O custo
    por ponto e uniforme (K*D operacoes), entao a divisao estatica em blocos
    contiguos tem o menor overhead e boa localidade de cache.
  - Condicao de corrida: todas as threads atualizam sums[], counts[] e
    changed. Resolvida com "reduction(+: changed, counts[:K], sums[:K*D])":
    cada thread acumula em copias privadas, somadas ao fim do laco, sem
    atomic/critical.
  - labels[i] e escrito apenas pela thread que processa o ponto i; C[] e
    somente lido: nao precisam de protecao.
  - O UPDATE (K*D operacoes) permanece sequencial, pois seu custo e
    desprezivel frente ao ASSIGN (Lei de Amdahl).
  - O numero de threads e controlado pelo argumento [threads].

 CUDA:
  - assign_kernel: 1 thread por ponto. Os K*D valores dos centroides sao
    copiados para a memoria compartilhada (shared) do bloco, pois todas as
    threads os leem.
  - Os dados sao armazenados transpostos (XT[d*N + i]) para que threads
    vizinhas leiam enderecos consecutivos (acesso coalescido).
  - Contagem de pontos que mudaram de cluster com __syncthreads_count: um
    unico atomicAdd por bloco em vez de um por ponto.
  - update_accum_kernel: 1 thread por elemento (ponto, dimensao), acumulando
    com atomicAdd (double) em sums[] e counts[]; finalize_kernel calcula as
    medias.
  - Os dados permanecem na GPU durante todas as iteracoes; apenas o contador
    "changed" (4 bytes) volta ao host por iteracao para o teste de parada.
  - Blocos de 256 threads (multiplo do warp de 32).

 As mudancas estao comentadas no inicio de cada arquivo ([PAR-x] / [CUDA-x]).
