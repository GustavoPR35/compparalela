#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <omp.h>
#include <cuda_runtime.h>

#define K 16

// Intel(R) Core(TM) i3-10100F CPU @ 3.60GHz
// NVIDIA GeForce GTX 1650 (4 GB)

// Tempo de execução (média de 5 execuções)

// === CUDA ===
// Média: 0.8253738

// padronização (z-score)
// fórmula:
// x'_ij = (x_ij - μj)/σj
// μj: média da coluna j
// σj desvio padrão da coluna j
void normalizar(Dataset dataset) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    double media[d];
    for (int j = 0; j < d; j++) {
        double soma = 0;
        for (int i = 0; i < n; i++) {
            soma += dados[i * d + j];
        }
        media[j] = soma/n;
    }

    double desvio_padrao[d];
    for (int j = 0; j < d; j++) {
        double somatorio = 0;
        for (int i = 0; i < n; i++) {
            double diff = dados[i * d + j] - media[j];
            somatorio += diff * diff;
        }
        desvio_padrao[j] = sqrt(somatorio / n);
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < d; j++) {
            dados[i * d + j] = (dados[i * d + j] - media[j]) / desvio_padrao[j];
        }
    }
}

float* escolher_centroides(Dataset dataset, int k) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    float *centroides = (float*)malloc(k * d * sizeof(float));
    for (int i = 0; i < K; i++) {
        int ponto_aleatorio = rand() % n;
        for (int j = 0; j < d; j++) {
            centroides[i * d + j] = dados[ponto_aleatorio * d + j];
        }
    }

    return centroides;
}

// __global__ void kernel_atribuicoes(float* dados, float* centroides, int* labels, int n, int d, int k, double* wcss)

// aqui é bem simples. Como no sequencial essa função é um loop que itera
// por todos os pontos do dataset, aqui fazemos um kernel em que cada thread
// computa pra um ponto.
// Os loops internos, como são pequenos, continuam sequenciais, porém dentro de cada thread.
// também é preciso verificar se o id da thread atribuida não é maior que o número de pontos,
// pra não acessar posições inválidas.
// os acessos aos arrays de dados e centroide são únicas para cada thread,
// então não há conflitos.
// pro calculo do wcss, precisa usar atomicAdd (ou alguma outra redução que é muito
// mais complexa de implementar do que só usar atomicAdd).
// deixei o wcss comentado pois ele não é necessário pra execução.
__global__ void kernel_atribuicoes(float* dados, float* centroides, int* labels, int n, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float menor_dist = FLT_MAX;
    int centroide_mais_proximo = -1;
    for (int j = 0; j < k; j++) {
        float dist = 0;
        for (int m = 0; m < d; m++) {
            float diff = (dados[i * d + m] - centroides[j * d + m]);
            dist += diff * diff;
        }
        if (dist < menor_dist) {
            menor_dist = dist;
            centroide_mais_proximo = j;
        }
    }
    labels[i] = centroide_mais_proximo;
    // atomicAdd(wcss, (double)menor_dist);
}

// aqui foi preciso separar a função "atualizacoes" em dois kernels.
// a parte de recalcular os centroides precisa que os arrays soma e contagem
// estejam corretamente preenchidos, então se o somatorio e as divisoes estivessem
// no mesmo kernel, não teria barreira de sincronização, e alguma thread começaria
// as divisões antes de ter os valores de soma e contagem atualizados.
// aqui também vai ser uma thread por ponto, e é preciso usar atomicAdd duas vezes,
// pois os indices acessados não são independentes por thread.
// também é preciso fazer a verificação de i >= n, para não acessar posições inválidas.
__global__ void kernel_atualizacoes_somatorio(float* dados, float* centroides, int* labels, int* contagem, double* soma, int n, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int cluster = labels[i];
    atomicAdd(&contagem[cluster], 1);
    for (int j = 0; j < d; j++) {
        atomicAdd(&soma[cluster * d + j], (double)dados[i * d + j]);
    }
}

// a segunda parte da separação da função "atualizacoes" da versão sequencial.
// aqui vai ser uma thread por centroide, então dependendo de k, vai precisar
// de apenas 1 bloco e k threads. Por precaução, também tem a verificação de
// i >= k.
__global__ void kernel_atualizacoes_divisoes(float* centroides, int* contagem, double* soma, int n, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;

    if (contagem[i] > 0) {
        for (int j = 0; j < d; j++) {
            centroides[i * d + j] = soma[i * d + j] / contagem[i];
        }
    }
}

int main(int argc, char *argv[]) {
    srand(67);

    if (argc < 2) {
        printf("Inclua o caminho do dataset.\n");
        return 1;
    }

    Dataset dataset = ler_dataset(argv[1]);
    if (dataset.dados == NULL) {
        printf("Erro ao carregar dataset.\n");
        return 1;
    }
    normalizar(dataset);

    // copias na gpu
    int *d_labels, *d_contagem;
    double *d_soma;
    float *d_centroides;
    float *d_dados;

    // a partir daqui, tem várias alocações em host e suas correspondentes em device.
    // na versão sequencial e openmp, os dados eram parte de uma struct, mas aqui na versão CUDA
    // salvamos apenas os dados em si no device.
    size_t labels_size, contagem_size, soma_size, centroides_size, dados_size;
    labels_size = dataset.n * sizeof(int);
    contagem_size = K * sizeof(int);
    soma_size = K * dataset.d * sizeof(double);
    centroides_size = K * dataset.d * sizeof(float);
    dados_size = dataset.n * dataset.d * sizeof(float);

    cudaMalloc((void **)&d_dados, dados_size);
    cudaMemcpy(d_dados, dataset.dados, dados_size, cudaMemcpyHostToDevice);

    int *labels = (int*)malloc(labels_size);
    cudaMalloc((void **)&d_labels, labels_size);

    // embora eu esteja usando calloc sem cudaMemset aqui, eu uso cudaMemset antes de cada
    // função no loop lá embaixo, então d_contagem e d_soma ficam zerados corretamente.
    int *contagem = (int*)calloc(K, sizeof(int)); // num de pontos pertencentes a um cluster
    cudaMalloc((void **)&d_contagem, contagem_size);

    double *soma = (double*)calloc((K*dataset.d), sizeof(double)); // soma de todos os valores de todos os pontos pertencentes a um cluster
    cudaMalloc((void **)&d_soma, soma_size);

    float* centroides = escolher_centroides(dataset, K);
    cudaMalloc((void **)&d_centroides, centroides_size);
    cudaMemcpy(d_centroides, centroides, centroides_size, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocos = (dataset.n + threads - 1) / threads;

    // double *d_wcss;
    // cudaMalloc((void **)&d_wcss, sizeof(double));

    double start = omp_get_wtime();
    for (int i = 0; i < 100; i++) {
        // printf("it %d: ", (i+1));
        // cudaMemset(d_wcss, 0, sizeof(double));

        // na versão sequencial e openmp, resetavamos os arrays de contagem e soma
        // dentro das funções que eram usadas. Isso não vai ser mais possivel com CUDA,
        // porque cada thread iria resetar os arrays que são compartilhados,
        // atrapalhando nos trabalhos de outras threads.
        cudaMemset(d_contagem, 0, contagem_size);
        cudaMemset(d_soma, 0, soma_size);
        // o kernel de atribuições e o kernel do somatório da atualização é por ponto,
        // então vai ter uma certa divisão de blocos e threads.
        // kernel_atribuicoes<<<blocos, threads>>>(d_dados, d_centroides, d_labels, dataset.n, dataset.d, K, d_wcss);
        kernel_atribuicoes<<<blocos, threads>>>(d_dados, d_centroides, d_labels, dataset.n, dataset.d, K);
        kernel_atualizacoes_somatorio<<<blocos, threads>>>(d_dados, d_centroides, d_labels, d_contagem, d_soma, dataset.n, dataset.d, K);
        // como as divisões são por centroide, 1 thread por centroide já é suficiente,
        // e em 1 bloco vai caber as k threads.
        kernel_atualizacoes_divisoes<<<1, K>>>(d_centroides, d_contagem, d_soma, dataset.n, dataset.d, K);

        // double wcss;
        // cudaMemcpy(&wcss, d_wcss, sizeof(double), cudaMemcpyDeviceToHost);
        // printf("WCSS: %f\n", wcss);
    }
    cudaDeviceSynchronize();
    double end = omp_get_wtime();
    double tempo = end - start;

    printf("Tempo medido: %f\n", tempo);

    free(dataset.dados); free(centroides); free(labels); free(contagem); free(soma);
    cudaFree(d_labels); cudaFree(d_contagem); cudaFree(d_soma); cudaFree(d_centroides); cudaFree(d_dados);
    return 0;
}