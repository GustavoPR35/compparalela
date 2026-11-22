#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <omp.h>

#define K 16

// Intel(R) Core(TM) i3-10100F CPU @ 3.60GHz
// NVIDIA GeForce GTX 1650 (4 GB)

// Tempo de execução (média de 5 execuções)

// === Sequencial ===
// Média: 15.273568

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

    float *centroides = malloc(k * d * sizeof(float));
    for (int i = 0; i < K; i++) {
        // int ponto_aleatorio = ((long)rand() * (RAND_MAX+1) + rand()) % n;
        int ponto_aleatorio = rand() % n;
        for (int j = 0; j < d; j++) {
            centroides[i * d + j] = dados[ponto_aleatorio * d + j];
        }
    }

    return centroides;
}

void atribuicoes(Dataset dataset, float* centroides, int* labels, int k) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    // double wcss = 0;
    for (int i = 0; i < n; i++) {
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
        // wcss += menor_dist;
        labels[i] = centroide_mais_proximo;
    }

    // printf("WCSS: %f\n", wcss);
}

void atualizacoes(Dataset dataset, float* centroides, int* labels, int* contagem, double* soma, int k) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    memset(contagem, 0, k * sizeof(int));
    memset(soma, 0, k * d * sizeof(double));
    for (int i = 0; i < n; i++) {
        int cluster = labels[i];
        contagem[cluster]++;
        for (int j = 0; j < d; j++) {
            soma[cluster * d + j] += dados[i * d + j];
        }
    }

    for (int i = 0; i < k; i++) {
        if (contagem[i] > 0) {
            for (int j = 0; j < d; j++) {
                centroides[i * d + j] = soma[i * d + j] / contagem[i];
            }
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
    int *labels = malloc(dataset.n * sizeof(int));
    int *contagem = calloc(K, sizeof(int)); // num de pontos pertencentes a um cluster
    double *soma = calloc((K*dataset.d), sizeof(double)); // soma de todos os valores de todos os pontos pertencentes a um cluster
    
    float* centroides = escolher_centroides(dataset, K);
    double start = omp_get_wtime();
    for (int i = 0; i < 100; i++) {
        // printf("it %d: ", (i+1));
        atribuicoes(dataset, centroides, labels, K);
        atualizacoes(dataset, centroides, labels, contagem, soma, K);
    }
    double end = omp_get_wtime();
    double tempo = end - start;

    printf("Tempo medido: %f\n", tempo);

    free(dataset.dados);
    free(centroides);
    free(labels);
    free(contagem);
    free(soma);
    return 0;
}