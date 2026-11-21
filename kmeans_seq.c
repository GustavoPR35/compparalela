#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

#define K 8 // colocar como argumento dps pra testar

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
        int ponto_aleatorio = ((long)rand() * (RAND_MAX+1) + rand()) % n;
        printf("centroide escolhido: %d\n", ponto_aleatorio);
        for (int j = 0; j < d; j++) {
            centroides[i * d + j] = dados[ponto_aleatorio * d + j];
        }
    }

    return centroides;
}

int* atribuicoes(Dataset dataset, float* centroides, int k) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    int *labels = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) {
        float menor_dist = FLT_MAX;
        int centroide_mais_proximo = -1;
        for (int j = 0; j < K; j++) {
            float dist = 0;
            for (int k = 0; k < d; k++) {
                float diff = (dados[i * d + k] - centroides[j * d + k]);
                dist += diff * diff;
            }
            if (dist < menor_dist) {
                menor_dist = dist;
                centroide_mais_proximo = j;
            }
        }
        labels[i] = centroide_mais_proximo;
    }
    return labels;
}

void verificar_atribuicoes(Dataset dataset, int* labels, int k) {
    int n = dataset.n;

    int contagem[k];
    for (int i = 0; i < k; i++) {
        contagem[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        contagem[labels[i]]++;
    }
    for (int i = 0; i < k; i++) {
        printf("%d\n", contagem[i]);
    }
    int soma = 0;
    for (int i = 0; i < k; i++) {
        soma += contagem[i];
    }
    printf("Soma: %d\n", soma);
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
    float* centroides = escolher_centroides(dataset, K);
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < dataset.d; j++) {
            printf("%f; ", centroides[i * dataset.d + j]);
        }
        printf("\n");
    }
    int* labels = atribuicoes(dataset, centroides, K);
    verificar_atribuicoes(dataset, labels, K);

    free(dataset.dados);
    free(centroides);
    // free(labels);
    return 0;
}