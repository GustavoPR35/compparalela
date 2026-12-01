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

// Tempos de execução (média de 5 execuções)

// === 1 thread ===
// Média: 15.670805

// === 2 threads ===
// Média: 8.5530748

// === 4 threads ===
// Média: 5.3606974

// === 8 threads ===
// Média: 4.3967336

// === 16 threads ===
// Média: 4.0619326

// === 32 threads ===
// Média: 4.2701784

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
    for (int i = 0; i < k; i++) {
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
    #pragma omp parallel
    {
        // paralelização static, pois cada thread faz o mesmo trabalho, e não tem desbalanceamento.
        // no loop da variável m (for (int m = 0; m < d; m++)), não compensa a paralelização, pois tem número baixo de iterações (dependendo do número de atributos).
        // além disso, elas já estarão "paralelizadas", por estarem sendo executadas por threads diferentes em iterações diferentes do loop de i for ((int i = 0; i < n; i++)).
        // por fim, é possível usar reduction para o calculo do wcss (preciso dela pra comparar se as versões alcançam o mesmo WCSS a cada iteração, com seed fixa)
        // #pragma omp for reduction(+:wcss)
        #pragma omp for
        for (int i = 0; i < n; i++)
        {
            float menor_dist = FLT_MAX;
            int centroide_mais_proximo = -1;
            for (int j = 0; j < k; j++)
            {
                float dist = 0;
                for (int m = 0; m < d; m++)
                {
                    float diff = (dados[i * d + m] - centroides[j * d + m]);
                    dist += diff * diff;
                }
                if (dist < menor_dist)
                {
                    menor_dist = dist;
                    centroide_mais_proximo = j;
                }
            }
            // wcss += menor_dist;
            labels[i] = centroide_mais_proximo;
        }
    }

    // printf("WCSS: %f\n", wcss);
}

void atualizacoes(Dataset dataset, float* centroides, int* labels, int* contagem, double* soma, int k) {
    float* dados = dataset.dados;
    int n = dataset.n;
    int d = dataset.d;

    memset(contagem, 0, k * sizeof(int));
    memset(soma, 0, k * d * sizeof(double));
    // a primeira coisa que pensei em usar foi atomic, devido aos acessos contagem e soma terem race condition.
    // no entanto, tendo as duas operações principais sendo atomic, fica praticamente um loop sequencial, com as threads esperando o atomic de outra terminar,
    // e além disso tem a adição de ter que lidar com o gerenciamento de threads.
    // a próxima solução é cada thread ter seus acumuladores privados, e depois somar tudo em resultados globais.
    // nesse caso, a partir do OpenMP 4.5, existe a sintaxe abaixo que faz isso automaticamente.
    #pragma omp parallel for reduction(+:contagem[:k]) reduction(+:soma[:k*d])
    for (int i = 0; i < n; i++) {
        int cluster = labels[i];
        contagem[cluster]++;
        for (int j = 0; j < d; j++) {
            soma[cluster * d + j] += dados[i * d + j];
        }
    }

    // aqui, cada thread acessa uma posição diferente de contagem, então é paralelizavel.
    // também com schedule static, por não ter desbalanceamento.
    // no entanto, tem poucas iterações, dependendo de k. Quase não teria ganho, visto o overhead das threads.
    // o segundo loop, com variável j, não compensa ser paralelizado nesse caso também, pois também tem poucas iterações.
    // #pragma omp parallel for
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
    // omp_set_num_threads(8);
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