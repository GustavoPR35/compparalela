#include "parser.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("Inclua o caminho do dataset.\n");
        return 1;
    }

    Dataset dataset = ler_dataset(argv[1]);
    if (dataset.dados == NULL) {
        printf("Erro ao carregar dataset.\n");
    }

    // for (int i = 2045000; i < dataset.n; i++) {
    //     for (int j = 0; j < dataset.d; j++) {
    //         printf("%f;", dataset.dados[i * dataset.d + j]);
    //     }
    //     printf("\n");
    // }

    

    return 0;
}