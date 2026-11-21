#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// #define N 2075259
#define N 2049280
#define D 7

Dataset ler_dataset(const char *path)
{
    FILE *fptr = fopen(path, "r");
    if (fptr == NULL)
    {
        Dataset erro = {NULL, 0, 0};
        return erro;
    }

    float *dados = malloc(N * D * sizeof(float));
    char line[128];
    fgets(line, 128, fptr); // Header
    char *token;
    float temp[D];
    int i = 0;
    while (fgets(line, 100, fptr))
    {
        token = strtok(line, ";"); // Date
        token = strtok(NULL, ";"); // Time
        int linha_valida = 1;
        for (int j = 0; j < D; j++) {
            token = strtok(NULL, ";");
            if (strcmp(token, "?") == 0) {
                linha_valida = 0;
                break;
            } else {
                temp[j] = atof(token);
            }
        }
        if (linha_valida) {
            for (int j = 0; j < D; j++) {
                dados[i * D + j] = temp[j];
            }
            i++;
        }
    }

    Dataset dataset = {dados, i, D};
    fclose(fptr);
    return dataset;
}