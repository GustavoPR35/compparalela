#ifndef PARSER_H
#define PARSER_H

typedef struct {
    float *dados;
    int n; // numero de pontos
    int d; // numero de colunas
} Dataset;

Dataset ler_dataset(const char *path);

#endif