#ifndef PARSER_H
#define PARSER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *dados;
    int n; // numero de pontos
    int d; // numero de colunas
} Dataset;

Dataset ler_dataset(const char *path);

#ifdef __cplusplus
}
#endif

#endif