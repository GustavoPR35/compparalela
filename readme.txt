================================================================================
 K-MEANS: VERSÃO SEQUENCIAL, PARALELA (OpenMP) E PARALELA (CUDA)
================================================================================

Dupla:
Gustavo Pereira Rodrigues
Rian Eduardo Dias Lopes

--------------------------------------------------------------------------------
1. SOBRE A APLICAÇÃO
--------------------------------------------------------------------------------

Este trabalho implementa o algoritmo de agrupamento (clustering) K-Means em
três versões: uma sequencial, uma paralela para CPU multicore (OpenMP) e uma
paralela para GPU (CUDA). O objetivo é comparar o tempo de execução e o speedup
das versões paralelas em relação à versão sequencial.

O que é o K-Means:

O K-Means é um algoritmo de aprendizado não supervisionado que divide um
conjunto de N pontos em K grupos (clusters). Cada cluster é representado por um
ponto central chamado centroide. O algoritmo busca minimizar a soma das
distâncias quadradas de cada ponto ao centroide do seu cluster (métrica
conhecida como WCSS - Within-Cluster Sum of Squares).

O algoritmo é iterativo e repete dois passos até convergir (ou até atingir um
numero fixo de iterações):

  1. ATRIBUIÇÃO: cada ponto é associado ao centroide mais próximo, usando
     distância euclidiana (ao quadrado, dispensando a raiz, já que apenas a
     ordem relativa das distâncias importa).

  2. ATUALIZAÇÃO: cada centroide é recalculado como a média de todos os pontos
     atribuídos ao seu cluster.

Nesta implementação o numero de iterações é fixo em 100 para as três versões,
usando a mesma seed. O número de clusters é K = 16.

--------------------------------------------------------------------------------
2. BASE DE DADOS
--------------------------------------------------------------------------------

Dataset: Individual Household Electric Power Consumption
Fonte:   UCI Machine Learning Repository
         https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
Arquivo: household_power_consumption.txt

Descrição: medições reais de consumo de energia elétrica de uma residência na
França, coletadas a cada minuto durante quase 4 anos (dez/2006 a nov/2010).

- Total de linhas no arquivo: 2.075.260 (1 linha de header)
- Separador de campos: ponto e virgula (;)
- Colunas: Date, Time e 7 atributos numéricos (potência ativa e reativa global,
  voltagem, intensidade de corrente e 3 sub-medições)

Pré-processamento feito pelo programa (arquivo parser.c):
- As colunas Date e Time (texto) são ignoradas; usamos apenas os 7 atributos
  numéricos (D = 7 dimensoes).
- Linhas com valores ausentes (marcados com "?") são descartadas.
- Após o descarte, restam 2.049.280 pontos validos.
- Os dados são normalizados (padronização z-score: cada coluna fica com média 0
  e desvio padrão 1) antes do agrupamento, para que atributos de escalas muito
  diferentes (ex.: voltagem ~240 vs. potência reativa ~0,1) contribuam de forma
  equilibrada para o calculo de distância.

O tamanho do dataset foi escolhido de modo que a versao sequencial execute
acima de 10 segundos (a versao sequencial levou ~15,3 s).

--------------------------------------------------------------------------------
3. ESTRUTURA DOS ARQUIVOS
--------------------------------------------------------------------------------

parser.h        Declaração da struct Dataset e do protótipo da função de
                leitura. Usa guarda extern "C" para ser incluido tanto por
                código C (gcc) quanto por C++ (nvcc).
parser.c        Implementação da leitura e parsing do dataset.
kmeans_seq.c    Versão SEQUENCIAL.
kmeans_omp.c    Versão PARALELA com OpenMP (CPU multicore).
kmeans_cuda.cu  Versão PARALELA com CUDA (GPU).

Os dados são armazenados em um único array flattened de float de tamanho N*D
(layout contíguo). O valor da coluna j do ponto i é acessado como
dados[i*D + j]. Esse layout favorece a localidade de cache na CPU e a
coalescência de acessos à memoria na GPU.

--------------------------------------------------------------------------------
4. AMBIENTE DE TESTE
--------------------------------------------------------------------------------

CPU: Intel(R) Core(TM) i3-10100F @ 3.60 GHz (4 núcleos físicos / 8 threads)
GPU: NVIDIA GeForce GTX 1650 (4 GB, compute capability 7.5)
Sistema: Linux (WSL2 sobre Windows)
Compiladores: gcc (OpenMP) e nvcc (CUDA 12.4)

A escolha dos K centroides iniciais sorteia K pontos do dataset usando:
  rand() % n;

onde n é o número de pontos válidos. A função rand() retorna um inteiro entre 0
e RAND_MAX, e o operador "% n" mapeia esse valor para um índice válido no
intervalo [0, n-1].

Um detalhe importante é que a constante RAND_MAX depende da implementação da
biblioteca padrão de cada ambiente:
  - No Linux (gcc/glibc), RAND_MAX vale 2.147.483.647 (~2,1 bilhões).
  - No Windows (MSYS/MinGW), RAND_MAX vale apenas 32.767.

Isso tem duas consequências:

1. Como neste projeto n é ~2,05 milhões, no Linux um único rand() já cobre todo
   o intervalo de índices (RAND_MAX >> n), de modo que "rand() % n" sorteia
   qualquer ponto do dataset. No Windows, porém, um rand() sozinho só alcançaria
   os primeiros 32.767 pontos; seria necessário combinar dois rand() para cobrir
   o dataset inteiro. Como as três versões foram compiladas e medidas no Linux,
   "rand() % n" é suficiente aqui.

2. Mesmo usando a mesma seed (srand com valor fixo), a sequência de números
   gerada por rand() NÃO é a mesma entre Windows e Linux, pois o algoritmo
   interno do gerador também difere entre as implementações. Portanto, os
   centroides iniciais só são idênticos entre as versões quando todas são
   executadas no mesmo ambiente. Por isso, as três versões (sequencial, OpenMP
   e CUDA) foram compiladas e executadas no mesmo sistema (Linux/WSL2), com a
   mesma seed, garantindo que partam exatamente dos mesmos centroides e que a
   comparação de resultados (WCSS) e de desempenho seja justa.

Observação: haveria ainda um viés de módulo ("modulo bias") no operador "% n",
pois o intervalo de rand() não é múltiplo exato de n. Como n (~2 milhões) é
muitíssimo menor que RAND_MAX (~2,1 bilhões) no Linux, esse viés é da ordem de
0,1% e é desprezível para o propósito de apenas escolher pontos iniciais.

--------------------------------------------------------------------------------
5. COMO COMPILAR
--------------------------------------------------------------------------------

As três versões foram compiladas em ambiente Linux (WSL2).

Versao sequencial:
  gcc parser.c kmeans_seq.c -o kmeans_seq -O2 -Wall -fopenmp -lm

Versao OpenMP:
  gcc parser.c kmeans_omp.c -o kmeans_omp -O2 -Wall -fopenmp -lm

Versao CUDA:
  nvcc parser.c kmeans_cuda.cu -o kmeans_cuda -O2 -arch=sm_75 -Xcompiler -fopenmp

Observações:
- A flag -O2 (otimização) é usada nas três versões para que a comparação de
  tempo seja representativa.
- A flag -lm linka a biblioteca matemática (função sqrt, usada na normalização),
  necessária no Linux.
- A flag -fopenmp é usada também na versão sequencial porque o tempo é medido
  com a função omp_get_wtime(); ela NÃO paraleliza a versao sequencial.
- A flag -arch=sm_75 corresponde a compute capability da GTX 1650. Em outra GPU,
  ajuste este valor (ou remova a flag para usar o padrão do nvcc).

--------------------------------------------------------------------------------
6. COMO EXECUTAR
--------------------------------------------------------------------------------

Cada programa recebe o caminho do dataset como argumento e imprime o tempo de
execução do laço principal do K-Means (a leitura e a normalização NÃO entram na
medição).

Versão sequencial:
  ./kmeans_seq "household_power_consumption.txt"

Versao CUDA:
  ./kmeans_cuda "household_power_consumption.txt"

Versao OpenMP:
  O número de threads é controlado pela variavel de ambiente OMP_NUM_THREADS.
  Exemplo com 4 threads:
    OMP_NUM_THREADS=4 ./kmeans_omp "household_power_consumption.txt"

  Para reproduzir as medições de todas as configuracoes de threads:
    for t in 1 2 4 8 16 32; do
      echo "=== $t threads ==="
      for i in 1 2 3 4 5; do
        OMP_NUM_THREADS=$t ./kmeans_omp "household_power_consumption.txt"
      done
    done

--------------------------------------------------------------------------------
7. RESULTADOS E ANÁLISE DE SPEEDUP
--------------------------------------------------------------------------------

Metodologia: cada configuração foi executada 5 vezes. Os valores abaixo são a
média aritmética dessas 5 execuções. O speedup é calculado em relação à versão
sequencial (T_sequencial / T_versão).

Tempo sequencial de referência: 15.273568 s

VERSÃO OpenMP (CPU):

  Threads | Tempo medio (s) | Speedup | Eficiencia (speedup/threads)
  --------+-----------------+---------+-----------------------------
      1   |     15.670805   |  0.97x  |   97%
      2   |      8.553075   |  1.79x  |   89%
      4   |      5.360697   |  2.85x  |   71%
      8   |      4.396734   |  3.47x  |   43%
     16   |      4.061933   |  3.76x  |    -
     32   |      4.270178   |  3.58x  |    -

VERSÃO CUDA (GPU):

  Tempo medio (s) | Speedup
  ----------------+---------
      0.825374    |  18.50x

ANÁLISE:

OpenMP:
- Com 1 thread, o tempo é levemente maior que o sequencial (speedup 0,97x). Isso
  é esperado: a versão OpenMP executa com 1 thread mais o pequeno custo de
  gerenciamento da região paralela, sem nenhum ganho de paralelismo.
- De 2 a 8 threads o speedup cresce de forma consistente (escalável), o que
  confirma que a parte mais cara do algoritmo (o passo de atribuição, que é
  "Embarrassingly Parallel") se beneficia diretamente dos núcleos adicionais.
- A eficiência cai conforme o número de threads aumenta. Isso reflete a Lei de
  Amdahl: a parte sequencial do programa (sobretudo a combinação final dos
  acumuladores no passo de atualização) passa a limitar o ganho.
- A partir de 8 threads o speedup satura (16 threads: 3,76x) e com 32 threads
  chega a piorar levemente (3,58x). Isso é coerente com o hardware: a CPU possui
  apenas 4 núcleos físicos (8 threads lógicas). Além de 8 threads não há mais
  recursos de execução disponíveis, e o excesso de threads apenas adiciona custo
  de escalonamento e contenção, sem ganho real.

CUDA:
- A versão em GPU atingiu speedup de 18,5x sobre a versão sequencial, muito
  superior ao melhor resultado de CPU (3,76x). A GTX 1650, com centenas de
  núcleos CUDA, executa o passo de atribuição (uma thread por ponto, sobre ~2
  milhões de pontos) de forma massivamente paralela.
- Vale notar que a transferência dos dados (host -> device) é feita uma unica
  vez, antes do laço de iterações, de modo que ela não penaliza o tempo medido.

--------------------------------------------------------------------------------
8. NOTAS SOBRE A PARALELIZAÇÃO
--------------------------------------------------------------------------------

Passo de ATRIBUIÇÃO (ambos OpenMP e CUDA):
  É "Embarrassingly Parallel" - o cálculo de cada ponto é independente dos
  demais, e cada thread escreve em uma posição distinta do vetor de rótulos
  (labels). Não há condição de corrida. No OpenMP paraleliza-se o laço externo
  sobre os N pontos; no CUDA lança-se uma thread por ponto.

Passo de ATUALIZAÇÃO:
  Exige cuidado, pois múltiplas threads precisam somar coordenadas nos mesmos
  acumuladores (soma e contagem por cluster) - uma condição de corrida.
  - No OpenMP, usou-se reduction em array (OpenMP 4.5), que cria acumuladores
    privados por thread e os combina ao final, evitando contenção.
  - No CUDA, usou-se atomicAdd. Além disso, a atualização foi dividida em dois
    kernels (somatório e divisão), porque a divisão só pode ocorrer apos todas
    as threads terminarem o somatório, e a unica barreira de sincronização
    global entre todos os blocos em CUDA é o fim de um kernel.

Verificação de corretude:
  As três versões foram validadas comparando-se o valor do WCSS ao longo das
  iterações. Os valores coincidem até ~9 digitos significativos; diferenças
  residuais mínimas decorrem da não-associatividade da soma em ponto flutuante
  (as reduçoes paralelas somam as parcelas em ordens diferentes), o que confirma
  que as paralelizações estao corretas.

--------------------------------------------------------------------------------
9. CONCLUSÃO
--------------------------------------------------------------------------------

Ambas as versõess paralelas apresentaram speedup em relação à versão sequencial.
A versão OpenMP escalou de forma consistente até o limite de núcleos físicos da
CPU (atingindo ~3,8x), e a versao CUDA, explorando o paralelismo massivo da GPU,
alcançou o melhor desempenho geral (~18,5x).
