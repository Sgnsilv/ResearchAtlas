# ResearchAtlas

**Exploração de comunidades científicas interdisciplinares por meio de clusterização semântica e análise de grafos.**

O ResearchAtlas é um projeto de pesquisa e uma plataforma interativa desenvolvida em Python e Streamlit para investigar como a Inteligência Artificial é aplicada a diferentes áreas do conhecimento científico.

A partir de metadados da OpenAlex e métodos de aprendizado não supervisionado, investigamos padrões lexicais e semânticos, comunidades de pesquisa e possíveis conexões interdisciplinares.

> Projeto acadêmico de Aprendizagem de Máquina, desenvolvido também como portfólio técnico e científico. A presença de artigos de diferentes áreas em um cluster não comprova, por si só, interdisciplinaridade.

## Pergunta científica

**É possível identificar comunidades de pesquisa interdisciplinares a partir da similaridade semântica de artigos sobre aplicações de Inteligência Artificial e descobrir conexões entre áreas científicas distintas?**

### Áreas investigadas

- Medicina e Saúde
- Astronomia
- Biologia e Bioinformática
- Clima e Meio Ambiente
- Engenharia

**Período:** 2020 a 2025.

## Estado atual

O ResearchAtlas possui um dataset científico balanceado, embeddings semânticos BGE, um baseline lexical TF-IDF + K-Means, experimentos comparativos com K-Means, Agglomerative Clustering e HDBSCAN e um pipeline determinístico de avaliação consolidada, estabilidade por semente e concordância entre partições.

As etapas de coleta, preparação, representação textual, clusterização exploratória e consolidação quantitativa de métricas foram implementadas e testadas.

A Issue #09 caracterizou os oito clusters de K-Means BGE, sinalizou 536 candidatos exploratórios a possíveis pontes e consolidou avaliações de 56 artigos por uma pessoa e uma IA. Nove divergências de avaliação permanecem pendentes.

| Indicador | Resultado |
|---|---:|
| Artigos selecionados | 5.000 |
| Identificadores únicos | 5.000 |
| Candidatos estruturalmente válidos | 11.210 |
| Artigos por área de amostragem | 1.000 |
| Estratos área × ano preenchidos | 30/30 |
| Déficit de amostragem | 0 |
| Artigos recuperados por múltiplas áreas | 7 |
| Artigos sinalizados para revisão textual | 195 |
| Embeddings BGE | 5.000 × 384 |
| Características do baseline TF-IDF selecionado | 10.000 |
| Clusters do baseline TF-IDF selecionado | 8 |
| Algoritmos de clusterização semântica | 3 |
| Configurações com rótulos BGE preservados | 18 |
| Configurações consolidadas na avaliação (BGE + TF-IDF) | 24 |
| Pares de partições avaliados por ARI | 276 |
| Testes automatizados | 376 aprovados |

O arquivo de referência dos artigos é:

`data/processed/dataset_selected.parquet`

**SHA-256 do dataset selecionado v1:**

```text
533fe010fee10dcc87e4ec196886e8a8d9ec6e17f0f4f3d507dc0cf278c79389
```

O hash identifica a versão exata do arquivo utilizada nos experimentos. Uma nova coleta na OpenAlex não é necessariamente idêntica.

## Tecnologias

| Categoria | Tecnologias |
|---|---|
| Linguagem | Python 3.12 |
| Ambiente e dependências | uv |
| Fonte de dados | OpenAlex API |
| HTTP | HTTPX |
| Dados e armazenamento | pandas, NumPy, PyArrow, Parquet, JSON |
| Machine Learning | scikit-learn, HDBSCAN, TF-IDF, K-Means, Agglomerative Clustering |
| Representação semântica | BAAI/bge-small-en-v1.5 |
| Processamento dos embeddings | Sentence Transformers, Google Colab |
| Visualização e interface | Plotly, Streamlit, Matplotlib nos notebooks |
| Testes | pytest |
| Planejado | UMAP, análise de grafos e detecção de comunidades |

As dependências específicas de experimentos no Colab podem ser instaladas no próprio ambiente experimental. O ambiente principal utiliza as versões declaradas em `pyproject.toml` e `uv.lock`.

## Instalação

### Pré-requisitos

- Git
- uv
- Python 3.12
- Internet e chave da OpenAlex apenas para novas consultas à API

```bash
git clone https://github.com/Sgnsilv/ResearchAtlas.git
cd ResearchAtlas

uv python install 3.12
uv sync --dev
```

### Configuração da OpenAlex

Obtenha uma chave em:

https://openalex.org/settings/api

Crie o arquivo local de configuração:

```bash
cp .env.example .env
```

Preencha:

```dotenv
OPENALEX_API_KEY=sua_chave_aqui
```

Não versione o arquivo `.env` nem publique chaves de acesso.

Os comandos que consultam a API utilizam `uv run --env-file .env`.

## Estrutura do projeto

```text
ResearchAtlas/
├── app/
│   └── Home.py
│
├── src/
│   └── research_atlas/
│       ├── data/
│       │   ├── openalex.py
│       │   ├── preprocessing.py
│       │   ├── pilot.py
│       │   └── dataset.py
│       │
│       ├── analysis/
│       │   ├── eda.py
│       │   ├── audit.py
│       │   ├── composition.py
│       │   ├── representatives.py
│       │   ├── bridges.py
│       │   ├── validation_sample.py
│       │   ├── validation_agreement.py
│       │   └── interpretation.py
│       │
│       ├── features/
│       │   ├── embeddings.py
│       │   └── tfidf.py
│       │
│       ├── clustering/
│       │   └── algorithms.py
│       │
│       └── evaluation/
│           ├── metrics.py
│           ├── pipeline.py
│           ├── stability.py
│           └── export.py
│
├── notebooks/
│   ├── 01_embeddings_semanticos.ipynb
│   ├── 02_clusterizacao.ipynb
│   └── 03_baseline_tfidf_kmeans.ipynb
│
├── data/
│   ├── raw/
│   │   └── openalex_cache/
│   │
│   └── processed/
│       ├── dataset_selected.parquet
│       ├── dataset_report.json
│       │
│       ├── embeddings/
│       │   └── bge-small-en-v1.5-v1/
│       │       ├── embeddings.npy
│       │       ├── metadata.parquet
│       │       └── manifest.json
│       │
│       ├── tfidf_baseline/
│       │   └── v1/
│       │       ├── tfidf_assignments.parquet
│       │       ├── kmeans_k_sensitivity.csv
│       │       ├── tfidf_parameter_sensitivity.csv
│       │       ├── tfidf_stability.csv
│       │       ├── tfidf_final_candidates.csv
│       │       └── manifest.json
│       │
│       ├── clustering/
│       │   └── v1/
│       │       ├── cluster_assignments.parquet
│       │       ├── kmeans_metrics.csv
│       │       ├── kmeans_stability.csv
│       │       ├── agglomerative_metrics.csv
│       │       ├── hdbscan_eom_metrics.csv
│       │       ├── hdbscan_leaf_metrics.csv
│       │       └── manifest.json
│       │
│       └── evaluation/
│           └── v1/
│               ├── evaluation_metrics.csv
│               ├── seed_stability.csv
│               ├── partition_concordance.csv
│               ├── full_ari_matrix.csv
│               ├── identical_partitions.csv
│               └── manifest.json
│
├── reports/
│   ├── eda/
│   └── experiments/
│       ├── pilot_dataset.md
│       ├── final_dataset.md
│       ├── semantic_embeddings.md
│       ├── tfidf_baseline.md
│       ├── clustering_comparison.md
│       ├── evaluation_stability.md
│       └── cluster_interpretation.md
│
├── docs/
│   ├── dataset.md
│   └── methodology.md
│
├── tests/
│   ├── test_embeddings.py
│   ├── test_embedding_artifacts.py
│   ├── test_tfidf.py
│   ├── test_tfidf_artifacts.py
│   ├── test_clustering.py
│   ├── test_clustering_artifacts.py
│   ├── test_evaluation_metrics.py
│   ├── test_evaluation_pipeline.py
│   ├── test_evaluation_pipeline_artifacts.py
│   ├── test_evaluation_stability.py
│   ├── test_evaluation_stability_artifacts.py
│   ├── test_evaluation_export.py
│   └── test_evaluation_artifacts.py
│
├── .env.example
├── .gitignore
├── pyproject.toml
└── uv.lock
```

A árvore destaca os principais arquivos e diretórios. Outros módulos, testes e arquivos auxiliares não estão enumerados.

### Versionamento dos dados

O `.gitignore` ignora artefatos gerados por padrão.

Os arquivos de referência necessários à reprodução dos experimentos são adicionados explicitamente ao Git, incluindo:

- Dataset selecionado;
- Embeddings e metadados associados;
- Artefatos do baseline TF-IDF;
- Resultados de clusterização semântica;
- Artefatos consolidados de avaliação, estabilidade e concordância;
- Manifestos com parâmetros e checksums.

Caches, arquivos temporários e saídas intermediárias não são necessariamente versionados.

## Funcionalidades implementadas

### 1. Protocolo científico

O documento `docs/dataset.md` registra:

- Pergunta científica;
- Objetivos e hipóteses;
- Áreas do conhecimento;
- Critérios de inclusão e exclusão;
- Período de publicação;
- Estratégia de consulta à OpenAlex;
- Decisões metodológicas.

A definição antecipada do protocolo busca reduzir alterações arbitrárias nos critérios de coleta e análise.

### 2. Cliente OpenAlex

Implementado em:

`src/research_atlas/data/openalex.py`

Funcionalidades:

- Autenticação por variável de ambiente;
- Recuperação de artigos científicos;
- Consultas filtradas por área e termos;
- Paginação por cursor;
- Amostragem com semente;
- Retentativas para falhas HTTP;
- Tratamento de respostas;
- Persistência de dados para processamento.

### 3. Pré-processamento

Implementado em:

`src/research_atlas/data/preprocessing.py`

Operações:

- Reconstrução de resumos;
- Normalização de identificadores;
- Normalização textual;
- Validação estrutural;
- Deduplicação;
- Sinalização de possíveis problemas de qualidade textual.

A sinalização de qualidade não implica exclusão automática de artigos.

### 4. Dataset piloto

Execução:

```bash
PYTHONPATH=src uv run --env-file .env python -m research_atlas.data.pilot
```

A execução documentada produziu:

| Indicador | Resultado |
|---|---:|
| Registros brutos | 400 |
| Artigos únicos | 398 |
| Artigos sinalizados | 13 |

O piloto ajudou a identificar possíveis problemas de resumos e viés temporal associado a consultas ordenadas por relevância.

Relatório:

`reports/experiments/pilot_dataset.md`

### 5. Análise exploratória

Implementada em:

`src/research_atlas/analysis/eda.py`

Execução:

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.eda
```

A análise exploratória contempla:

- Distribuição por ano;
- Distribuição por área;
- Comprimento dos resumos;
- Alertas de qualidade textual;
- Visualizações descritivas.

A análise original foi aplicada ao dataset piloto.

### 6. Preparação da auditoria humana

Implementada em:

`src/research_atlas/analysis/audit.py`

Execução:

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.audit
```

O módulo prepara dois arquivos CSV independentes com a mesma amostra de 100 artigos, sendo 20 por área.

A auditoria contempla critérios de:

- Relevância para Inteligência Artificial;
- Pertinência à área científica;
- Qualidade do resumo;
- Consistência dos metadados.

**Estado:** amostra preparada; revisão humana pendente.

### 7. Dataset científico v1

O módulo:

`src/research_atlas/data/dataset.py`

integra consultas amostradas, validação, deduplicação, seleção estratificada, relatórios e exportação.

Exemplo de execução:

```bash
PYTHONPATH=src uv run --env-file .env python \
  -m research_atlas.data.dataset \
  --sample-size 100 \
  --target-per-area 1000 \
  --seed 42 \
  --rounds 1
```

#### Resultado da coleta de referência

Foram obtidos 11.210 candidatos estruturalmente válidos, dos quais 5.000 artigos únicos foram selecionados para o dataset v1.

| Área de amostragem | Artigos |
|---|---:|
| Medicina | 1.000 |
| Astronomia | 1.000 |
| Biologia | 1.000 |
| Clima | 1.000 |
| Engenharia | 1.000 |
| **Total** | **5.000** |

Os 30 estratos de área × ano foram preenchidos, com aproximadamente 166 ou 167 artigos por estrato.

O dataset foi deliberadamente balanceado e não representa a distribuição natural da produção científica na OpenAlex.

#### Qualidade textual

| Indicador | Artigos |
|---|---:|
| Resumo com menos de 50 palavras | 72 |
| Resumo com mais de 500 palavras | 122 |
| Conteúdo suspeito | 8 |
| Pelo menos um alerta | 195 |

Os alertas podem se sobrepor.

Distribuição por área:

| Área | Artigos sinalizados |
|---|---:|
| Medicina | 55 |
| Astronomia | 22 |
| Biologia | 81 |
| Clima | 21 |
| Engenharia | 16 |

O cache das respostas é armazenado em:

`data/raw/openalex_cache/`

Uma nova coleta sem o mesmo cache pode retornar resultados diferentes devido à evolução da OpenAlex.

Relatório:

`reports/experiments/final_dataset.md`

### 8. Embeddings semânticos — Issue #05

Foram utilizados embeddings produzidos pelo modelo:

`BAAI/bge-small-en-v1.5`

Cada um dos 5.000 artigos foi representado em um espaço vetorial de 384 dimensões.

#### Estratégia de representação

| Parâmetro | Valor |
|---|---|
| Entrada | Título + resumo |
| Limite do modelo | 512 tokens |
| Janela | 510 tokens de conteúdo + tokens especiais |
| Sobreposição | 64 tokens |
| Agregação | Média ponderada dos trechos |
| Normalização | L2 |
| Ambiente | Google Colab, GPU Tesla T4 |

Foram processados 5.678 trechos, produzindo 5.000 vetores normalizados.

A implementação reutilizável de segmentação e agregação está disponível em:

`src/research_atlas/features/embeddings.py`

#### Artefatos

```text
data/processed/embeddings/bge-small-en-v1.5-v1/
├── embeddings.npy
├── metadata.parquet
└── manifest.json
```

**SHA-256 de `embeddings.npy`:**

```text
13fe24f37622790f6d6630fbdb5e91742060f95a8d7310597d3bd98f2a7f465c
```

Exemplo de carregamento:

```python
import numpy as np
import pandas as pd

base = "data/processed/embeddings/bge-small-en-v1.5-v1"

embeddings = np.load(
    f"{base}/embeddings.npy",
    allow_pickle=False,
)

metadata = pd.read_parquet(
    f"{base}/metadata.parquet"
)

print(embeddings.shape)  # (5000, 384)
print(metadata.shape)    # (5000, 9)
```

A coluna `embedding_index` preserva a correspondência entre vetores e artigos.

**Notebook:** `notebooks/01_embeddings_semanticos.ipynb`

**Relatório:** `reports/experiments/semantic_embeddings.md`

### 9. Baseline TF-IDF + K-Means — Issue #06

Foi implementado um baseline lexical de clusterização sobre os mesmos 5.000 artigos utilizados na representação semântica BGE.

A entrada é formada pela concatenação do título e do resumo.

As áreas científicas não são utilizadas como rótulos de treinamento.

#### Configuração de referência

| Parâmetro | Valor |
|---|---|
| Vetorização | TF-IDF |
| Normalização | L2 |
| Vocabulário máximo | 10.000 características |
| ngram_range | (1, 2) |
| min_df | 3 |
| max_df | 0,95 |
| stop_words | english |
| sublinear_tf | True |
| Algoritmo | K-Means |
| k | 8 |
| random_state | 42 |
| n_init | 10 |
| Silhouette | Distância cosseno, amostra de 2.000 artigos |

A matriz inicial de TF-IDF com 20.000 características apresentou:

- 5.000 linhas;
- 20.000 colunas;
- 648.816 valores não nulos;
- Densidade de 0,6488%;
- Representação esparsa CSR.

#### Experimentos

Foram realizados:

- Variação de `k` entre 2 e 15;
- Análise de sensibilidade dos parâmetros do TF-IDF;
- Comparação entre unigramas e unigramas + bigramas;
- Comparação de tamanhos de vocabulário;
- Análise de estabilidade entre inicializações;
- Inspeção exploratória dos temas dos clusters.

A estabilidade foi avaliada com as sementes 11, 21, 42, 73 e 101.

#### Resultados

| TF-IDF 10k | Silhouette | ARI médio | Maior cluster |
|---|---:|---:|---:|
| k=5 | 0,0130 | 0,6578 | 38,64% |
| **k=8** | **0,0146** | **0,6692** | **19,52%** |
| k=13 | 0,0156 | 0,5044 | 13,68% |

O valor `k=8` foi selecionado como compromisso entre separação, estabilidade e distribuição dos agrupamentos.

Essa configuração não representa necessariamente o número verdadeiro de comunidades científicas.

A Silhouette permaneceu baixa nas configurações avaliadas.

#### Interpretação temática preliminar

| Cluster | Artigos | Tema |
|---|---:|---|
| 0 | 772 | Controle, robótica e sistemas |
| 1 | 976 | Predição climática e meteorológica |
| 2 | 140 | COVID-19 e diagnóstico |
| 3 | 424 | Diagnóstico por imagens e câncer |
| 4 | 554 | Aplicações gerais de IA na saúde |
| 5 | 883 | Deep Learning e análise de imagens |
| 6 | 631 | Galáxias e classificação astronômica |
| 7 | 620 | Genômica, proteínas e genética |

Os temas foram inferidos a partir de termos de maior peso nos centroides e inspeção de títulos representativos.

O agrupamento de artigos de diferentes áreas por vocabulário compartilhado pode indicar similaridade metodológica, sem necessariamente comprovar interdisciplinaridade.

#### Implementação

- Notebook: `notebooks/03_baseline_tfidf_kmeans.ipynb`
- Módulo: `src/research_atlas/features/tfidf.py`
- Testes: `tests/test_tfidf.py`
- Integração: `tests/test_tfidf_artifacts.py`

#### Artefatos

```text
data/processed/tfidf_baseline/v1/
├── tfidf_assignments.parquet
├── kmeans_k_sensitivity.csv
├── tfidf_parameter_sensitivity.csv
├── tfidf_stability.csv
├── tfidf_final_candidates.csv
└── manifest.json
```

Os artefatos preservam rótulos de seis configurações selecionadas, tabelas de sensibilidade, métricas e parâmetros experimentais.

O manifesto registra a versão do dataset e checksums dos arquivos.

**Relatório:** [Baseline TF-IDF + K-Means](reports/experiments/tfidf_baseline.md)

**Estado:** implementação, experimentos, testes e documentação concluídos e integrados à `dev` por meio do PR #22.

### 10. Clusterização semântica — Issue #07

Foram implementadas e comparadas três abordagens de clusterização não supervisionada utilizando os mesmos 5.000 embeddings BGE normalizados:

1. K-Means;
2. Agglomerative Clustering;
3. HDBSCAN.

O objetivo é analisar como diferentes algoritmos organizam os artigos no espaço semântico e quais diferenças surgem em relação à quantidade de clusters, distribuição dos agrupamentos e identificação de ruído.

As áreas científicas não foram utilizadas no treinamento dos algoritmos.

#### 10.1. K-Means

Foram avaliados valores de `k` entre 2 e 15.

Configuração:

- `random_state=42`;
- `n_init=10`;
- Embeddings normalizados;
- Avaliação por Silhouette com distância cosseno;
- Amostra de 2.000 artigos na Silhouette.

Resultados:

| Indicador | Resultado |
|---|---:|
| Maior Silhouette | 0,1472 |
| k da maior Silhouette | 8 |
| Menor Davies-Bouldin | 2,9904 |
| k do menor Davies-Bouldin | 9 |
| Maior Calinski-Harabasz | 361,87 |
| k do maior Calinski-Harabasz | 2 |

Os diferentes indicadores favoreceram configurações distintas.

O valor `k=8` foi mantido como candidato para análise temática.

##### Estabilidade entre inicializações

Foram avaliadas cinco sementes: 11, 21, 42, 73 e 101.

| k | ARI médio |
|---|---:|
| 5 | 0,9979 |
| 7 | 0,9471 |
| 8 | 0,8621 |
| 9 | 0,8926 |

O valor `k=5` apresentou maior consistência entre inicializações.

O ARI mede a concordância entre partições e não representa uma medida direta de interdisciplinaridade.

#### 10.2. Agglomerative Clustering

Foram comparados três métodos de ligação, mantendo oito clusters.

| Linkage | Distância | Silhouette | Maior cluster |
|---|---|---:|---:|
| Average | Cosseno | 0,1082 | 4.983 |
| Complete | Cosseno | 0,1112 | 1.008 |
| Ward | Euclidiana | 0,1142 | 949 |

A configuração Average + cosseno gerou uma partição extremamente concentrada.

A configuração Ward + euclidiana apresentou uma distribuição mais equilibrada dos artigos e a maior Silhouette entre as alternativas hierárquicas testadas.

O ARI entre Agglomerative Ward e K-Means, ambos com `k=8`, foi **0,7139**.

A configuração Ward foi mantida como principal referência hierárquica para análises posteriores.

#### 10.3. HDBSCAN

O HDBSCAN foi utilizado para investigar a identificação de comunidades densas sem exigir a definição prévia do número de clusters.

Foram avaliadas duas estratégias:

- **EOM:** Excess of Mass;
- **Leaf:** seleção de agrupamentos nas folhas da hierarquia.

Os experimentos utilizaram distância euclidiana sobre os embeddings normalizados.

##### HDBSCAN — EOM

| min_cluster_size | min_samples | Clusters | Cobertura | Ruído |
|---|---|---:|---:|---:|
| 20 | 5 | 2 | 56,80% | 43,20% |
| 20 | 10 | 8 | 22,36% | 77,64% |
| 30 | 10 | 4 | 26,84% | 73,16% |
| 50 | 5 | 6 | 26,70% | 73,30% |
| 50 | 10 | 3 | 25,96% | 74,04% |
| 100 | 5 | 4 | 25,26% | 74,74% |

A configuração (20, 5) apresentou maior cobertura, mas concentrou quase todos os artigos agrupados em um único cluster.

A configuração (50, 5) identificou seis clusters com cobertura de 26,70%.

##### HDBSCAN — Leaf

| min_cluster_size | min_samples | Clusters | Cobertura | Silhouette dos agrupados |
|---|---|---:|---:|---:|
| 20 | 5 | 18 | 16,80% | 0,2764 |
| 50 | 5 | 9 | 19,10% | 0,2471 |

A seleção Leaf produziu agrupamentos menores e mais específicos, porém com cobertura reduzida.

Os artigos marcados como `-1` são classificados como ruído pelo algoritmo.

**A classificação como ruído não significa que o artigo não possui relevância científica.**

As Silhouettes do HDBSCAN Leaf foram calculadas somente sobre os artigos agrupados, não sendo diretamente comparáveis às Silhouettes das partições completas.

#### 10.4. Comparação dos métodos

| Critério | K-Means | Agglomerative | HDBSCAN |
|---|---|---|---|
| Exige número de clusters | Sim | Sim | Não |
| Partição completa | Sim | Sim | Não necessariamente |
| Identifica ruído | Não | Não | Sim |
| Depende de densidade | Não | Não | Sim |
| Sensível a parâmetros | Sim | Sim | Sim |
| Aplicação principal explorada | Organização global | Estrutura hierárquica | Núcleos densos |

O K-Means apresentou a maior Silhouette entre as principais partições completas avaliadas.

O Agglomerative Ward ofereceu uma alternativa hierárquica, com distribuição relativamente equilibrada.

O HDBSCAN identificou subconjuntos densos, mas apresentou cobertura reduzida nas configurações testadas.

Esses resultados não estabelecem superioridade universal de um algoritmo.

#### 10.5. Interpretação temática preliminar

A inspeção exploratória dos clusters K-Means com `k=8` indicou temas relacionados a:

- Manutenção preditiva industrial;
- Estruturas moleculares e criomicroscopia;
- Astronomia e classificação de objetos celestes;
- Controle, robótica e otimização;
- Genômica e biologia molecular;
- Modelagem e previsão climática;
- Diagnóstico por imagens médicas;
- Aplicações gerais de IA na saúde.

Um dos agrupamentos apresentou artigos provenientes das cinco áreas de amostragem, com predominância de Medicina.

A presença de múltiplas áreas no mesmo cluster não constitui, isoladamente, evidência suficiente de interdisciplinaridade.

Uma amostra exploratória de 25 artigos foi preparada para revisão humana independente.

A análise temática e a avaliação de possíveis conexões interdisciplinares estão documentadas na Issue #09.

#### 10.6. Implementação

Módulo reutilizável:

`src/research_atlas/clustering/algorithms.py`

Funções disponíveis:

- `validate_embeddings()`: valida a matriz de entrada;
- `run_kmeans()`: executa K-Means;
- `run_agglomerative()`: executa Agglomerative Clustering;
- `run_hdbscan()`: executa HDBSCAN;
- `summarize_clusters()`: resume clusters, cobertura e ruído.

Exemplo:

```python
import numpy as np

from research_atlas.clustering.algorithms import (
    run_kmeans,
    run_agglomerative,
    run_hdbscan,
    summarize_clusters,
)

embeddings = np.load(
    "data/processed/embeddings/"
    "bge-small-en-v1.5-v1/embeddings.npy",
    allow_pickle=False,
)

kmeans_labels, _ = run_kmeans(
    embeddings,
    k=8,
    seed=42,
)

ward_labels, _ = run_agglomerative(
    embeddings,
    k=8,
    linkage="ward",
    metric="euclidean",
)

hdbscan_labels, _ = run_hdbscan(
    embeddings,
    min_cluster_size=50,
    min_samples=5,
    selection_method="eom",
)

print(summarize_clusters(kmeans_labels))
print(summarize_clusters(ward_labels))
print(summarize_clusters(hdbscan_labels))
```

#### 10.7. Artefatos

```text
data/processed/clustering/v1/
├── cluster_assignments.parquet
├── kmeans_metrics.csv
├── kmeans_stability.csv
├── agglomerative_metrics.csv
├── hdbscan_eom_metrics.csv
├── hdbscan_leaf_metrics.csv
└── manifest.json
```

O arquivo `cluster_assignments.parquet` preserva os rótulos de 18 configurações experimentais para os 5.000 artigos.

Os arquivos CSV registram métricas e parâmetros das execuções.

O `manifest.json` contém informações de proveniência e hashes SHA-256.

Os testes de integração verificam:

- Presença e integridade dos artefatos;
- Correspondência com os embeddings;
- Ordem dos 5.000 artigos;
- Quantidade de clusters;
- Consistência dos rótulos;
- Tratamento do ruído;
- Correspondência com as métricas exportadas.

#### 10.8. Limitações

- A exploração de hiperparâmetros não foi exaustiva.
- As métricas internas não comprovam interdisciplinaridade.
- O K-Means requer definição prévia de `k`.
- O Agglomerative depende da estratégia de ligação.
- O HDBSCAN apresentou elevada proporção de ruído em várias configurações.
- A Silhouette calculada apenas sobre artigos agrupados deve ser interpretada considerando a cobertura.
- A estabilidade entre inicializações não substitui a avaliação sob reamostragem.
- A interpretação temática demanda avaliação humana.
- O desempenho computacional não foi comparado sistematicamente.

**Notebook:** `notebooks/02_clusterizacao.ipynb`

**Relatório:** [Comparação de algoritmos de clusterização](reports/experiments/clustering_comparison.md)

**Estado:** experimentos, implementação reutilizável, artefatos, testes e documentação concluídos e integrados à `dev` por meio do PR #23.

### 11. Avaliação consolidada e estabilidade — Issue #08

Foi implementado o pipeline determinístico de avaliação interna, estabilidade entre inicializações e concordância estrutural entre partições em `src/research_atlas/evaluation/`, consolidando as **24 configurações** previamente versionadas (18 semânticas BGE e 6 lexicais TF-IDF) sem reexecutar algoritmos de clusterização.

#### Módulos implementados

- `src/research_atlas/evaluation/metrics.py`: avaliação interna com registro explícito de geometria, diagnóstico de partições inválidas ou degeneradas, amostragem determinística da Silhouette cosseno com fallback controlado e suporte a matrizes esparsas sem densificação;
- `src/research_atlas/evaluation/pipeline.py`: verificação de hashes SHA-256 e alinhamento posicional de `openalex_id`, consolidação das 24 configurações e reconciliação com os 119 valores de referência das Issues #06 e #07;
- `src/research_atlas/evaluation/stability.py`: consolidação da estabilidade entre sementes do K-Means, assinatura canônica de partições e cálculo de concordância por ARI em escopo completo (`full`) e em interseção agrupada (`grouped_intersection`);
- `src/research_atlas/evaluation/export.py`: interface explícita de exportação determinística e escrita atômica com validação pós-escrita de hashes SHA-256.

Execução reproduzível:

```bash
PYTHONPATH=src uv run python -m research_atlas.evaluation.export
```

#### Decisões metodológicas e resultados principais

- **TF-IDF esparso preservado:** matrizes `5.000 × 10.000` e `5.000 × 20.000` permanecem em formato CSR; apenas a Silhouette cosseno é calculada, registrando Davies-Bouldin e Calinski-Harabasz como ausentes (`matriz_esparsa_nao_densificada`).
- **Separação entre `full` e `grouped_only`:** as 13 partições completas (K-Means e Agglomerative) e as 11 partições parciais do HDBSCAN possuem grupos de comparabilidade distintos (`comparability_group`); Silhouettes em `grouped_only` (como `0,2764` em `hdbscan_leaf_mcs20_ms5`, com `16,80%` de cobertura) não são diretamente comparáveis às partições `full`.
- **Estabilidade entre sementes versus concordância entre partições:** `seed_stability.csv` preserva a variação entre cinco sementes do K-Means (`kmeans_k5` com `ARI médio = 0,9979` e `kmeans_k8` com `0,8621` no BGE; `tfidf_10k_k8` com `0,6692` no TF-IDF), separada da concordância estrutural entre configurações distintas em `partition_concordance.csv` (`276` pares: `249` válidos e `27` inválidos por `menos_de_2_clusters_na_intersecao`).
- **Partições completas (`13 × 13`):** `kmeans_k8` e `agglomerative_ward_k8` apresentam `ARI = 0,7139` no espaço BGE, enquanto `agglomerative_average_k8` confirma degenerescência (`99,66%` em um único cluster, `ARI ≈ 0` frente às demais configurações).
- **Interseções parciais (`grouped_intersection`):** comparações com HDBSCAN avaliam apenas artigos agrupados simultaneamente; valores altos de ARI sobre baixa cobertura (como `ARI = 1,0000` entre `hdbscan_eom_mcs30_ms10` e `hdbscan_eom_mcs50_ms10` em `25,96%` da base, ou `ARI = 0,8127` entre `kmeans_k8` e `hdbscan_leaf_mcs50_ms5` em `19,10%`) não representam concordância global.
- **Partições globalmente idênticas:** dois pares HDBSCAN produziram exatamente a mesma partição global (`hdbscan_eom_mcs20_ms5` = `hdbscan_eom_mcs30_ms5` e `hdbscan_eom_mcs50_ms10` = `hdbscan_eom_mcs100_ms10`), preservados no catálogo com identificação explícita em `identical_partitions.csv`.
- **Limitação explícita:** a estabilidade por reamostragem do corpus não foi executada nesta entrega.

#### Artefatos

```text
data/processed/evaluation/v1/
├── evaluation_metrics.csv
├── seed_stability.csv
├── partition_concordance.csv
├── full_ari_matrix.csv
├── identical_partitions.csv
└── manifest.json
```

**Relatório:** [Avaliação consolidada de métricas, estabilidade e concordância](reports/experiments/evaluation_stability.md)

**Estado:** pipeline, artefatos determinísticos, suíte de testes e documentação científica concluídos na branch da Issue #08, prontos para revisão e abertura de Pull Request para `dev`.

### 12. Interpretação e avaliação temática — Issue #09

A partição `kmeans_k8` foi interpretada com composição por estrato e campo OpenAlex, termos característicos e exemplos de artigos. Os contrastes distinguiram manutenção industrial de controle e robótica na Engenharia, e estrutura molecular de genômica na Biologia. O cluster 7 apresentou a maior mistura por área, com vocabulário de panoramas de IA em saúde, ética e educação.

A triagem encontrou **536 candidatos** (116 fortes e 420 fracos). A classe *forte* é uma hipótese pela combinação de sinais. A concordância entre a avaliadora humana e a IA foi de **31/32** itens no Bloco A e **13/24** no B, com κ de Cohen de 0,909 e 0,151, respectivamente. O registro local contém três consensos explícitos e nove pendências separadas das respostas originais.

Os módulos em `src/research_atlas/analysis/` são `composition.py` (composição), `representatives.py` (termos, artigos e tópicos), `bridges.py` (triagem), `validation_sample.py` (amostra e formulários), `validation_agreement.py` (alinhamento, métricas e divergências) e `interpretation.py` (exportação e verificação).

O pacote em [data/processed/interpretation/v1](data/processed/interpretation/v1) é limitado aos derivados revisáveis listados no [manifesto](data/processed/interpretation/v1/manifest.json). A amostra cega, a chave, as avaliações preenchidas, as justificativas e a tabela individual de candidatos ficam locais. [Resultados e limitações da Issue #09](reports/experiments/cluster_interpretation.md)

## Comparação entre TF-IDF e BGE

As Issues #06, #07 e #08 avaliaram os mesmos 5.000 artigos alinhados por `openalex_id`, permitindo contrastar representações lexicais e semânticas sob regras explícitas de comparabilidade.

| Representação | Algoritmo | k | Silhouette (cosseno) | ARI médio (sementes) | ARI estrutural (`kmeans_k8` vs `tfidf_10k_k8`) |
|---|---|---:|---:|---:|---:|
| TF-IDF 10k | K-Means | 8 | 0,0146 | 0,6692 | 0,4420 |
| BGE 384d | K-Means | 8 | 0,1472 | 0,8621 | 0,4420 |

O BGE apresentou maior estabilidade entre inicializações do K-Means, e a comparação combinatória por ARI entre as partições completas BGE e TF-IDF situou-se entre `0,2790` e `0,4686` (excluindo `agglomerative_average_k8`), indicando estrutura macrotemática parcialmente compartilhada com divergências relevantes na organização fina.

Como as representações ocupam espaços vetoriais com dimensionalidade e esparsidade distintas, **valores absolutos maiores de Silhouette não comprovam, isoladamente, superioridade científica**. A interpretação qualitativa de K-Means BGE está documentada na Issue #09.

## Testes

Execute a suíte completa:

```bash
uv run pytest -q
```

Última execução local registrada:

```text
376 passed
```

### Testes do baseline TF-IDF

```bash
uv run pytest \
  tests/test_tfidf.py \
  tests/test_tfidf_artifacts.py -v
```

### Testes da clusterização BGE

```bash
uv run pytest \
  tests/test_clustering.py \
  tests/test_clustering_artifacts.py -v
```

### Testes de avaliação, estabilidade e exportação

```bash
uv run pytest \
  tests/test_evaluation_metrics.py \
  tests/test_evaluation_pipeline.py \
  tests/test_evaluation_pipeline_artifacts.py \
  tests/test_evaluation_stability.py \
  tests/test_evaluation_stability_artifacts.py \
  tests/test_evaluation_export.py \
  tests/test_evaluation_artifacts.py -v
```

A suíte contempla:

- Cliente OpenAlex;
- Pré-processamento;
- Amostragem;
- Validação de dados;
- Embeddings;
- Baseline TF-IDF;
- K-Means;
- Agglomerative Clustering;
- HDBSCAN;
- Métricas internas, matrizes esparsas e tratamento de partições degeneradas;
- Consolidação e reconciliação de métricas, estabilidade por semente e concordância ARI;
- Escrita atômica, determinismo e integridade por SHA-256 dos artefatos;
- Alinhamento das avaliações, preservação das respostas originais, métricas de concordância e separação dos agregados públicos da chave restrita.

Os testes automatizados não dependem de novas chamadas reais à API OpenAlex.

## Dashboard científico

Na raiz do repositório, execute:

```bash
uv run streamlit run app/Home.py
```

Abra [a Home local](http://localhost:8501). O painel lê os artefatos versionados e usa o corpus integral por padrão.

- **Visão geral do recorte.** Ano de publicação (limites inclusivos), área de amostragem e cluster são combinados por interseção. Limpar os filtros restaura a seleção inicial. Uma lista de áreas ou clusters vazia produz um recorte vazio. As áreas são estratos de coleta, e as contagens descrevem o corpus amostrado. As atribuições vêm da partição `kmeans_k8`. Se estiverem indisponíveis, os gráficos por ano e área continuam disponíveis.
- **Resultados científicos publicados.** A avaliação da partição, a triagem exploratória de pontes e a concordância humano–IA conservam o escopo da v0.1.0 quando os filtros mudam. Cada agregado complementar pode ficar indisponível de forma independente. Veja os [relatórios de avaliação](reports/experiments/evaluation_stability.md) e [interpretação](reports/experiments/cluster_interpretation.md) para os protocolos e limites.

Os gráficos do recorte usam o [corpus selecionado](data/processed/dataset_selected.parquet) e as [atribuições de cluster](data/processed/clustering/v1/cluster_assignments.parquet). O contexto usa a [avaliação](data/processed/evaluation/v1/evaluation_metrics.csv), o [resumo de pontes](data/processed/interpretation/v1/bridge_summary.json) e o [resumo da validação](data/processed/interpretation/v1/validation_summary.json). A Home lê somente agregados públicos da validação.

### Publicação no Streamlit Community Cloud

As páginas Visão geral, Cluster Explorer e ML Experiments compartilham o mesmo ponto de entrada. Elas leem os artefatos públicos versionados em `data/processed/`, incluindo as coordenadas UMAP já calculadas, sem consultar a API OpenAlex. Os links para OpenAlex e DOI são referências para o leitor.

O Community Cloud executa a aplicação a partir da raiz do repositório, usa `uv.lock` para instalar as dependências e lê o tema em `.streamlit/config.toml`. Para reproduzir a instalação e iniciar o painel a partir da raiz, execute os comandos abaixo. [Organização de arquivos](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Dependências](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

```bash
uv sync --python 3.12 --locked --no-dev
uv run --no-sync streamlit run app/Home.py
```

Depois que a versão revisada estiver em `main`, abra o [Streamlit Community Cloud](https://share.streamlit.io/) com a conta GitHub que administra o repositório. Em **Create app**, selecione **Yup, I have an app** e use os seguintes parâmetros.

| Campo | Valor |
| --- | --- |
| Repositório | `Sgnsilv/ResearchAtlas` |
| Branch | `main` |
| Main file path | `app/Home.py` |
| Python version, em **Advanced settings** | `3.12` |
| Secrets | Deixar em branco |

Salve as opções, clique em **Deploy** e aguarde a instalação nos logs. Confira a visibilidade pública e abra a URL em uma sessão anônima. Navegue pelas três páginas, teste um filtro da Visão geral, selecione um artigo no Cluster Explorer e altere a representação em ML Experiments. [Publicação](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Visibilidade do aplicativo](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

Mantenha `.env`, `.streamlit/secrets.toml`, dados brutos e planilhas individuais de validação fora do Git. A fonte dos metadados é a OpenAlex, que disponibiliza seus dados sob CC0. Os artigos vinculados podem ter termos próprios conforme sua publicação de origem. [Licenças na OpenAlex](https://help.openalex.org/data/licenses/)

## Reprodutibilidade

As etapas experimentais utilizam versões identificáveis dos dados e parâmetros explícitos.

### Dataset

O dataset v1 possui 5.000 artigos selecionados, identificados por SHA-256.

A ordem dos registros é preservada para garantir a correspondência entre textos, embeddings e agrupamentos.

### Embeddings

A representação BGE possui:

- Modelo identificado;
- 384 dimensões;
- Normalização L2;
- Estratégia de segmentação documentada;
- Manifesto;
- Hash SHA-256.

### Baseline TF-IDF

Os experimentos preservam:

- Parâmetros do vetorizador;
- Sementes;
- Quantidade de clusters;
- Métricas;
- Rótulos das configurações selecionadas;
- Manifesto e checksums.

As matrizes TF-IDF são mantidas em formato esparso CSR.

### Clusterização semântica

Os experimentos da Issue #07 preservam:

- Identificação dos embeddings;
- Parâmetros dos algoritmos;
- Configurações avaliadas;
- Rótulos por artigo;
- Métricas;
- Cobertura e ruído;
- Manifesto e checksums.

Os notebooks documentam as execuções experimentais realizadas no Google Colab.

### Avaliação consolidada e concordância

Os artefatos da Issue #08 (`data/processed/evaluation/v1/`) preservam:

- `run_id` determinístico derivado por SHA-256 do payload canônico (sem timestamps variáveis);
- Hashes SHA-256 dos 16 insumos consumidos e dos 5 CSVs exportados;
- Protocolo de geometria e amostragem da Silhouette (`metric="cosine"`, `sample_size=2000`, `seed=42`);
- Separação explícita entre escopos `full`, `grouped_only` e `grouped_intersection`.

### Interpretação de clusters

Verifique os hashes dos insumos públicos e das saídas consolidadas:

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.interpretation --verify
```

A verificação pública confere o pacote e os insumos por SHA-256. Para reproduzir a consolidação, use a amostra histórica já arquivada e a tabela de candidatos nos caminhos descritos no [relatório](reports/experiments/cluster_interpretation.md). Execute o consolidador com `--output-dir` apontando para um diretório novo. Para recalcular a concordância com as decisões registradas, passe o CSV local de divergências a `validation_agreement --consensus-csv` e informe um diretório novo de saída.

O módulo `validation_sample` implementa o protocolo de **novas amostras**. Gere 32 bytes binários com um gerador criptograficamente seguro e guarde o arquivo com acesso restrito, fora do controle de versão. Use um segredo diferente por rodada e preserve-o localmente para repetir a mesma rodada com os mesmos insumos.

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.validation_sample \
  --secret-file /caminho/privado/segredo.bin
```

O destino padrão de novas amostras é `data/processed/interpretation/validation/v2/`. O segredo é obrigatório e permanece fora do manifesto. A chave, os parâmetros e o gerador da amostra histórica ficam sob guarda local. A reprodução pública da metodologia permite novas amostras e a verificação dos agregados arquivados. A reprodução exata da seleção e da concordância histórica requer o acervo local.

### Verificação de integridade

É possível verificar a versão do dataset com:

```bash
sha256sum data/processed/dataset_selected.parquet
```

A versão dos embeddings com:

```bash
sha256sum \
  data/processed/embeddings/\
bge-small-en-v1.5-v1/embeddings.npy
```

E os artefatos consolidados de avaliação com:

```bash
sha256sum data/processed/evaluation/v1/*
```

Novas coletas, mudanças no pré-processamento, alterações de dependências e diferentes configurações de execução podem produzir resultados distintos.

## Limitações científicas

O ResearchAtlas é uma investigação exploratória baseada em aprendizado não supervisionado.

As seguintes limitações devem ser consideradas:

1. A categorização temática da OpenAlex pode apresentar imprecisões.
2. A presença de termos relacionados à IA não garante aplicação efetiva de IA.
3. A avaliação da Issue #09 compara uma pessoa e uma IA em uma amostra dirigida de títulos e resumos. A generalização para o corpus e a concordância entre avaliadores humanos permanecem em aberto.
4. O dataset é artificialmente balanceado por área e ano.
5. Alertas de qualidade textual não foram utilizados como critérios automáticos de exclusão.
6. O TF-IDF depende de características lexicais e pode agrupar artigos por vocabulário metodológico compartilhado.
7. Embeddings semânticos podem preservar similaridades não relacionadas à interdisciplinaridade.
8. Algoritmos de clusterização apresentam comportamentos distintos diante de parâmetros e distribuições dos dados.
9. A presença de artigos de diferentes áreas em um cluster não comprova interdisciplinaridade.
10. A avaliação de estabilidade contemplou apenas sementes de inicialização do K-Means; a estabilidade sob reamostragem do corpus não foi executada.
11. Valores de Silhouette em espaços vetoriais distintos ou em escopo `grouped_only` não são diretamente equivalentes, e valores de ARI sobre interseções parciais não representam concordância global.
12. Métricas internas e concordância estrutural não substituem inspeção científica ou validação humana.
13. A busca de hiperparâmetros realizada não foi exaustiva.

As conclusões devem ser interpretadas como hipóteses e evidências exploratórias, não como demonstrações definitivas de comunidades científicas interdisciplinares.

## Próximas etapas

### Pendências da Issue #09

Revisar o pacote antes do versionamento. O encerramento mantém as nove divergências sem consenso como pendentes. As planilhas e decisões individuais têm guarda local.

### Etapas posteriores

- Visualização de embeddings em baixa dimensão;
- Construção de grafos de similaridade;
- Análise de comunidades;
- Investigação temporal;
- Desenvolvimento de dashboards interativos;
- Integração das descobertas à interface Streamlit;
- Consolidação do relatório científico final.

## Organização do desenvolvimento

O projeto utiliza Git e GitHub com branches por issue.

### Branches

- `main`: versão estável;
- `dev`: integração das funcionalidades;
- Branches específicas para desenvolvimento das issues.

### Commits

As mensagens seguem o padrão Conventional Commits, com descrições em português.

Exemplos:

```text
feat: implementa algoritmos de clusterizacao semantica

data: adiciona resultados de referencia da clusterizacao

docs: documenta comparacao dos algoritmos de clusterizacao
```

### Fluxo de desenvolvimento

1. Criar branch a partir de `dev`.
2. Implementar e testar.
3. Versionar artefatos de referência necessários.
4. Documentar os experimentos.
5. Executar a suíte completa de testes.
6. Abrir Pull Request para `dev`.
7. Revisar e integrar.
8. Manter `main` como referência estável.

## Fonte científica

**OpenAlex:** https://openalex.org/

Os dados são utilizados conforme as condições de acesso e o protocolo científico documentado no repositório.

---

**Status:** dados e modelos das Issues #05–#08 preservados e interpretação da Issue #09 consolidada para revisão, com nove divergências de avaliação pendentes.
