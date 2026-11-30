# Arquitetura do ResearchAtlas

O ResearchAtlas separa a produção dos resultados científicos da sua exposição no Streamlit. O painel carrega os artefatos de referência de `data/processed/` e aplica filtros e transformações de apresentação sobre esses dados.

```mermaid
flowchart LR
    A["OpenAlex"] --> B["Coleta, pré-processamento e corpus v1"]
    B --> C["Embeddings BGE"]
    B --> D["TF-IDF esparso"]
    C --> E["K-Means, Agglomerative e HDBSCAN"]
    D --> F["K-Means"]
    E --> G["Avaliação, estabilidade e interpretação"]
    F --> G
    C --> U["Projeção UMAP 2D"]
    B --> H["Artefatos públicos versionados"]
    G --> H
    U --> H
    E --> H
    F --> H
    H --> I["Streamlit · três páginas"]
```

## Processamento científico

1. **Coleta e corpus.** `data/` no pacote Python reúne o cliente OpenAlex, o pré-processamento, o piloto e a seleção da amostra v1. A coleta consulta a API e pode registrar cache local. A limpeza reconstrói resumos, normaliza identificadores, deduplica e aplica os critérios do [protocolo do dataset](dataset.md).
2. **Representações e partições.** `features/` reúne o processamento de embeddings BGE e TF-IDF. Os notebooks registram a geração de embeddings no Colab, o baseline TF-IDF + K-Means e a comparação dos agrupamentos BGE. `clustering/` implementa os algoritmos utilizados sobre BGE. Cada conjunto de resultados publicado preserva rótulos por artigo e parâmetros de referência. [Notebooks](../notebooks/) · [Detalhes dos experimentos](experiments.md)
3. **Avaliação e interpretação.** `evaluation/` lê as partições existentes, reconstrói as matrizes TF-IDF esparsas para calcular métricas e consolida estabilidade por semente e concordância ARI. `analysis/` reúne EDA, composição e interpretação temática, triagem de possíveis pontes e consolidação da avaliação humano–IA. Os insumos privados da avaliação histórica permanecem sob guarda local. [Metodologia](methodology.md)
4. **Projeção visual.** `projections/umap.py` gera coordenadas 2D dos embeddings BGE com a dependência opcional `umap-learn`. O mapa reutiliza essas coordenadas para as partições da interface. As métricas publicadas são calculadas em seus espaços de representação de origem.

## Leitura e apresentação

O ponto de entrada [`app/Home.py`](../app/Home.py) configura o layout, carrega o CSS e registra as páginas com `st.navigation`. Os scripts em [`app/`](../app/) montam a interface e os gráficos Plotly. Os módulos `*_loaders.py` de [`dashboard/`](../src/research_atlas/dashboard/) leem e validam os dados. `transforms.py`, `explorer_transforms.py` e `experiments_transforms.py` aplicam recortes e preparam as tabelas e séries para apresentação.

| Página | Entrada e artefatos principais | Comportamento com arquivos ausentes ou inválidos |
| --- | --- | --- |
| **Visão geral** | `Home.py` e `components.py` leem o corpus, a partição `kmeans_k8` e os agregados científicos aplicáveis. | A ausência de atribuições mantém disponíveis os gráficos por ano e área se o corpus for válido. Agregados complementares podem ficar indisponíveis de forma independente. |
| **Cluster Explorer** | `Cluster_Explorer.py` e `explorer_components.py` combinam metadados, rótulos BGE e coordenadas UMAP. | Corpus, atribuições ou projeção indisponíveis geram aviso, e a página suspende a renderização do mapa. |
| **ML Experiments** | `ML_Experiments.py` e `experiments_components.py` leem os manifestos e tabelas de avaliação, estabilidade, concordância e sensibilidade disponíveis. | Falha em insumo essencial suspende a página. A ausência de tabelas suplementares pode deixar indisponível apenas a seção correspondente. |

Os carregadores resolvem a raiz pelo caminho dos módulos, restringem os arquivos a listas explícitas e validam, conforme o contrato de cada pacote, caminhos, esquema, versões, hashes SHA-256 e alinhamento por `openalex_id`. A interface usa `st.cache_data` com limites de entradas e chaves que incluem tamanho e tempo de modificação dos arquivos relevantes. Os controles e a seleção de artigos são mantidos na sessão do Streamlit. As transformações do dashboard trabalham sobre dados carregados, enquanto os comandos científicos geram ou verificam os artefatos separadamente.

## Ambiente hospedado

O Community Cloud usa Python 3.12, detecta o `uv.lock` na raiz e aplica o tema em `.streamlit/config.toml`. O aplicativo serve as três páginas sem chave OpenAlex e usa as coordenadas UMAP já exportadas. As rotinas de coleta, geração de embeddings e ajuste dos algoritmos permanecem no ambiente experimental. [Organização de arquivos no Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Parâmetros de publicação](../README.md#publicação-no-streamlit-community-cloud)

O serviço impõe limites de CPU, memória e armazenamento. O pico local da auditoria da Issue #17 foi de aproximadamente 435 MiB durante a navegação nas três páginas em sessões sequenciais. Essa medição descreve o teste local. O consumo com usuários simultâneos depende do ambiente hospedado e das sessões ativas. [Limites do Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)
