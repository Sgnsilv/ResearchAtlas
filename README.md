# ResearchAtlas

**[Abrir o aplicativo público](https://researchatlas.streamlit.app)**

O ResearchAtlas é um projeto acadêmico de Aprendizagem de Máquina e um portfólio técnico sobre aplicações de inteligência artificial em publicações científicas. O painel explora agrupamentos lexicais e semânticos em 5.000 artigos da OpenAlex, publicados de 2020 a 2025.

[Guia de uso](#como-usar-o-painel) · [Execução local](#executar-localmente) · [Arquitetura](docs/architecture.md) · [Metodologia](docs/methodology.md) · [Experimentos](docs/experiments.md) · [Relatórios](reports/README.md)

## Como usar o painel

| Página | O que explorar |
| --- | --- |
| **Visão geral** | Filtre por ano, área de amostragem e cluster de referência `kmeans_k8`. Os filtros se combinam por interseção, e o botão de limpeza restaura o corpus integral. Os agregados científicos publicados mantêm seu escopo quando o recorte muda. |
| **Cluster Explorer** | Explore o mapa UMAP dos embeddings BGE. Troque a família e a configuração de agrupamento, filtre por ano, área e rótulo, altere as cores ou oculte o ruído do HDBSCAN. Selecione um ponto ou busque um artigo para ver seus detalhes. As coordenadas ficam fixas ao trocar a partição. |
| **ML Experiments** | Alterne entre BGE e TF-IDF e escolha família e configuração de foco. Consulte métricas, sensibilidade a hiperparâmetros, estabilidade por semente e concordância ARI, com indicação do escopo e da cobertura das comparações. |

As três páginas são servidas por [`app/Home.py`](app/Home.py). A navegação usa artefatos versionados e funciona sem credenciais da OpenAlex. Os links para OpenAlex e DOI são referências para o leitor.

## Estado do projeto

O corpus tem **5.000 artigos únicos**, com 1.000 por área de amostragem (Medicina e Saúde, Astronomia, Biologia e Bioinformática, Clima e Meio Ambiente, Engenharia) e 30 estratos área × ano preenchidos. O pipeline preserva embeddings BGE de 384 dimensões, o baseline esparso TF-IDF + K-Means, rótulos de K-Means, Agglomerative Clustering e HDBSCAN, e 24 configurações consolidadas na avaliação. Os manifestos registram parâmetros, insumos e hashes das saídas. [Protocolo de coleta](docs/dataset.md) · [Avaliação e estabilidade](reports/experiments/evaluation_stability.md)

- **Amostragem e mapas.** O balanceamento por área e ano descreve o desenho amostral. UMAP é uma projeção visual 2D dos embeddings e suas distâncias e densidades dependem da projeção.
- **Métricas e cobertura.** A Silhouette entre espaços diferentes ou entre partições `full` e `grouped_only` tem escopos distintos. Leia as métricas do HDBSCAN junto com a cobertura e a proporção de ruído. Em interseções parciais, o ARI descreve apenas os artigos considerados.
- **Interpretação.** A triagem da Issue #09 identificou 536 candidatos exploratórios a possíveis pontes. A mistura de áreas orienta a inspeção qualitativa. A concordância humano–IA foi medida em 56 itens de uma amostra dirigida, com nove divergências pendentes após os consensos registrados. [Interpretação e limitações](reports/experiments/cluster_interpretation.md)

As extensões opcionais pós-MVP são o [grafo de citações e detecção de comunidades com Leiden (#13)](https://github.com/Sgnsilv/ResearchAtlas/issues/13) e a [análise de evolução temporal (#14)](https://github.com/Sgnsilv/ResearchAtlas/issues/14). Os gráficos anuais atuais têm finalidade descritiva.

## Executar localmente

Use Git, Python 3.12 e `uv`. A instalação baixa as dependências do lockfile. Execute os comandos na raiz do repositório.

```bash
git clone https://github.com/Sgnsilv/ResearchAtlas.git
cd ResearchAtlas
uv python install 3.12
uv sync --locked --no-dev
uv run --no-sync streamlit run app/Home.py
```

Abra a URL local mostrada no terminal, normalmente `http://localhost:8501`. O painel lê a projeção e os resultados publicados. A instalação de desenvolvimento também pode iniciar o painel com `uv sync --locked` e `uv run streamlit run app/Home.py`.

## Desenvolvimento e CI

```bash
uv sync --locked --dev
uv run ruff check .
uv run pytest -q
```

O [workflow de CI](.github/workflows/ci.yml) usa Python 3.12, instala pelo lockfile e executa Ruff e pytest em pushes para `dev` e `main` e em PRs que têm essas branches como destino. A execução verde de referência em `dev` registrou **655 aprovados e 1 ignorado**. O teste ignorado executa o gerador UMAP do grupo opcional `projection`. [GitHub Actions](https://github.com/Sgnsilv/ResearchAtlas/actions/runs/46334155737)

Use `dev` para integração, com branches por issue e PRs revisados. A `main` é a versão estável usada na publicação. As mensagens de commit seguem Conventional Commits.

## Reprodução científica

1. **Inspecionar e verificar.** O painel e os verificadores usam o corpus e os artefatos versionados. Os manifestos documentam versões, parâmetros e hashes. O guia de experimentos descreve como verificar o pacote público de interpretação.
2. **Recalcular.** Os notebooks registram as execuções de embeddings, clusterização e TF-IDF. Use o ambiente experimental descrito em cada notebook. Para comandos que aceitam `--output-dir`, escreva em um diretório novo, fora dos caminhos versionados. Execute comandos com caminhos fixos em uma cópia de trabalho separada.
3. **Reproduzir a avaliação histórica.** A verificação pública cobre os agregados. Repetir exatamente a seleção e a consolidação históricas depende da amostra e das avaliações originais sob guarda local.

O grupo `projection` é opcional. Instale-o com `uv sync --locked --group projection` para gerar novas coordenadas ou exercitar o gerador. O painel usa as coordenadas UMAP publicadas. [Reprodução da projeção](docs/experiments.md#projeção-umap-opcional) · [Ambiente experimental e novas coletas](docs/experiments.md#ambiente-experimental)

## Estrutura do repositório

| Caminho | Conteúdo |
| --- | --- |
| [`app/`](app/) | Três páginas Streamlit, componentes compartilhados e CSS |
| [`src/research_atlas/data/`](src/research_atlas/data/) | Cliente OpenAlex, pré-processamento e construção do corpus |
| [`features/`](src/research_atlas/features/) e [`clustering/`](src/research_atlas/clustering/) | Representações textuais e algoritmos de agrupamento |
| [`evaluation/`](src/research_atlas/evaluation/) e [`analysis/`](src/research_atlas/analysis/) | Métricas, estabilidade, interpretação e validação |
| [`projections/`](src/research_atlas/projections/) e [`dashboard/`](src/research_atlas/dashboard/) | Exportação UMAP, carregadores e transformações do painel |
| [`data/processed/`](data/processed/) | Corpus, embeddings, rótulos, coordenadas, agregados e manifestos públicos |
| [`notebooks/`](notebooks/), [`docs/`](docs/) e [`reports/`](reports/) | Cadernos, documentação e relatórios científicos |
| [`tests/`](tests/), [`ci.yml`](.github/workflows/ci.yml) e [`config.toml`](.streamlit/config.toml) | Testes, automação e tema |

## Publicação no Streamlit Community Cloud

Acesse o [ResearchAtlas publicado](https://researchatlas.streamlit.app). Para configurar a aplicação no Community Cloud, use os parâmetros abaixo e deixe **Secrets** em branco. O serviço inicia na raiz do repositório, detecta `uv.lock` e lê o tema em `.streamlit/config.toml`. [Instruções de publicação](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependências](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

| Campo | Valor |
| --- | --- |
| Repositório | `Sgnsilv/ResearchAtlas` |
| Branch | `main` |
| Main file path | `app/Home.py` |
| Python, em **Advanced settings** | `3.12` |
| URL | [researchatlas.streamlit.app](https://researchatlas.streamlit.app) |

Em **Create app**, selecione a opção para usar um app existente, informe os parâmetros e salve a versão do Python antes de clicar em **Deploy**. Confira os logs e a visibilidade. Abra a URL sem login e navegue pelas três páginas. [Visibilidade do aplicativo](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## Fontes, licença e publicação de dados

- A OpenAlex disponibiliza seus dados sob CC0. Os artigos vinculados podem ter termos próprios conforme a publicação de origem. [Licenças na OpenAlex](https://help.openalex.org/data/licenses/)
- Os embeddings de referência foram gerados com `BAAI/bge-small-en-v1.5`, do Beijing Academy of Artificial Intelligence. A licença MIT consta na ficha do modelo. [Ficha do modelo](https://huggingface.co/BAAI/bge-small-en-v1.5)
- O repositório é público e atualmente não declara licença própria.
- Versione apenas os artefatos públicos necessários à leitura e à verificação. Mantenha fora do Git `.env`, `.streamlit/secrets.toml`, dados brutos, tabelas individuais de candidatos, chaves cegas, avaliações preenchidas e justificativas. O pacote público inclui agregados de validação e exemplos de representantes fora da amostra avaliada. [Política e limites da publicação científica](reports/experiments/cluster_interpretation.md)
