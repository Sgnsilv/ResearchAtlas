# Metodologia — ResearchAtlas

## Objetivo

Investigar, de forma exploratória e reproduzível, possíveis comunidades científicas e pontes interdisciplinares em artigos sobre aplicações de Inteligência Artificial, sem utilizar áreas científicas como rótulos de treinamento.

## Dataset de referência

- **Fonte:** OpenAlex. [Protocolo de coleta e seleção](dataset.md)
- **Período:** 2020–2025
- **Amostra selecionada (v1):** `5.000` artigos únicos (`1.000` por área em `30` estratos área × ano)
- **Áreas:** Medicina, Astronomia, Biologia, Clima/Meio Ambiente e Engenharia

As cinco áreas são estratos de amostragem. Os 30 estratos área × ano organizam a seleção do corpus. As proporções da amostra descrevem esse desenho e não estimam a distribuição da produção científica na OpenAlex.

## Representações e algoritmos

| ID | Representação | Algoritmo | Estado |
|---|---|---|---|
| E1 | TF-IDF esparso CSR (`10k` e `20k`, L2) | K-Means | Implementado (Issue #06) |
| E2 | `BAAI/bge-small-en-v1.5` (`384d`, L2) | K-Means | Implementado (Issue #07) |
| E3 | `BAAI/bge-small-en-v1.5` (`384d`, L2) | HDBSCAN (`eom` e `leaf`) | Implementado (Issue #07) |
| E4 | `BAAI/bge-small-en-v1.5` (`384d`, L2) | Agglomerative (`average`, `complete`, `ward`) | Implementado (Issue #07) |
| E5 | Grafo de citações | Detecção de comunidades com Leiden | Extensão opcional pós-MVP ([Issue #13](https://github.com/Sgnsilv/ResearchAtlas/issues/13)) |

## Protocolo de avaliação e concordância (Issue #08)

1. **Geometria e esparsidade:**
   - Silhouette calculada com distância cosseno (`sample_size=2000`, `seed=42`, ou cálculo exato quando `n_evaluated <= 2000`).
   - Davies-Bouldin e Calinski-Harabasz calculados em geometria euclidiana apenas sobre embeddings densos BGE.
   - Matrizes TF-IDF não são densificadas; DB e CH permanecem ausentes com justificativa estruturada (`matriz_esparsa_nao_densificada`).
2. **Escopo e comparabilidade:**
   - `full` avalia o corpus integral. Em `grouped_only`, cada configuração HDBSCAN exclui seus próprios artigos rotulados como ruído (`-1`). Leia as métricas junto com o número de artigos agrupados, a cobertura e a proporção de ruído. Configurações distintas podem excluir artigos diferentes.
   - Valores absolutos de Silhouette obtidos em espaços vetoriais distintos (BGE `384d` versus TF-IDF esparso) não comprovam superioridade científica.
3. **Estabilidade versus concordância por ARI:**
   - **Estabilidade por semente (`seed_initialization`):** ARI entre execuções do K-Means com sementes distintas (`11, 21, 42, 73, 101`) sobre o mesmo espaço e `k`.
   - **Concordância estrutural entre partições:** ARI entre algoritmos, hiperparâmetros ou representações distintas (`cross_algorithm`, `cross_representation`, `hyperparameter_sensitivity`) sobre artigos alinhados por `openalex_id`.
   - **Interseção agrupada (`grouped_intersection`):** quando há ruído (`-1`), o ARI é restrito aos artigos agrupados por ambas as partições e reportado junto à cobertura da interseção; interseções com menos de `2` clusters em qualquer lado são marcadas como inválidas (`menos_de_2_clusters_na_intersecao`), e ARI elevado em baixa cobertura não indica concordância global.
   - **Estabilidade sob reamostragem:** não executada nesta etapa, permanecendo registrada como limitação metodológica.
4. **Validação científica:**
   - Coocorrência de múltiplas áreas de amostragem em um mesmo cluster e valores favoráveis de métricas internas não comprovam interdisciplinaridade; a interpretação temática e a avaliação de uma amostra estão documentadas na Issue #09.

## Projeção visual no Cluster Explorer

O UMAP projeta os embeddings BGE em duas dimensões. O mapa mantém as coordenadas ao trocar a partição, cujos rótulos são produzidos no espaço de origem. As distâncias globais, a densidade e a separação visual podem mudar com a projeção. A proximidade entre pontos orienta a inspeção de artigos. As métricas internas e a triagem de pontes usam os espaços e protocolos descritos nas etapas científicas. [Manifesto da projeção](../data/processed/projections/bge-umap-v1/manifest.json)

## Protocolo de interpretação e validação (Issue #09)

1. **Artefatos e partição.** Usar o corpus v1, os embeddings BGE e as atribuições alinhadas por ID, com verificação por SHA-256. Interpretar `kmeans_k8`. Usar Ward k=8 e K-Means k=5 como verificações auxiliares da discordância de área. Considerar HDBSCAN e TF-IDF como referências da Issue #08 com seus escopos e coberturas.
2. **Composição e temas.** Resumir área de amostragem e campo OpenAlex do tópico primário separadamente por contagens, pureza, entropia normalizada, número efetivo e enriquecimento. Sinalizar a mistura por área quando houver uma minoria com pelo menos 10 artigos e 10% do cluster. Selecionar exemplos por cosseno ao centróide, sorteio com semente 42 e cosseno entre artigos de áreas minoritárias. Aplicar log-odds com regularização Dirichlet aos unigramas e bigramas de título e resumo (`min_df=5`, presença binária e força do prior 500). Tabular tópicos primários e secundários separadamente. Os nomes temáticos são provisórios.
3. **Triagem de pontes.** S1 indica discordância entre o estrato de coleta e a área dominante em `kmeans_k8` e em pelo menos uma partição auxiliar. S2 exige pelo menos 40% dos 15 vizinhos cosseno de outras áreas. S1 ou S2 habilita a candidatura. S3 qualifica a classe exploratória *forte* quando pelo menos dois campos de tópicos OpenAlex atingem o corte de score. O corte de 0,10 foi adotado após examinar 0,50. Registrar a sensibilidade a 0,20 e 0,50. S1 e S2 compartilham o espaço BGE e os estratos. S3 é uma classificação automática externa. Os sinais servem à triagem qualitativa.
4. **Amostragem e avaliação.** Selecionar 32 itens para coerência temática, dois centrais e dois sorteados entre os restantes de cada cluster, e 24 para possíveis pontes, com 12 candidatos fortes e 12 controles sem sinais. Priorizar pares de áreas distintos e exemplos fora do cluster 7. Parear controles por área e ano, com diferença de ano ou ausência de par registradas quando necessário. Entregar os mesmos itens em ordens independentes e determinísticas, por ID cego. Manter os rótulos experimentais e a identificação dos pares na chave restrita. O tema provisório aparece apenas para a avaliação de coerência.
5. **Concordância e adjudicação.** Alinhar as respostas originais de uma avaliadora humana e uma IA por `review_id`. Calcular por bloco a concordância exata e κ de Cohen incluindo `indeterminado`, e κ ponderado linear sobre os pares ordinais. Registrar consensos em arquivo separado, com as demais divergências pendentes. Divulgar os agregados e exemplos de representantes fora da amostra. Preservar chave, planilhas e justificativas individuais sob guarda local.

O relatório documenta os contrastes temáticos, a sensibilidade da triagem e os limites da avaliação humano–IA. O protocolo descreve esta amostra e mantém como hipóteses as possíveis pontes. [Relatório da Issue #09](../reports/experiments/cluster_interpretation.md)

### Cegamento e reprodutibilidade

A entrega pública descreve as regras de seleção e permite verificar os agregados por SHA-256. A amostra histórica, sua chave, os parâmetros específicos da seleção e as avaliações originais permanecem no acervo local. A consolidação relê as avaliações preservadas.

Para novas rodadas, o gerador exige um arquivo externo com 32 bytes aleatórios. HMAC-SHA-256 deriva fluxos distintos para os sorteios, a ordem de cada planilha e identificadores pseudônimos. Os desempates entre candidatos de prioridade equivalente também usam um fluxo derivado do segredo. O mesmo segredo e os mesmos insumos permitem repetir uma rodada. O arquivo e o valor do segredo ficam sob guarda local, fora do manifesto. A seleção dos artigos centrais e os temas provisórios são parte do método divulgado.

## Infraestrutura e reprodutibilidade

- Python `3.12` com `uv`, `uv.lock`, testes em pytest e lint em Ruff
- Google Colab (GPU T4) para geração de embeddings e cadernos exploratórios
- Artefatos versionados com manifestos determinísticos e verificação por SHA-256
- Streamlit para visualização interativa dos artefatos versionados. [Arquitetura](architecture.md) · [Comandos de reprodução](experiments.md#reprodutibilidade)
