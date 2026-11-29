# Interpretação de clusters e investigação de possíveis pontes — Issue #09

## Corpus e metodologia

A análise reutiliza os 5.000 artigos de 2020–2025, os embeddings BGE normalizados e as atribuições preservadas nas Issues #05–#08. O corpus tem 1.000 artigos por área de amostragem. Os carregadores conferem hashes, ordem dos embeddings e correspondência de IDs e áreas. Foram calculados resumos sobre as partições existentes.

A referência é `kmeans_k8`, com cobertura integral e Silhouette cosseno de 0,1472 na avaliação da Issue #08. Ward k=8 (ARI 0,7139 com a referência) e K-Means k=5 foram usados para verificar a persistência da discordância de área. TF-IDF k=8 é uma referência lexical da avaliação anterior. Os núcleos HDBSCAN EOM e Leaf cobrem, respectivamente, 26,7% e 19,1% do corpus e ficam como contexto da avaliação anterior. [Avaliação das partições](evaluation_stability.md)

O estrato de amostragem resulta da estratégia de busca. A composição também foi calculada pelo campo OpenAlex do tópico primário, uma classificação automática. As duas dimensões são resumidas separadamente por contagens, pureza (a maior participação), entropia de Shannon normalizada, número efetivo de categorias e enriquecimento em relação ao corpus. Na área de amostragem, a presença de uma minoria com pelo menos 10 artigos e 10% do cluster sinaliza mistura exploratória.

Os representantes foram selecionados por similaridade cosseno à média normalizada dos embeddings do cluster (até cinco), sorteio com semente 42 (até três) e proximidade ao centróide entre artigos de áreas minoritárias (até dois). Um artigo pode satisfazer vários critérios. Os termos usam log-odds regularizado com prior de Dirichlet de força 500, unigramas e bigramas, presença por documento, `min_df=5`, mínimo de três documentos no cluster e stop words em inglês. Cada cluster é contrastado com o restante do corpus. Contrastes específicos usam apenas os documentos do par e o prior do corpus. Os tópicos primários e secundários do OpenAlex são tabulados separadamente. [Protocolo](../../docs/methodology.md)

## Caracterização dos oito clusters

| Cluster | Artigos | Área dominante | Pureza por área | Entropia por área | Tema provisório |
|---:|---:|---|---:|---:|---|
| 0 | 522 | Engenharia | 94,3% | 0,184 | Diagnóstico de falhas e manutenção industrial |
| 1 | 352 | Biologia | 86,4% | 0,345 | Estrutura molecular e microscopia eletrônica |
| 2 | 889 | Astronomia | 98,7% | 0,049 | Observação e caracterização de objetos astronômicos |
| 3 | 473 | Engenharia | 90,7% | 0,251 | Controle, robótica e sistemas autônomos |
| 4 | 654 | Biologia | 91,0% | 0,218 | Genética e genômica |
| 5 | 993 | Clima | 94,2% | 0,166 | Previsão climática e sensoriamento ambiental |
| 6 | 718 | Medicina | 94,4% | 0,152 | Diagnóstico clínico e imagens médicas |
| 7 | 399 | Medicina | 63,9% | 0,702 | Panoramas de IA em saúde, ética e educação |

O cluster 7 foi o único a atingir o sinal de mistura por área. Ele reúne 255 artigos de Medicina, 55 de Biologia, 40 de Engenharia, 30 de Astronomia e 19 de Clima. A participação de Engenharia, 40 de 399, está próxima do corte de 10%. Pelo OpenAlex, Medicina é o campo primário de 45,1% dos itens do grupo, seguida por Ciências Sociais (11,3%) e Ciência da Computação (10,5%). [Composição completa](../../data/processed/interpretation/v1/cluster_composition.csv)

### Termos e exemplos públicos

| Cluster | Dez termos mais característicos em ordem | Exemplo e similaridade ao centróide |
|---:|---|---|
| 0 | fault, industrial, manufacturing, maintenance, equipment, industry, experimental, vibration, mechanical, production | Detecção de anomalias em máquinas industriais com autoencoder (0,899). [OpenAlex](https://openalex.org/W4313891026) |
| 1 | protein, electron, structure, structural, microscopy, transmission, electron microscopy, scanning, protein structure, biological | Classificação de estruturas macromoleculares em tomogramas crioeletrônicos (0,919). [OpenAlex](https://openalex.org/W3099589024) |
| 2 | survey, space, observations, mass, objects, solar, candidates, evolution, properties, present | Estimativa de desvio para o vermelho em imagens de galáxias (0,912). [OpenAlex](https://openalex.org/W4213397023) |
| 3 | control, reinforcement, reinforcement learning, simulation, proposed, systems, autonomous, vehicles, robot, traffic | Programação de energia em aeronaves com aprendizado por reforço (0,867). [OpenAlex](https://openalex.org/W4409917160) |
| 4 | genetic, gene, genome, variants, genomic, associated, association, individuals, disease, traits | Simulação computacional de CRISPR para Alzheimer com dados de GWAS (0,913). [OpenAlex](https://openalex.org/W4380893899) |
| 5 | climate, weather, satellite, spatial, forecasting, water, change, temperature, sensing, remote | Modelos preditivos para eventos meteorológicos extremos (0,917). [OpenAlex](https://openalex.org/W4409696166) |
| 6 | images, patients, diagnosis, clinical, imaging, cancer, medical, diagnostic, tomography, specificity | Robustez de redes convolucionais a ruído de rótulo em radiografias torácicas (0,914). [OpenAlex](https://openalex.org/W3036632634) |
| 7 | ai, artificial intelligence, intelligence ai, healthcare, care, health, ethical, medical, medicine, patient | Panorama de aplicações, desafios e ética da IA na medicina de precisão (0,925). [OpenAlex](https://openalex.org/W4412496424) |

Os exemplos pertencem ao ranking de representantes e ficam fora da amostra de validação. O pacote conserva os ranks originais dos artigos divulgáveis. A posição no ranking mede tipicidade no espaço BGE. [Termos](../../data/processed/interpretation/v1/characteristic_terms.csv) · [Representantes publicados](../../data/processed/interpretation/v1/representative_articles.csv) · [Tópicos OpenAlex](../../data/processed/interpretation/v1/openalex_topics.csv)

### Diferenças temáticas

- **Engenharia 0 e 3.** Ambos têm Engenharia como principal campo OpenAlex. Os contrastes associam o 0 a diagnóstico e monitoramento de falhas (`fault`, `diagnosis`, `convolutional`), e o 3 a decisão e controle de sistemas (`control`, `reinforcement learning`, `autonomous`). Os exemplos de máquinas industriais e programação de energia em aeronaves ilustram a diferença de tarefa.
- **Biologia 1 e 4.** Os dois têm *Biochemistry, Genetics and Molecular Biology* como campo primário mais frequente. O 1 enfatiza estruturas, microscopia e proteínas, com 8,8% em Ciência de Materiais. O 4 enfatiza genes, genomas e variantes, com 15,6% em Medicina. O contraste é compatível com uma divisão entre estrutura molecular e genômica, dentro da mesma área de coleta.
- **Medicina 6 e 7.** Imagens, redes neurais e aplicação diagnóstica distinguem o 6. Vocabulário geral de IA e tecnologias distingue o 7, onde também aparecem saúde e ética. É plausível que o grupo 7 reúna textos de panorama ou vocabulário compartilhado. A mistura observada admite essa explicação sem estabelecer integração substantiva entre campos. [Contrastes lexicais](../../data/processed/interpretation/v1/thematic_contrasts.csv)

## Triagem de possíveis pontes

| Sinal | Regra exploratória | Candidatos com o sinal |
|---|---|---:|
| S1 | A área dominante do cluster difere do estrato do artigo em `kmeans_k8` e em Ward k=8 ou K-Means k=5 | 367 |
| S2 | Pelo menos 6 dos 15 vizinhos cosseno pertencem a outras áreas, em busca exata por blocos | 340 |
| S3 | Pelo menos dois campos OpenAlex distintos entre os tópicos com score ≥ 0,10 | 116 |

S1 ou S2 habilita a candidatura. S3 atribui a classe exploratória *forte*. Há **536 candidatos**, sendo **116 fortes e 420 fracos**. Quarenta e três acionaram os três sinais. Fora do cluster 7 há 418 candidatos (82 fortes). No cluster 7 há 118 (34 fortes). Biologia–Medicina teve 194 ocorrências e foi o par de áreas mais frequente. Um artigo pode contribuir para vários pares.

O corte de S3 foi ajustado após a primeira análise. Com cortes de 0,10, 0,20 e 0,50, a regra classificou 116, 62 e zero candidatos como fortes, respectivamente. S1 e S2 compartilham embeddings e estratos de amostragem. Vizinhança semântica pode refletir métodos comuns, vocabulário ou estilo. O score OpenAlex mede associação automática a tópicos. Esses sinais priorizam leitura qualitativa e deixam em aberto a integração científica. [Resumo da triagem](../../data/processed/interpretation/v1/bridge_summary.json)

## Avaliação humano–IA

A amostra inclui 56 artigos distintos. O Bloco A tem 32 itens, com dois exemplos centrais e dois sorteados entre os demais por cluster. Cada avaliação recebeu um tema provisório e classificou a coerência como `não`, `parcial`, `sim` ou `indeterminado`. O Bloco B tem 12 candidatos fortes e 12 controles sem os sinais de triagem. Os candidatos cobrem dez pares de áreas e estão fora do cluster 7. Todos os controles foram pareados por área de amostragem e ano. A escala ordinal do Bloco B vai de `0` (ausente) a `2` (integração substantiva), com `1` para combinação parcial e a opção `indeterminado`.

Os mesmos títulos e resumos foram apresentados em duas ordens reproduzíveis, por identificadores cegos. A planilha do Bloco A apresenta o tema necessário à avaliação. Cluster, área de coleta, classe, sinais e pareamento ficam em arquivo de chave separado. Uma pessoa e uma IA avaliaram os artigos.

| Bloco | Acordos / total | Concordância exata | κ de Cohen | κ linear | Pares ordinais |
|---|---:|---:|---:|---:|---:|
| A — Coerência temática | 31 / 32 | 96,88% | 0,909 | 0,929 | 32 |
| B — Possíveis pontes | 13 / 24 | 54,17% | 0,151 | 0,066 | 23 |

As métricas usam exclusivamente as respostas originais. A concordância exata e o κ nominal incluem `indeterminado`. O κ ponderado usa pesos lineares e exclui pares indeterminados. Houve uma exclusão no Bloco B. A matriz de respostas do Bloco B mostra sete casos de avaliação humana `1` e IA `2`, três na ordem inversa e um caso de `1` pela pessoa e `0` pela IA.

### Divergências e consensos

Das 12 divergências originais, três têm consenso registrado separadamente (uma no Bloco A e duas no B). As nove restantes estão pendentes no Bloco B. O registro local guarda ambas as respostas, as justificativas e a decisão quando explicitamente informada. A tabela de concordância permanece baseada nas avaliações originais. [Agregados da avaliação](../../data/processed/interpretation/v1/validation_summary.json)

## Conclusões e limites

A caracterização revela contrastes interpretáveis entre manutenção e controle na Engenharia e entre estrutura e genômica na Biologia. O alto acordo no Bloco A descreve a aplicação dos temas provisórios à amostra selecionada, que inclui exemplos centrais. No Bloco B, a menor concordância e as pendências indicam que a integração entre campos é mais difícil de julgar a partir dos resumos. O estudo mantém os 116 candidatos fortes como hipóteses, com alta sensibilidade ao corte de S3.

O corpus balanceado, os estratos determinados pela busca, os tópicos automáticos e o uso de títulos e resumos limitam a interpretação. A seleção dirigida e os 24 itens do Bloco B limitam a generalização. A amostra de pontes exclui o cluster 7 e o pareamento controla apenas área e ano. O estudo registra a comparação entre uma avaliadora humana e uma IA. Um protocolo com revisão humana independente adicional e uma amostra maior seria necessário para estimar a concordância entre pessoas e sustentar conclusões mais amplas.

## Reprodutibilidade e guarda local

O [manifesto](../../data/processed/interpretation/v1/manifest.json) lista os insumos públicos, os parâmetros e os hashes de saída. Com os artefatos públicos no checkout, a verificação pode ser executada na raiz:

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.interpretation --verify
```

A regeneração dos agregados a partir da amostra histórica já arquivada requer acesso autorizado ao diretório local `data/processed/interpretation/validation/v1/` e à tabela original `data/processed/interpretation/bridge_candidates.csv`. Com esses insumos, pode-se gerar uma cópia em um diretório ainda inexistente:

```bash
PYTHONPATH=src uv run python -m research_atlas.analysis.interpretation \
  --output-dir /tmp/researchatlas-interpretation-v1
```

A chave, o gerador e os parâmetros da amostra histórica, os formulários cegos, as planilhas preenchidas, os registros individuais e os arquivos temporários do editor ficam sob guarda local. O protocolo público reproduz a metodologia para novas rodadas com um segredo externo. A reconstrução exata da amostra histórica usa o acervo local. Os artefatos públicos contêm agregados e exemplos externos à amostra avaliada. A seleção dos artigos centrais é determinada pela metodologia, e a comparação de rankings pode revelar parte da composição da amostra. O encerramento mantém as nove divergências sem consenso como pendentes.
