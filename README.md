# Predição de Risco de Inadimplência em Crédito (Credit Risk Scoring)

Projeto ponta a ponta de **Aprendizado de Máquina em dados tabulares** para apoio à decisão de concessão de crédito. A partir de dados cadastrais e socioeconômicos de 20.000 solicitações históricas (e 5.000 casos de avaliação), o modelo estima a probabilidade de inadimplência de cada solicitante (classificação binária balanceada).

## Visão Geral da Solução

O fluxo de desenvolvimento foi estruturado com foco em reprodutibilidade, rigor experimental e **zero vazamento de dados (*data leakage*)**, encapsulando todas as etapas de limpeza, codificação, imputação e modelagem em `Pipeline` e `ColumnTransformer` do `scikit-learn`:

- **Análise Exploratória (EDA):** inspeção de balanceamento (50/50), mapeamento de valores ausentes (incluindo códigos sentinela como espaços em branco e `"XX"`), assimetria de variáveis financeiras, alta cardinalidade (743 prefixos de CEP, códigos de área e profissões) e correlações de Spearman.
- **Engenharia de Atributos e Codificação Especializada:**
  - Extração de hierarquia postal do CEP, contagem de ausentes por perfil, razões financeiras com *winsorization*, indicadores de anomalias e interações categóricas de domínio.
  - Pré-processadores distintos por família de modelo: `OneHotEncoder` + `QuantileTransformer`/`log1p` para modelos lineares e redes neurais; `TargetEncoder` *out-of-fold* + `FreqEncoder` e suporte categórico nativo para modelos de árvore (*gradient boosting*).
  - Estudo de ablação em validação cruzada comprovando ganho de **+1,12 p.p.** ao substituir codificação ordinal arbitrária por codificação categórica adequada.
- **Benchmark e Validação:** comparação de **17 algoritmos** (lineares, SVM, KNN, árvores, *bagging*, *gradient boosting* e MLP), análise de erros por faixa de confiança e segmento, curvas de aprendizado e *Adversarial Validation* (`AUC = 0,5011`) confirmando ausência de *covariate shift* entre treino e teste.
- **Ensemble Final e Otimização de Variância:** combinação de 8 arquiteturas diversas (`LightGBM ExtraTrees`, `LightGBM TE+Freq`, `LightGBM nativo`, `CatBoost TE+Freq`, `CatBoost nativo`, `XGBoost` com aceleração CUDA, `LogisticRegression` e `MLP`) utilizando **10-*fold* CV + *Multi-Seed Averaging*** (**180 modelos combinados**) e otimização de pesos convexos por **Log-Loss** em validação cruzada aninhada.

## Principais Resultados

| Etapa | Estratégia | Acurácia CV | ROC AUC (OOF) |
|---|---|---:|---:|
| Baseline trivial | `DummyClassifier` | 0,5000 | 0,5000 |
| Árvore sem codificação categórica adequada | `LightGBM (OrdinalEncoder)` | 0,5992 | — |
| Melhor modelo individual (10-fold CV) | `LightGBM ExtraTrees (TE+Freq)` | 0,6141 ± 0,0101 | 0,6571 |
| **Ensemble Final (180 modelos, pesos Log-Loss)** | **Blend 10-Fold Multi-Seed** | **0,6132 ± 0,0092** | **0,6580** |

> Em avaliação no conjunto de teste da competição no Kaggle, a evolução da 1ª para a 2ª iteração elevou a acurácia no *Public Leaderboard* de **0,6012** para **0,6076** (empatado em 2º lugar, a 0,0012 do 1º colocado).

## Estrutura do Projeto

```text
.
├── trabalho_1_eel891.ipynb   # Notebook completo (EDA, experimentos, gráficos e geração da submissão)
├── requirements.txt          # Dependências Python
├── submissao_final.csv       # Previsões finais validadas
├── data/                     # Base de dados e dicionário de campos
├── relatorio_latex/          # Relatório técnico completo em LaTeX e figuras exportadas
```

## Tecnologias Utilizadas

- **Python 3.11**
- **Manipulação e Visualização:** `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`
- **Modelagem:** `scikit-learn`, `LightGBM`, `CatBoost`, `XGBoost` (com detecção automática de GPU NVIDIA/CUDA e *fallback* para CPU)
- **Documentação:** Jupyter Notebook e LaTeX

## Como Executar

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Abra `trabalho_1_eel891.ipynb` no Jupyter / VS Code (ou no Kaggle Notebook) e execute **Restart & Run All**. O notebook detecta automaticamente o ambiente (local ou Kaggle) e a disponibilidade de GPU NVIDIA.
