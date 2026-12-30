# Detecção de Fraude em Cartão de Crédito

Projeto prático de ciência de dados desenvolvido em Python (Google Colab) para detectar transações fraudulentas em dados reais de cartão de crédito, tratando o desbalanceamento extremo de classes, comparando algoritmos e explicando as decisões do modelo com SHAP.

> Desafio prático desenvolvido durante o bootcamp **Santander – Dados com Python e IA** (DIO / Santander Open Academy), com ajustes e melhorias técnicas aplicados além da aula de referência.

## 1. O problema e por que o desbalanceamento muda a avaliação

A base utilizada (`creditcard.csv`) reúne **284.807 transações** e **31 colunas** (`Time`, `Amount`, `V1` a `V28` transformadas por PCA para proteção de privacidade e `Class`, onde `0` = transação normal e `1` = fraude), sem valores nulos.

O desafio central é o forte desbalanceamento: **99,827% das transações são normais (284.315)** e apenas **0,173% são fraudes (492)**. No conjunto de teste (30% dos dados), isso corresponde a **85.295 compras normais** e **148 fraudes** (85.443 no total).

Nesse cenário, a **acurácia (`accuracy`) engana**: um modelo trivial que respondesse "normal" para todas as transações atingiria quase 100% de acerto geral sem detectar nenhuma fraude. Por isso, o foco da avaliação recai sobre a **classe `1` (fraude)**:

- **Recall (prioridade):** entre todas as fraudes reais, quantas o modelo conseguiu capturar.
- **Precision:** entre as transações sinalizadas como fraude, quantas eram realmente fraude.
- **F1-score:** equilíbrio entre *Precision* e *Recall*.
- **Curva Precision-Recall (PR-AUC / Average Precision):** complemento mais informativo que a curva ROC em bases altamente desbalanceadas.

## 2. Preparação dos dados

1. **Carregamento direto por URL:** o dataset é lido com `pd.read_csv` diretamente de `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`, sem subir o arquivo ao repositório.
2. **Exploração inicial:** verificação de dimensões, valores nulos e proporção de classes com `value_counts(normalize=True)`.
3. **Transformação logarítmica:** criação de `Amount_log = np.log1p(Amount)` para reduzir a assimetria dos valores monetários, removendo a coluna `Amount` bruta para evitar duplicidade.
4. **Divisão estratificada (`70/30`):** `train_test_split` com `stratify=y` e `random_state=42`, mantendo a proporção de fraudes no treino (`199.364` linhas / `344` fraudes) e no teste (`85.443` linhas / `148` fraudes).
5. **Padronização sem vazamento:** `StandardScaler()` inserido dentro de um `Pipeline` com `LogisticRegression(max_iter=1000, random_state=42)`, ajustado exclusivamente em `X_train`.
6. **Balanceamento (demonstração):** exemplos de *undersampling* (`344` por classe) e `SMOTE(random_state=42)` (`199.020` por classe) executados apenas sobre `X_train`/`y_train`, preservando o conjunto de teste real. Os modelos comparados abaixo foram treinados sobre `X_train`/`y_train` original com ponderação de classes (`class_weight` / `scale_pos_weight`).

## 3. Comparação entre os modelos

Resultados reais obtidos no notebook `deteccao_fraude_cartao.ipynb` sobre o conjunto de teste (**classe `1` — fraude**, 148 casos reais; ordenação por *Recall*):

| Modelo / limiar | Precision (`1`) | Recall (`1`) | F1-score (`1`) | Accuracy | ROC-AUC | PR-AUC | Macro Avg (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost GridSearch (`0.3`) | 0.7143 | **0.8108** | 0.7595 | 0.9991 | 0.9677 | 0.8107 | 0.88 |
| XGBoost GridSearch (`0.5`) | 0.8027 | 0.7973 | 0.8000 | 0.9993 | 0.9677 | 0.8107 | 0.90 |
| **XGBoost base (`scale_pos_weight=10`)** | **0.9426** | 0.7770 | **0.8519** | **0.9995** | **0.9687** | **0.8397** | **0.93** |
| Random Forest (`class_weight="balanced"`) | 0.8370 | 0.7635 | 0.7986 | 0.9993 | 0.9683 | 0.7881 | 0.90 |
| Logistic Regression (`0.3`) | 0.7951 | 0.6554 | 0.7185 | 0.9991 | 0.9566 | 0.7095 | 0.86 |
| Logistic Regression (`0.5`) | 0.8598 | 0.6216 | 0.7216 | 0.9992 | 0.9566 | 0.7095 | 0.86 |

No `GridSearchCV` (`cv=3`, `scoring="recall"`, grade `max_depth: [3, 5]` e `n_estimators: [50, 100]` com `scale_pos_weight=10`), a combinação selecionada foi `{'max_depth': 3, 'n_estimators': 50}`, com *recall* médio de validação cruzada de **`0.8285`**.

### Matrizes de confusão — modelos XGBoost (85.295 normais | 148 fraudes)

- **XGBoost base (`0.5`):** `[[85288, 7], [33, 115]]` — 115 fraudes detectadas, 33 perdidas e **7 falsos positivos**.
- **XGBoost GridSearch (`0.5`):** `[[85266, 29], [30, 118]]` — 118 fraudes detectadas (+3 vs. base), 30 perdidas e **29 falsos positivos** (+22 vs. base).
- **XGBoost GridSearch (`0.3`):** `[[85247, 48], [28, 120]]` — 120 fraudes detectadas (+5 vs. base), 28 perdidas e **48 falsos positivos** (+41 vs. base).

**Leitura prática:** o XGBoost base apresentou o melhor equilíbrio geral (*Precision*, *F1-score*, *ROC-AUC* e *PR-AUC*). Otimizar o `GridSearchCV` exclusivamente para *recall* elevou o número de fraudes capturadas, mas aumentou significativamente os falsos alarmes — ilustrando diretamente o compromisso entre custo de fraude não detectada e impacto operacional de bloqueios indevidos.

## 4. Limiar de decisão e explicabilidade (SHAP)

- **Limiar de decisão (`0.3` vs. `0.5`):** reduzir o corte padrão de `0.5` para `0.3` eleva a sensibilidade, mas neste conjunto de dados a queda de *Precision* é mais acentuada do que o ganho de *Recall*:
  - *Logistic Regression (Pipeline):* *Recall* sobe **+3,38 p.p.** (`0.6216` → `0.6554`), enquanto *Precision* cai **−6,47 p.p.** (`0.8598` → `0.7951`).
  - *XGBoost GridSearch:* *Recall* sobe **+1,35 p.p.** (`0.7973` → `0.8108`, apenas +2 fraudes), enquanto *Precision* cai **−8,84 p.p.** (`0.8027` → `0.7143`, +19 falsos positivos).

**Modelo e limiar de decisão escolhidos:** para uma operação equilibrada, a escolha recomendada é o **XGBoost base (`scale_pos_weight=10`) com limiar `0.5`**, que entrega o melhor equilíbrio geral (`F1 = 0.8519`, `PR-AUC = 0.8397` e apenas **7 falsos positivos**). O **XGBoost GridSearch com limiar `0.3`** fica indicado apenas para cenários em que o negócio aceite bem mais falsos alarmes (**48 falsos positivos**) para capturar algumas fraudes adicionais (**120 vs. 115**).

### Importância das variáveis (`feature_importances_`) vs. `SHAP`

O SHAP foi calculado com `shap.Explainer(best_xgb)` sobre uma amostra balanceada do conjunto de teste (**50 fraudes + 50 transações normais**, selecionadas dos primeiros 50 índices de cada classe após o embaralhamento do `train_test_split`).

| Posição | `feature_importances_` | Importância | `SHAP` médio absoluto | Valor |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `V14` | 0.4906 | `V14` | 2.5008 |
| 2 | `V10` | 0.0768 | `V4` | 1.2861 |
| 3 | `V17` | 0.0602 | `V17` | 0.7697 |
| 4 | `V12` | 0.0372 | `V12` | 0.5633 |
| 5 | `V4` | 0.0349 | `V10` | 0.4367 |
| 6 | `V7` | 0.0223 | `V8` | 0.3441 |
| 7 | `V27` | 0.0190 | `V16` | 0.3418 |
| 8 | `V13` | 0.0183 | `V7` | 0.2401 |
| 9 | `V21` | 0.0174 | `V21` | 0.2287 |
| 10 | `V5` | 0.0164 | `V11` | 0.2189 |

As 10 líderes em `feature_importances_` concentram cerca de **79,3%** da importância relativa total (com `V14` isolada em **49,1%**). Enquanto `V14` lidera ambos os métodos, o SHAP destaca `V4` na 2ª posição (5ª na importância interna) e inclui `V8`, `V16` e `V11` no Top 10. No gráfico `shap.plots.bar(..., max_display=10)`, as 9 principais variáveis aparecem individualmente e as demais 21 colunas são agrupadas em `Sum of 21 other features` (`+2.47`).

## 5. Melhorias aplicadas em relação à aula de referência

- **`Pipeline` aplicado corretamente ao ajuste de limiar:** tanto o corte `0.5` quanto o `0.3` usam as probabilidades do `pipeline_lr` (com `StandardScaler`), eliminando o `ConvergenceWarning`.
- **Balanceamento sem vazamento de dados:** *undersampling* e `SMOTE` movidos para depois do `train_test_split`, aplicados exclusivamente em `X_train` e `y_train`.
- **Limpeza e reprodutibilidade:** remoção do parâmetro obsoleto `use_label_encoder=False` no XGBoost, adição de `random_state=42` e `n_jobs=-1` nos modelos baseados em árvores e avaliação efetiva do `best_estimator_` no teste mantendo `scale_pos_weight=10`.
- **Remoção de `Amount` bruto após `np.log1p`:** mantém apenas `Amount_log` nas features de entrada para evitar duplicidade.
- **Avaliação comparativa unificada:** tabela consolidada com `ROC-AUC` e `PR-AUC`, matrizes de confusão das variações do XGBoost e curvas comparativas lado a lado.
- **Explicabilidade mais fiel:** gráfico de `feature_importances_` com os **nomes reais** das 10 variáveis líderes e **SHAP sobre amostra balanceada** (50 fraudes + 50 normais do teste, em vez das 100 primeiras linhas brutas).

## Como executar

1. Abra o arquivo `deteccao_fraude_cartao.ipynb` no Google Colab (ou Jupyter Notebook).
2. Execute todas as células em ordem (**Reiniciar sessão e executar tudo**). A primeira célula instala `shap` e `imbalanced-learn` caso não estejam disponíveis.
3. Os dados são baixados automaticamente da URL pública durante a execução.

## Estrutura do repositório

- `deteccao_fraude_cartao.ipynb` — notebook completo com código, métricas, gráficos e saídas salvas.
- `README.md` — documentação do problema, metodologia, comparação de modelos e decisões adotadas.

## Autora

Projeto desenvolvido por **Deise Adriana Silva Araújo** ([GitHub @DehAraujo](https://github.com/DehAraujo)).
