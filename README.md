# Detecção de Fraude em Cartão de Crédito

Projeto do desafio da DIO: treinar e comparar modelos que detectam fraude em transações reais de cartão de crédito e explicar o que levou cada transação a ser marcada como fraude.

📓 **Notebook:** [`notebooks/deteccao_fraude_cartao.ipynb`](notebooks/deteccao_fraude_cartao.ipynb) (já executado, com todas as tabelas e curvas salvas)

**Resultado final:** XGBoost ajustado, com limiar de 0,30, encontrou **75 das 95 fraudes do teste (recall 0,79)** com apenas **4 falsos alarmes** em 56.651 transações normais (**precisão 0,95, F1 0,86**).

---

## 1. O problema e por que o desbalanceamento muda a avaliação

A base tem 284.807 transações feitas por cartões europeus em dois dias de setembro de 2013. `Time` marca o momento (segundos desde a primeira transação), `Amount` o valor e `Class` a resposta (1 = fraude, 0 = normal). As variáveis `V1` a `V28` passaram por PCA para proteger a privacidade dos clientes.

**Só 0,17% das transações são fraude.**

![Desbalanceamento](images/01_desbalanceamento.png)

Por isso a acurácia não serve. Um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia e recall zero**: não encontra nenhuma fraude. O notebook mostra isso com um `DummyClassifier` antes de qualquer modelo de verdade.

A avaliação foca na **classe de fraude**:

| Métrica | Pergunta que responde |
|---|---|
| **Recall** | Das fraudes reais, quantas o modelo encontrou? |
| **Precisão** | Das transações marcadas como fraude, quantas eram fraude? |
| **F1** | Média harmônica de precisão e recall |
| **PR-AUC** | Área sob a curva de precisão e recall, resumindo o modelo em todos os limiares |

A **curva ROC também engana** neste cenário. A taxa de falsos positivos é dividida por ~57 mil transações normais, então até 1.400 falsos alarmes viram uma taxa pequena. A Regressão Logística balanceada tem ROC-AUC **maior** que o Random Forest (0,967 x 0,948), mesmo gerando 1.400 falsos alarmes contra 3. A curva de precisão e recall mostra essa diferença.

![Curvas ROC e de precisão e recall](images/03_roc_pr.png)

## 2. Preparação dos dados

1. **Duplicadas removidas:** 1.081 linhas repetidas foram retiradas antes da divisão, para a mesma transação não cair no treino e no teste ao mesmo tempo. Sobraram 283.726 transações e 473 fraudes.
2. **Log do valor:** `Amount_log = np.log1p(Amount)`, para achatar a cauda longa dos valores.
3. **Hora do dia:** `Time` virou hora do dia em forma cíclica (`Hora_sin`, `Hora_cos`), porque a taxa de fraude é maior de madrugada.
4. **Treino e teste com `stratify`:** 80% / 20%, os dois com 0,167% de fraude (378 fraudes no treino, 95 no teste).
5. **Padronização com `StandardScaler`:** ajustado só no treino. A partir da etapa de ajuste, fica dentro de um `Pipeline` para ser reajustado em cada dobra da validação cruzada.

## 3. Comparação dos modelos

Classe de fraude, conjunto de teste (95 fraudes, 56.651 normais):

| Modelo | Limiar | Precisão | Recall | F1 | PR-AUC | Fraudes pegas | Falsos alarmes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nunca fraude (dummy) | – | 0,000 | 0,000 | 0,000 | 0,002 | 0 | 0 |
| Regressão Logística | 0,5 | 0,846 | 0,579 | 0,688 | 0,700 | 55 | 10 |
| Regressão Logística (`balanced`) | 0,5 | 0,056 | 0,874 | 0,105 | 0,679 | 83 | 1.400 |
| Regressão Logística (`balanced`) | 0,3 | 0,026 | 0,874 | 0,051 | 0,679 | 83 | 3.084 |
| Random Forest (`balanced`) | 0,5 | 0,958 | 0,726 | 0,826 | 0,810 | 69 | 3 |
| Random Forest (`balanced`) | 0,3 | 0,934 | 0,747 | 0,830 | 0,810 | 71 | 5 |
| XGBoost (sem ajuste) | 0,5 | 0,986 | 0,737 | 0,843 | 0,824 | 70 | 1 |
| **XGBoost ajustado (GridSearchCV)** | 0,5 | 0,961 | 0,779 | 0,860 | 0,816 | 74 | 3 |
| **XGBoost ajustado (GridSearchCV)** | **0,3** | **0,949** | **0,789** | **0,862** | 0,816 | **75** | **4** |

![Matrizes de confusão](images/02_matrizes_confusao.png)

**Leitura:**

- A **Regressão Logística com `class_weight='balanced'`** tem o maior recall (0,87), mas marca quase 1.500 transações como fraude para pegar 83. Na prática, um time de análise não daria conta de tantos alarmes.
- **Random Forest e XGBoost** separam muito melhor as classes: recall parecido ou um pouco menor, mas com 1 a 5 falsos alarmes.
- O **XGBoost ajustado** é o melhor equilíbrio: pega 5 fraudes a mais que o XGBoost sem ajuste e continua com só 4 falsos alarmes.

### Undersampling x oversampling

Reamostragem aplicada **só nos dados de treino**, dentro de um `Pipeline` do `imbalanced-learn`, com razão 1 fraude para 10 normais:

| Modelo | Reamostragem | Precisão | Recall | F1 | PR-AUC | Falsos alarmes |
|---|---|---:|---:|---:|---:|---:|
| Reg. Logística | nenhuma | 0,846 | 0,579 | 0,688 | 0,700 | 10 |
| Reg. Logística | undersampling | 0,301 | 0,811 | 0,439 | 0,659 | 179 |
| Reg. Logística | oversampling aleatório | 0,420 | 0,800 | 0,551 | 0,693 | 105 |
| Reg. Logística | SMOTE | 0,393 | 0,811 | 0,529 | 0,691 | 119 |
| XGBoost | nenhuma | 0,986 | 0,737 | 0,843 | 0,824 | 1 |
| XGBoost | undersampling | 0,444 | 0,842 | 0,582 | 0,697 | 100 |
| XGBoost | oversampling aleatório | 0,912 | 0,768 | 0,834 | 0,817 | 7 |
| XGBoost | SMOTE | 0,881 | 0,779 | 0,827 | 0,815 | 10 |

Toda reamostragem aumenta o recall e derruba a precisão. O **undersampling** é o extremo: o maior recall, mas joga fora a maior parte das transações normais e multiplica os falsos alarmes. No XGBoost, nenhuma técnica melhorou a PR-AUC. Ajustar `scale_pos_weight` dá o mesmo efeito sem mexer nos dados, e foi o caminho escolhido.

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar: 0,30

O limiar **não foi escolhido olhando o teste**. Com `cross_val_predict`, gerei probabilidades *out-of-fold* no treino (cada transação avaliada por um modelo que não a viu) e escolhi o limiar que maximiza o **F2**, um F-score que dá ao recall o dobro do peso da precisão.

O resultado foi **0,30**, o mesmo valor que a Expert usa, mas aqui com um critério e sem tocar no teste. No teste, passar de 0,5 para 0,3 pegou **1 fraude a mais (75 x 74) ao custo de 1 falso alarme a mais (4 x 3)**.

![Métricas por limiar](images/04_limiar.png)

A curva de F2 é quase plana entre 0,1 e 0,8. O modelo final foi treinado com `scale_pos_weight=599` (a razão normal/fraude), então as probabilidades já saem bem separadas, perto de 0 ou de 1. O peso da classe fez boa parte do trabalho que o limiar faria. Na Regressão Logística o efeito é oposto: baixar o limiar para 0,3 não pegou nenhuma fraude a mais e dobrou os falsos alarmes (de 1.400 para 3.084).

### SHAP

![SHAP beeswarm](images/07_shap_beeswarm.png)

- **Quatro componentes concentram a decisão:** `V14`, `V4`, `V12` e `V10`. As três visões de importância (coeficientes da Regressão Logística, Random Forest e XGBoost) concordam nesse grupo. Veja [`images/06_importancias.png`](images/06_importancias.png).
- **A direção é clara:** valores **baixos** de `V14`, `V12` e `V10` e valores **altos** de `V4` empurram a transação para fraude.
- **`Amount_log`** tem peso pequeno. Valores altos aumentam um pouco a chance de fraude, mas o valor sozinho não diz muito.

**Uma fraude detectada** (P(fraude) ≈ 1,00): `V14 = -14,3`, `V12 = -13,2`, `V10 = -11,9` e `V4 = 6,3` são valores extremos, e cada um soma de +1,7 a +4,4 em log-odds rumo à fraude.

![Fraude detectada](images/08_shap_fraude_detectada.png)

**Uma fraude que escapou** (P(fraude) ≈ 0,00, valor de 1,18): nessa transação `V14`, `V12` e `V10` estão perto de zero, como numa transação normal, e todas as contribuições apontam para "normal". Não é um erro de limiar: com estas variáveis, essa fraude é indistinguível de uma compra comum. Para pegá-la seria preciso outro tipo de informação, como o histórico do cartão.

![Fraude não detectada](images/09_shap_fraude_perdida.png)

> Observação técnica: os valores SHAP são calculados pelo próprio XGBoost (`pred_contribs=True`, o mesmo algoritmo TreeSHAP) e plotados com a biblioteca `shap`. O `shap.TreeExplainer` da versão 0.49 não consegue ler modelos do XGBoost 3.x. O notebook confere que a soma das contribuições bate com a saída do modelo.

## 5. O que mudei em relação à Expert

| Expert | Este projeto | Por quê |
|---|---|---|
| Usa a base como veio | Remove 1.081 duplicadas antes de dividir | Evita a mesma transação no treino e no teste |
| Escolhe hiperparâmetros pelo recall | Mostra o resultado por recall e depois escolhe pelo **F2** | Recall puro sempre escolhe o modelo mais agressivo (Reg. Logística com recall 0,91 e precisão 0,06). O F2 continua priorizando recall sem ignorar a precisão |
| Limiar fixo em 0,3 | Limiar escolhido por F2 em previsões out-of-fold do treino | O teste fica só para a medida final. O critério também chegou em 0,30 |
| GridSearchCV na Regressão Logística | Também uma busca ampliada no XGBoost (36 combinações: profundidade, nº de árvores, taxa de aprendizado e `scale_pos_weight`) | O XGBoost foi o melhor modelo, então é onde a busca mais rende |
| Random Forest fora do Pipeline | Random Forest no Pipeline, com varredura de limiar de 0,1 a 0,7 | Sugestão da Expert em "Ideias para Evoluir" |
| — | Undersampling, oversampling aleatório e SMOTE comparados dentro do Pipeline | A regra da Expert é testar. No XGBoost, nenhuma superou o ajuste de peso |
| — | Variáveis de hora do dia (seno/cosseno) | Testado: PR-AUC 0,8525 com hora x 0,8546 sem, diferença menor que o desvio entre dobras (~0,03). **Não ajudou.** A base não tem ID de cartão, então não dá para criar variáveis de sequência por cliente |
| — | Baseline `DummyClassifier` e PR-AUC em todas as tabelas | Mostra na prática por que a acurácia engana |
| — | SHAP waterfall de uma fraude pega **e** de uma fraude perdida | Entender o erro é tão importante quanto entender o acerto |

## Como executar

**Google Colab:** abra o notebook, descomente a linha `!pip install` da primeira célula se faltar alguma biblioteca, e execute tudo. A base é lida direto do link, sem download manual:

```
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

**Localmente:**

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook notebooks/deteccao_fraude_cartao.ipynb
```

A execução completa leva cerca de 5 minutos numa máquina com 20 núcleos. A busca do XGBoost é a etapa mais demorada.

Versões usadas: Python 3.10, pandas 2.3, scikit-learn 1.7, xgboost 3.2, imbalanced-learn 0.14, shap 0.49.

## Estrutura

```
.
├── notebooks/
│   └── deteccao_fraude_cartao.ipynb   # notebook completo, com saídas
├── images/                            # figuras geradas pelo notebook
├── requirements.txt
├── DESAFIO.md                         # enunciado do desafio
└── README.md
```

O dataset **não** está no repositório: o arquivo tem mais de 140 MB e passa do limite de 100 MB do GitHub.
