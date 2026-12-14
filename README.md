# Detecção de Anomalias em Transações em Python

Projeto do bootcamp **Accenture - Python para Análise e Automação de Dados** (DIO): detectar fraudes em transações reais de cartão de crédito com Python e machine learning.

O notebook [`deteccao-de-anomalias-em-transacoes.ipynb`](deteccao-de-anomalias-em-transacoes.ipynb) contém todo o código executado, com as saídas (tabelas e curvas) salvas.

## O problema e o desbalanceamento

A base tem **284.807 transações**, das quais apenas **492 são fraude (0,173%)**; 99,827% são transações normais. `Class` é a resposta (1 = fraude, 0 = normal), `Amount` é o valor, `Time` é o momento da transação e `V1`–`V28` são variáveis anonimizadas por PCA.

Com esse desbalanceamento, **acurácia engana**: um modelo que sempre prevê "normal" acerta 99,8% e não detecta fraude nenhuma. Por isso a avaliação aqui usa **recall, precisão e F1 da classe fraude**, além das curvas ROC e, principalmente, **precisão-recall** (PR AUC), que é mais informativa quando a classe positiva é raríssima. Em fraude, deixar passar uma transação fraudulenta (falso negativo) costuma custar mais que gerar um alerta a mais para revisão (falso positivo), então o recall tem peso especial — sem ignorar a precisão, que mede quanto da fila de alertas é fraude de verdade.

## Preparação dos dados

- A base é lida direto pelo link com `pd.read_csv` (o arquivo não está neste repositório).
- Sem valores ausentes.
- `Amount` é muito assimétrico, então criei `Amount_log = np.log1p(Amount)` e usei essa versão no lugar do valor bruto.
- `Time` foi descartado das variáveis de entrada.
- Divisão treino/teste 80/20 **estratificada** (`stratify=y`, `random_state=42`): treino com 227.845 transações (394 fraudes) e teste com 56.962 (98 fraudes), mantendo a mesma proporção de fraude nos dois conjuntos.
- `StandardScaler` ajustado só no treino e aplicado ao teste (e também dentro do `Pipeline` na etapa de ajuste, para não vazar informação do teste).

## Comparação entre modelos (teste, limiar 0,50)

| Modelo | Precisão (fraude) | Recall (fraude) | F1 (fraude) | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| Regressão Logística (`class_weight='balanced'`) | 0,0577 | 0,9184 | 0,1086 | 0,9705 | 0,7078 |
| Random Forest (200 árvores, `class_weight='balanced_subsample'`) | 0,9610 | 0,7551 | 0,8457 | 0,9521 | 0,8584 |
| XGBoost (`scale_pos_weight` ≈ 577) | 0,4886 | 0,8776 | 0,6277 | 0,9816 | 0,8446 |

Leitura: a regressão logística balanceada captura quase todas as fraudes (recall 0,9184), mas com precisão de só 0,0577 — a fila de alertas ficaria cheia de transações normais. O **Random Forest teve o melhor equilíbrio** (F1 0,8457 e maior PR AUC), com precisão altíssima, mas deixa passar cerca de 1 em cada 4 fraudes. O **XGBoost ficou no meio**: recall 0,8776 com precisão 0,4886 e o maior ROC AUC. A escolha entre eles depende do custo de cada erro: se perder fraude é o pior cenário, XGBoost (ou logística) com limiar ajustado; se a equipe de revisão é pequena, Random Forest gera poucos alertas e quase todos certos.

## Ajuste: Pipeline, GridSearchCV e limiar de decisão

- `Pipeline` com `StandardScaler` + regressão logística balanceada, com `GridSearchCV` (3 folds) escolhendo `C` pelo **recall**: melhor `C = 0,1`, recall médio de **0,9163** na validação cruzada.
- Limiar de decisão do XGBoost no teste:

| Limiar | Precisão | Recall | F1 | Alertas |
|---|---|---|---|---|
| 0,10 | 0,1514 | 0,9082 | 0,2595 | 588 |
| 0,20 | 0,2627 | 0,8980 | 0,4065 | 335 |
| **0,30** | **0,3480** | **0,8878** | **0,5000** | **250** |
| 0,40 | 0,4223 | 0,8878 | 0,5724 | 206 |
| 0,50 | 0,4886 | 0,8776 | 0,6277 | 176 |

O limiar de **0,30** foi o escolhido seguindo a proposta do desafio: o recall sobe de 0,8776 para 0,8878 em relação ao limiar padrão, capturando mais fraudes ao custo de mais alertas (250 contra 176) para revisão manual. A própria tabela mostra um ponto de atenção: neste teste, 0,40 mantém o mesmo recall com menos alertas — antes de usar em produção, esse limiar deveria ser validado com dados novos, e não escolhido olhando o conjunto de teste.

## Explicabilidade: importância das variáveis e SHAP

A importância das variáveis do Random Forest e os valores SHAP (amostra de 1.000 transações do teste) concordam sobre o que mais pesa na decisão:

- Importância (Random Forest): **V14** (0,1561), **V10** (0,1539), **V4** (0,1264), **V12** (0,0953), **V17** (0,0732) e **V11** (0,0705).
- |SHAP| médio: **V12** (0,0674), **V14** (0,0666), **V4** (0,0618), **V10** (0,0529) e **V11** em seguida.

Ou seja, um grupo pequeno de componentes (V14, V10, V4, V12, V17, V11) concentra a decisão. Como `V1`–`V28` são componentes de PCA anonimizados, não é possível dizer o que cada um significa em termos de negócio — o SHAP mostra o peso e a direção do efeito no modelo, não uma explicação causal da fraude.

## O que foi feito diferente / escolhas próprias

Seguindo o roteiro sugerido nas aulas (explorar → preparar → treinar → avaliar → ajustar → explicar), as escolhas desta implementação foram:

- Usar `Amount_log` **no lugar** de `Amount` e descartar `Time` das entradas.
- Random Forest com 200 árvores e `class_weight='balanced_subsample'`; XGBoost com `scale_pos_weight` calculado da proporção do treino (≈ 577), 300 árvores, profundidade 4 e `learning_rate` 0,05.
- Comparar os três modelos na mesma tabela (precisão, recall, F1, ROC AUC e PR AUC) e plotar as curvas ROC e precisão-recall dos três juntos.
- Tabela de limiares do XGBoost (0,10 a 0,50) com o número de alertas, para deixar explícito o custo operacional de baixar o limiar.
- SHAP calculado sobre o Random Forest com amostra do teste, comparando o ranking do SHAP com o da importância das variáveis.
- Conclusões escritas no fim do notebook com os números obtidos, incluindo a ressalva sobre o limiar 0,40.

## Como executar

Abra o notebook no Google Colab (ou Jupyter) e execute as células em ordem. A base é baixada pelo link dentro do próprio notebook; `shap` é instalado na célula de explicabilidade se não estiver disponível. A célula dos modelos leva alguns minutos por causa do Random Forest com 200 árvores.

## Arquivos

- `deteccao-de-anomalias-em-transacoes.ipynb` — notebook completo, executado, com saídas salvas.
- `README.md` — este arquivo.
