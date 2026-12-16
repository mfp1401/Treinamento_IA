# Aula 8.2 — Exercício Guiado: LazyPredict
# Instalar antes (no terminal): pip install lazypredict==0.4.0



import sys
import inspect
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, roc_auc_score
)

from lazypredict.Supervised import LazyClassifier


# =============================================================
# 2. Imports e versões
# =============================================================
print("Python:", sys.version.split()[0])
for pacote in ["numpy", "pandas", "scikit-learn", "lazypredict"]:
    try:
        print(f"{pacote:13} {version(pacote)}")
    except Exception as erro:
        print(f"{pacote:13} Não foi possível consultar: {erro}")


# =============================================================
# 3. Carregar o dataset
# =============================================================
dados = load_breast_cancer()
X = dados.data
y = dados.target

print("Formato de X:", X.shape)
print("Formato de y:", y.shape)
print("Nomes das classes:", dados.target_names)
print("Quantidade de características:", len(dados.feature_names))


# =============================================================
# 4. Explorar os dados
# =============================================================
df = pd.DataFrame(X, columns=dados.feature_names)
df["target"] = y
print(df.head())

# 4.1 Estatísticas descritivas
print(df.describe().T)

# 4.2 Distribuição das classes
contagem = pd.Series(y).value_counts().sort_index()
rotulos = [dados.target_names[i] for i in contagem.index]

plt.figure(figsize=(7, 4))
plt.bar(rotulos, contagem.values)
plt.title("Distribuição das classes")
plt.xlabel("Classe")
plt.ylabel("Quantidade")
plt.grid(axis="y", alpha=0.25)
plt.show()

print(pd.DataFrame({"Classe": rotulos, "Quantidade": contagem.values}))


# =============================================================
# 5. Separar treinamento (60%), validação (20%) e teste (20%)
# =============================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

print("Treinamento:", X_train.shape, y_train.shape)
print("Validação:  ", X_valid.shape, y_valid.shape)
print("Teste:      ", X_test.shape, y_test.shape)

# 5.1 Conferir a proporção das classes
def mostrar_proporcao(nome, y_conjunto):
    proporcoes = pd.Series(y_conjunto).value_counts(normalize=True).sort_index()
    print(f"\n{nome}")
    for classe, proporcao in proporcoes.items():
        print(f"{dados.target_names[classe]}: {proporcao:.1%}")

mostrar_proporcao("Treinamento", y_train)
mostrar_proporcao("Validação", y_valid)
mostrar_proporcao("Teste", y_test)


# =============================================================
# 6. Linha de base com DummyClassifier
# =============================================================
baseline = DummyClassifier(strategy="prior")
baseline.fit(X_train, y_train)
pred_baseline = baseline.predict(X_valid)

acc_dummy = accuracy_score(y_valid, pred_baseline)
bal_dummy = balanced_accuracy_score(y_valid, pred_baseline)

print(f"Dummy Accuracy:          {acc_dummy:.4f}")
print(f"Dummy Balanced Accuracy: {bal_dummy:.4f}")

# 6.1 Matriz de confusão do baseline
cm_dummy = confusion_matrix(y_valid, pred_baseline, labels=[0, 1])
print(pd.DataFrame(
    cm_dummy,
    index=["Real: malignant", "Real: benign"],
    columns=["Previsto: malignant", "Previsto: benign"]
))


# =============================================================
# 7. Conferir a assinatura do método fit
# =============================================================
print(inspect.signature(LazyClassifier.fit))


# =============================================================
# 8. Criar o LazyClassifier
# =============================================================
clf = LazyClassifier(
    verbose=0,
    ignore_warnings=True,
    custom_metric=None,
    predictions=True
)


# =============================================================
# 9. Executar a comparação
# =============================================================
modelos, previsoes = clf.fit(
    X_train,
    X_valid,
    y_train,
    y_valid
)
print("Comparação concluída.")


# =============================================================
# 10. Examinar a tabela de resultados
# =============================================================
print(modelos.head(10))
print("Formato:", modelos.shape)
print("Colunas:", modelos.columns.tolist())

# 10.1 Conferir as métricas disponíveis
metricas = ["Accuracy", "Balanced Accuracy", "ROC AUC", "F1 Score", "Time Taken"]
for metrica in metricas:
    print(f"{metrica:20} -> {metrica in modelos.columns}")


# =============================================================
# 11. Criar um ranking (ROC AUC, ou Balanced Accuracy se não houver)
# =============================================================
if "ROC AUC" in modelos.columns:
    metrica_rank = "ROC AUC"
else:
    metrica_rank = "Balanced Accuracy"

ranking = modelos.sort_values(by=metrica_rank, ascending=False).copy()
print("Métrica utilizada:", metrica_rank)
print(ranking.head(10))

# 11.1 Comparar com o DummyClassifier: Ganho = BA_modelo - BA_Dummy
if "Balanced Accuracy" in modelos.columns:
    modelos["Ganho sobre Dummy"] = modelos["Balanced Accuracy"] - bal_dummy
    ranking_ganho = modelos.sort_values(by="Ganho sobre Dummy", ascending=False)
    print(ranking_ganho[["Balanced Accuracy", "Ganho sobre Dummy"]].head(10))
else:
    print("Balanced Accuracy não está disponível nesta execução.")


# =============================================================
# 12. Visualizar os dez melhores modelos
# =============================================================
top10 = ranking.head(10)

plt.figure(figsize=(10, 6))
plt.barh(top10.index, top10[metrica_rank])
plt.gca().invert_yaxis()
plt.title(f"Top 10 modelos por {metrica_rank}")
plt.xlabel(metrica_rank)
plt.ylabel("Modelo")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.show()


# =============================================================
# 13. Comparar desempenho e tempo
# =============================================================
if "Time Taken" in modelos.columns:
    plt.figure(figsize=(9, 5))
    plt.scatter(modelos["Time Taken"], modelos[metrica_rank])
    plt.title("Desempenho versus tempo de execução")
    plt.xlabel("Time Taken (segundos)")
    plt.ylabel(metrica_rank)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
else:
    print("Time Taken não está disponível nesta execução.")


# =============================================================
# 14. Examinar as previsões
# =============================================================
print("Tipo:", type(previsoes))
print("Formato:", previsoes.shape)
print("Colunas:", previsoes.columns.tolist())
print(previsoes.head())

# 14.1 Avaliar as previsões do primeiro colocado
melhor_modelo = ranking.index[0]
print("Primeiro colocado:", melhor_modelo)

if melhor_modelo in previsoes.columns:
    y_pred_melhor = previsoes[melhor_modelo]
    print(classification_report(
        y_valid, y_pred_melhor,
        target_names=dados.target_names,
        zero_division=0
    ))

    cm_melhor = confusion_matrix(y_valid, y_pred_melhor, labels=[0, 1])
    print(pd.DataFrame(
        cm_melhor,
        index=["Real: malignant", "Real: benign"],
        columns=["Previsto: malignant", "Previsto: benign"]
    ))
else:
    print("As previsões desse modelo não foram encontradas.")


# =============================================================
# 15. Investigar possíveis falhas
# =============================================================
erros = getattr(clf, "errors", None)
print("Erros registrados:")
print(erros)

colunas_previsoes = set(getattr(previsoes, "columns", []))
modelos_sem_previsoes = set(modelos.index) - colunas_previsoes
print("\nModelos sem coluna de previsões:")
print(modelos_sem_previsoes)


# =============================================================
# 16. Extensão: regressão com LazyRegressor (dataset Diabetes)
# =============================================================
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from lazypredict.Supervised import LazyRegressor

Xd, yd = load_diabetes(return_X_y=True)

# mesma lógica 60/20/20, sem stratify (o alvo é contínuo)
Xd_temp, Xd_test, yd_temp, yd_test = train_test_split(
    Xd, yd, test_size=0.20, random_state=42
)
Xd_train, Xd_valid, yd_train, yd_valid = train_test_split(
    Xd_temp, yd_temp, test_size=0.25, random_state=42
)

reg = LazyRegressor(
    verbose=0,
    ignore_warnings=True,
    custom_metric=mean_absolute_error
)
modelos_reg, previsoes_reg = reg.fit(Xd_train, Xd_valid, yd_train, yd_valid)

print("Colunas:", modelos_reg.columns.tolist())
print(modelos_reg.head(10))

# 16.1 Posição do DummyRegressor na tabela
if "DummyRegressor" in modelos_reg.index:
    posicao_dummy = list(modelos_reg.index).index("DummyRegressor") + 1
    print(f"DummyRegressor: posição {posicao_dummy} de {len(modelos_reg)}")
    print(modelos_reg.loc["DummyRegressor"])

# 16.2 Modelos piores do que prever a média (R² negativo)
if "R-Squared" in modelos_reg.columns:
    negativos = modelos_reg[modelos_reg["R-Squared"] < 0]
    print("Modelos com R² negativo:", negativos.index.tolist())


# =============================================================
# 17. Ficha de shortlist (com os números desta execução)
# =============================================================
shortlist = modelos.sort_values(by="Balanced Accuracy", ascending=False).head(3)

print("\nFICHA DE SHORTLIST")
print("Métrica de referência: Balanced Accuracy")
print("Três candidatos:")
for nome, linha in shortlist.iterrows():
    print(f"  {nome:30} BA = {linha['Balanced Accuracy']:.4f}   "
          f"Accuracy = {linha['Accuracy']:.4f}   "
          f"tempo = {linha['Time Taken']:.3f} s   "
          f"ganho sobre o Dummy = {linha['Balanced Accuracy'] - bal_dummy:+.4f}")
print(f"Dummy: Accuracy = {acc_dummy:.4f}   BA = {bal_dummy:.4f}")


# =============================================================
# 18. Interpretar os resultados (respostas da conclusão)
# =============================================================
mais_rapido = modelos.drop(index="DummyClassifier", errors="ignore")["Time Taken"].idxmin()
melhor_auc = modelos["ROC AUC"].idxmax() if "ROC AUC" in modelos.columns else "ROC AUC indisponível"
melhor_ba = modelos["Balanced Accuracy"].idxmax()

respostas = {
    1: f"Foram comparados {modelos.shape[0]} modelos nesta execução "
       f"({len(erros or {})} estimadores falharam e ficaram fora da tabela).",
    2: f"Melhor ROC AUC: {melhor_auc}"
       + (f" ({modelos.loc[melhor_auc, 'ROC AUC']:.4f})." if "ROC AUC" in modelos.columns else "."),
    3: f"Melhor Balanced Accuracy: {melhor_ba} ({modelos.loc[melhor_ba, 'Balanced Accuracy']:.4f}).",
    4: f"Mais rápido (sem contar o Dummy): {mais_rapido} ({modelos.loc[mais_rapido, 'Time Taken']:.3f} s).",
    5: "Não. A primeira linha só reflete a ordenação por uma métrica, numa única divisão "
       "dos dados e com hiperparâmetros padrão. Vários modelos ficam muito próximos, "
       "e a diferença pode mudar com outra divisão.",
    6: "Não. O LazyPredict usa as configurações iniciais de cada estimador. "
       "Não há busca sistemática de hiperparâmetros.",
    7: "Para comparar os candidatos em dados que não foram usados no treino, "
       "sem gastar o conjunto de teste.",
    8: "Depois de ter uma shortlist: os poucos candidatos que superam o Dummy com folga "
       "e se mantêm bem na validação cruzada. O tuning vai só para eles.",
    9: "Porque todas as decisões foram tomadas olhando a validação. O teste, usado uma "
       "única vez no final, é a estimativa honesta do desempenho em dados novos."
}

for numero, resposta in respostas.items():
    print(f"{numero}. {resposta}")


# =============================================================
# 19. Quiz (perguntas 1 a 20)
# =============================================================
#
# 1. O que é LazyPredict?
#    Uma biblioteca Python que treina dezenas de modelos com as configurações padrão, com
#    poucas linhas de código, e devolve uma tabela comparando as métricas e o tempo de
#    cada um. Serve para uma primeira comparação, antes de qualquer ajuste.
#
# 2. O que significa linha de base?
#    É uma referência inicial de desempenho. Mostra o mínimo que um modelo precisa superar
#    e quais famílias de algoritmos merecem ser investigadas.
#
# 3. LazyClassifier vs. LazyRegressor?
#    O LazyClassifier é para alvos com classes (classificação) e usa Accuracy, Balanced
#    Accuracy, F1 e ROC AUC. O LazyRegressor é para alvos com valores contínuos
#    (regressão) e usa R², R² ajustado e RMSE. A escolha depende do tipo do alvo.
#
# 4. O que o método fit recebe?
#    Quatro argumentos, nesta ordem: as características de treino, as características de
#    avaliação, os rótulos de treino e os rótulos de avaliação (X_train, X_valid, y_train,
#    y_valid). No exercício, o conjunto de avaliação é a validação, e o teste fica
#    guardado.
#
# 5. O que a tabela de resultados apresenta?
#    Uma linha por modelo, com o nome do modelo como índice, e as colunas de métricas
#    (Accuracy, Balanced Accuracy, ROC AUC, F1 Score) e o tempo (Time Taken). Com
#    predictions=True, também devolve as previsões de cada modelo.
#
# 6. Qual o significado de Accuracy?
#    A proporção de acertos sobre o total: (VP + VN) / (VP + VN + FP + FN). Funciona bem
#    com classes equilibradas, mas engana com classes desbalanceadas.
#
# 7. O que é Balanced Accuracy?
#    A média do recall de cada classe. Dá o mesmo peso a todas as classes, por isso é
#    melhor quando as classes são desbalanceadas. Um modelo que chuta sempre a classe
#    maior fica com 0,5 no caso binário.
#
# 8. Precision vs. Recall?
#    A precision responde: dos que o modelo previu como positivos, quantos eram positivos?
#    Ela cai com os falsos alarmes. O recall responde: dos positivos reais, quantos o
#    modelo encontrou? Ele cai com os positivos perdidos.
#
# 9. O que é F1 Score?
#    A média harmônica entre precision e recall: 2·P·R / (P + R). Se uma das duas for
#    baixa, o F1 também fica baixo.
#
# 10. O que é ROC AUC?
#    Mede a capacidade do modelo de ordenar os casos, colocando os positivos acima dos
#    negativos, considerando todos os limiares. 1,0 é a ordenação perfeita, e 0,5 equivale
#    a sortear. Não é acurácia: um modelo pode ordenar bem e errar com o limiar padrão.
#
# 11. O que significa Time Taken?
#    O tempo, em segundos, para treinar e avaliar cada modelo. Depende do hardware e da
#    carga da máquina, então só serve para comparar modelos dentro da mesma execução.
#
# 12. Faz tuning completo por padrão?
#    Não. O uso padrão roda cada estimador com as configurações iniciais, sem busca
#    sistemática de hiperparâmetros.
#
# 13. A maior acurácia indica o melhor modelo?
#    Não. A métrica deve ser escolhida conforme o objetivo, e a primeira linha é só uma
#    ordenação. Com classes desbalanceadas, a acurácia pode esconder um modelo que erra a
#    classe menor. Também é preciso olhar o tempo, a estabilidade e a validação cruzada.
#
# 14. Por que alguns modelos podem falhar?
#    Alguns não aceitam certos dados (o CategoricalNB não aceita valores negativos),
#    alguns precisam de parâmetros obrigatórios (StackingClassifier,
#    SelfTrainingClassifier), outros têm problemas numéricos
#    (QuadraticDiscriminantAnalysis com colunas muito correlacionadas), e alguns dependem
#    de pacotes opcionais. Na minha execução, 6 estimadores falharam.
#
# 15. O que significa ignore_warnings?
#    Esconde os avisos dos estimadores durante a execução. Não corrige os problemas, só
#    deixa de mostrá-los. Para diagnosticar, é preciso rodar com ignore_warnings=False.
#
# 16. Por que precisamos de um DummyClassifier?
#    Ele é o piso: ignora as características e prevê sempre a classe mais frequente. Na
#    minha execução, teve Accuracy de 0,6228 e Balanced Accuracy de 0,5. Um candidato só
#    vale a pena se superar o Dummy com folga.
#
# 17. Por que reservar um teste final?
#    Porque todas as escolhas são feitas olhando a validação, e com isso a seleção acaba
#    se adaptando a ela. O teste, usado uma única vez no final, dá uma estimativa honesta
#    do desempenho em dados novos.
#
# 18. Quantos modelos rodam em todas as versões?
#    Não existe um número fixo. A quantidade depende da versão da biblioteca, das
#    dependências opcionais instaladas, do sistema e dos estimadores que falham. Na minha
#    execução foram 24 modelos de classificação, e 6 falharam. A quantidade real é a de
#    modelos.shape[0].
#
# 19. Papel do LazyPredict antes do Optuna?
#    Fazer a triagem: descobrir rapidamente quais famílias de modelos parecem promissoras.
#    Depois, o Optuna faz o ajuste fino dos hiperparâmetros só desses candidatos, o que
#    economiza tempo.
#
# 20. Quando avançar para a otimização?
#    Quando já existe uma shortlist de poucos candidatos que superam o Dummy com folga na
#    métrica certa e que se confirmam na validação cruzada. Aí o tuning é aplicado só a
#    eles, e o teste é usado uma única vez no final.