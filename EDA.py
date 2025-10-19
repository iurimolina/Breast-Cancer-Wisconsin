# %%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


# %%
df = pd.read_csv('data/data-1.csv')
df
# %%
X = df.iloc[:, 2:-1]
X
# %%
y = df.iloc[:, 1]
y = y.replace({'M': 1, 'B': 0})
y
# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=10)
# %%

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_train_scaled

# %%

X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
X_test_scaled
# %%
pca_initial = PCA(random_state=10)
pca_initial.fit(X_train_scaled)
# %%
pca_initial.explained_variance_ratio_
# %%
cumulative_variance = np.cumsum(pca_initial.explained_variance_ratio_)
n_components_70 = np.argmax(cumulative_variance >= 0.70) + 1
print(f'Número de componentes para 70% da variância: {n_components_70}')
print(f'Variância acumulada: {cumulative_variance[n_components_70-1]:.4f}')
# %%
pca = PCA(n_components=n_components_70, random_state=10)
pca.fit(X_train_scaled)
X_train_pca = pca.transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
# %%

params = {'max_depth': [3, None],
          'min_samples_split': [2, 10]}
estimator = DecisionTreeClassifier(random_state=10)
grid = GridSearchCV(estimator, params, cv=5, scoring='accuracy')
grid.fit(X_train_pca, y_train)
# %%
grid.cv_results_
grid.best_params_
grid.best_index_
grid.best_score_
grid.best_estimator_
# %%
base_estimator = DecisionTreeClassifier(max_depth=3, min_samples_split=2, random_state=10)

bagging = BaggingClassifier(estimator=base_estimator, n_estimators=100, random_state=10)
bagging.fit(X_train_pca, y_train)
# %%
y_pred = bagging.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)
print(f'Acurácia do BaggingClassifier: {accuracy:.4f}')
# %%
base_estimator.fit(X_train_pca, y_train)
y_pred_base = base_estimator.predict(X_test_pca)
accuracy_base = accuracy_score(y_test, y_pred_base)
print(f'Acurácia do modelo base: {accuracy_base:.4f}')

# %%

from sklearn.tree import plot_tree

plt.figure(figsize=(20, 10))

plot_tree(base_estimator, filled=True, feature_names=[f'PC{i+1}' for i in range(n_components_70)], 
          class_names=['Benigno', 'Maligno'], fontsize=10)
plt.title('Árvore de Decisão (Modelo Base)', fontsize=16)
plt.tight_layout()
plt.show()
# %%
plt.figure(figsize=(10, 6))
bars = plt.bar(['Modelo Base', 'Bagging'], [accuracy_base, accuracy], color=['skyblue', 'coral'])
plt.ylabel('Acurácia')
plt.title('Comparação de Acurácia: Modelo Base vs Bagging')
plt.ylim([0.9, 1.0])
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontsize=12)
plt.tight_layout()
plt.show()

# %%
plt.figure(figsize=(10, 6))
plt.plot(cumulative_variance, marker='o', linestyle='-', linewidth=2, markersize=8)
plt.axhline(y=0.70, color='r', linestyle='--', label='70% de variância')
plt.axvline(x=n_components_70-1, color='g', linestyle='--', label=f'{n_components_70} componentes')
plt.xlabel('Número de Componentes')
plt.ylabel('Variância Explicada Acumulada')
plt.title('Variância Explicada por Componente Principal')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# %%
