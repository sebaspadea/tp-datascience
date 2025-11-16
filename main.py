import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

data = pd.read_csv('Sleep_health.csv')

# print(data.head())
# print(data.info())

data = data.drop('Person ID', axis=1)
data['Sleep Disorder'] = data['Sleep Disorder'].fillna('None')

y = data['Sleep Disorder']
X = data.drop('Sleep Disorder', axis=1)

columnas_categoricas = ['Gender', 'Occupation', 'BMI Category', 'Blood Pressure']
X = pd.get_dummies(X, columns=columnas_categoricas, drop_first=True)

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3, random_state=14142135)

param_grid = {'min_samples_split': [2,5,10,20], 'max_depth': [3,4,5,None]}
grid = GridSearchCV(DecisionTreeClassifier(),param_grid=param_grid, cv=5)
grid.fit(X_train,Y_train)

print(f'Mejores params: {grid.best_params_}')
print(f'Mejor puntaje: {grid.best_score_}')

model = grid.best_estimator_
y_pred = model.predict(X_test)

print(accuracy_score(Y_test, y_pred))
print(confusion_matrix(Y_test, y_pred))
print(classification_report(Y_test, y_pred, zero_division=0))

plt.figure(figsize=(15,15))
plot_tree(model, feature_names=X.columns, class_names=model.classes_, filled=True)
plt.show()
