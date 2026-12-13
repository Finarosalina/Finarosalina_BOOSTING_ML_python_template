[English](README.md) | [Español](README.es.md)

# Predicción de diabetes con modelos de boosting

Comparación de algoritmos de boosting (Gradient Boosting, XGBoost, AdaBoost y LightGBM) para predecir diabetes, priorizando el **recall de la clase diabética**: en un cribado, no detectar a un paciente diabético es más grave que una falsa alarma.

Proyecto realizado en el bootcamp de Data Science de 4Geeks Academy (2025).

## Datos

- Dataset Pima Indians Diabetes (variables clínicas como embarazos, glucosa, presión arterial, insulina, IMC…), ya limpio y dividido en mi proyecto anterior de Random Forest.
- 513 muestras de entrenamiento y 129 de test, con 7 variables.
- Variable objetivo desbalanceada: aproximadamente un tercio son diabéticos (en test, 90 no diabéticos y 39 diabéticos).

## Proceso

1. Modelos base: Gradient Boosting, XGBoost, AdaBoost y LightGBM.
2. Ajuste de hiperparámetros con `GridSearchCV` (validación cruzada de 5 folds), usando el **recall** como métrica.
3. Tratamiento del desbalance en LightGBM con `is_unbalance=True`, más regularización L1/L2 (`reg_alpha`, `reg_lambda`) y árboles menos profundos para reducir el sobreajuste.
4. Modelos entrenados guardados con `joblib`.

## Resultados (test)

| Modelo | Accuracy | Recall (diabético) | F1 (diabético) |
|---|---|---|---|
| Gradient Boosting | 0,81 | 0,56 | 0,65 |
| XGBoost | 0,81 | 0,59 | 0,65 |
| AdaBoost | **0,83** | 0,54 | **0,66** |
| AdaBoost (GridSearch, recall) | 0,78 | 0,56 | 0,60 |
| LightGBM (por defecto) | 0,73 | 0,59 | 0,57 |
| LightGBM (balanceado + regularizado) | 0,72 | **0,64** | 0,58 |

## Conclusiones

- AdaBoost obtiene la mejor accuracy global, pero no detecta casi la mitad de los diabéticos.
- LightGBM por defecto sobreajusta mucho (accuracy del 100 % en entrenamiento frente al 73 % en test).
- Balancear las clases y regularizar LightGBM da el mejor recall (0,64) a costa de algo de accuracy. Es la opción preferible para un cribado.
- Todos los modelos tienen dificultades con la clase minoritaria, lo que refleja las limitaciones de un dataset pequeño (unos 640 registros).

## Posibles mejoras

- Ajustar el umbral de decisión con curvas precision-recall.
- Probar remuestreo (SMOTE) y calibración de probabilidades.
- Ingeniería de variables (por ejemplo, tratar los ceros en insulina o presión arterial como valores ausentes).

## Tecnologías

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · joblib · Jupyter

## Estructura del repositorio

```
data/processed/     # divisiones train/test
models/             # modelos guardados (.joblib)
src/
  explore.ipynb     # modelado y evaluación
  app.py            # código exportado del notebook
requirements.txt
```

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook src/explore.ipynb
```

Basado en la plantilla de proyectos de data science de 4Geeks Academy.

## Autora

María Pais Fajin — [GitHub](https://github.com/Finarosalina) · [LinkedIn](https://www.linkedin.com/in/maria-pais-fajin)
