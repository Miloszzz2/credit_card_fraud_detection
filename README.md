# Detekcja anomalii w transakcjach finansowych (k-means)

Projekt wykrywania podejrzanych transakcji kartowych metodą **k-means** z wykorzystaniem odległości od centroidu jako score anomalii.

## Wymagania

- Środowisko Conda **`mpsi`** (pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter)
- [`requirements.txt`](requirements.txt) — lista referencyjna pakietów

```bash
conda activate mpsi
```

## Dane

Pobierz zbiór [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) z Kaggle i umieść plik jako:

```
data/creditcard.csv
```

## Uruchomienie

```bash
conda activate mpsi
jupyter notebook main.ipynb
```

Uruchom wszystkie komórki notebooka od góry do dołu.

## Metodologia

1. Normalizacja cech (`StandardScaler`) na zbiorze treningowym.
2. Własna implementacja k-means (algorytm Lloyda).
3. Wykrywanie anomalii: odległość euklidesowa do najbliższego centroidu.
4. Dobór progu odcięcia na zbiorze walidacyjnym (maksymalizacja F1).
5. Ewaluacja na teście: accuracy, precision, recall, F1, macierz pomyłek, krzywa ROC.

## Uwaga o metrykach

Zbiór jest silnie niezbalansowany (~0,17% transakcji fraud). Wysoka **accuracy** nie oznacza dobrego modelu — kluczowe są **recall** (wykrycie fraud) i **F1-score**.
