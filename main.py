"""Detekcja anomalii w transakcjach finansowych (k-means).

Wykrywanie podejrzanych transakcji przy uzyciu algorytmu k-means i odleglosci
od centroidu. Dane: Kaggle Credit Card Fraud Detection.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)

RANDOM_STATE = 42
DATA_PATH = Path("data/creditcard.csv")
TRAIN_SIZE = 0.64
VAL_SIZE = 0.16
TEST_SIZE = 0.20
K_DEFAULT = 2
MAX_ITERS = 100
TOL = 1e-4
TRAIN_SAMPLE_LEGIT = 50_000

sns.set_theme(style="whitegrid")
np.random.seed(RANDOM_STATE)


# ---------------------------------------------------------------------------
# Implementacja k-means (algorytm Lloyda)
# ---------------------------------------------------------------------------
def pairwise_sq_distances(A, B):
    """Kwadraty odleglosci euklidesowych miedzy wierszami A (n,d) i B (m,d)."""
    A_sq = np.sum(A ** 2, axis=1, keepdims=True)
    B_sq = np.sum(B ** 2, axis=1, keepdims=True).T
    return A_sq + B_sq - 2 * A @ B.T


def kmeans(X, k, max_iters=MAX_ITERS, tol=TOL, random_state=RANDOM_STATE):
    """K-means: zwraca centroidy (k,d), etykiety klastrow (n,) i historie inercji."""
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    init_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = X[init_idx].copy()
    labels = np.zeros(n_samples, dtype=int)
    inertia_history = []

    for _ in range(max_iters):
        dists = pairwise_sq_distances(X, centroids)
        new_labels = np.argmin(dists, axis=1)
        inertia = np.sum(dists[np.arange(n_samples), new_labels])
        inertia_history.append(inertia)

        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            mask = new_labels == j
            if not np.any(mask):
                new_centroids[j] = X[rng.integers(0, n_samples)]
            else:
                new_centroids[j] = X[mask].mean(axis=0)

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        labels = new_labels
        if shift < tol:
            break

    return centroids, labels, inertia_history


def min_distance_to_centroids(X, centroids):
    """Minimalna odleglosc euklidesowa kazdego punktu do najblizszego centroidu."""
    dists_sq = pairwise_sq_distances(X, centroids)
    min_sq = np.min(dists_sq, axis=1)
    return np.sqrt(np.maximum(min_sq, 0.0))


def main():
    # -----------------------------------------------------------------------
    # 1. Wczytanie danych i EDA
    # -----------------------------------------------------------------------
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Brak pliku {DATA_PATH}. Pobierz creditcard.csv z Kaggle i umiesc w folderze data/."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Liczba probek: {len(df):,}")
    print(f"Liczba cech: {df.shape[1] - 1}")
    print(f"\nBrakujace wartosci: {df.isnull().sum().sum()} (lacznie)")
    print("\nRozklad Class (0=legalna, 1=fraud):")
    print(df["Class"].value_counts())
    print(f"\nUdzial fraud: {df['Class'].mean() * 100:.4f}%")

    # -----------------------------------------------------------------------
    # 2. Podzial train / val / test i normalizacja
    # -----------------------------------------------------------------------
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values
    y = df["Class"].values

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_ratio = VAL_SIZE / (TRAIN_SIZE + VAL_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nTrain: {len(X_train_scaled):,} | Val: {len(X_val_scaled):,} | Test: {len(X_test_scaled):,}")
    print(f"Fraud w train: {y_train.sum()} ({y_train.mean() * 100:.4f}%)")

    # Undersampling klasy wiekszosciowej tylko do uczenia k-means (przyspieszenie)
    legit_idx = np.where(y_train == 0)[0]
    fraud_idx = np.where(y_train == 1)[0]
    rng = np.random.default_rng(RANDOM_STATE)
    n_legit_sample = min(TRAIN_SAMPLE_LEGIT, len(legit_idx))
    legit_sample = rng.choice(legit_idx, size=n_legit_sample, replace=False)
    train_idx = np.concatenate([legit_sample, fraud_idx])
    rng.shuffle(train_idx)

    X_kmeans = X_train_scaled[train_idx]
    print(f"Probki do uczenia k-means: {len(X_kmeans):,} (legalne: {n_legit_sample:,}, fraud: {len(fraud_idx):,})")

    # -----------------------------------------------------------------------
    # 3. Wybor liczby klastrow (wykres lokcia)
    # -----------------------------------------------------------------------
    k_values = [2, 3, 5, 8]
    inertias = []
    for k in k_values:
        _, _, history = kmeans(X_kmeans, k=k)
        inertias.append(history[-1])

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertias, "o-", linewidth=2, markersize=8)
    plt.xlabel("Liczba klastrow (k)")
    plt.ylabel("Inercja (suma kwadratow odleglosci)")
    plt.title("Wykres lokcia - wybor k")
    plt.xticks(k_values)
    plt.tight_layout()
    plt.savefig("elbow.png", dpi=120)
    plt.close()

    # -----------------------------------------------------------------------
    # 4. Uczenie modelu k-means
    # -----------------------------------------------------------------------
    centroids, _, inertia_history = kmeans(X_kmeans, k=K_DEFAULT)
    print(f"\nLiczba iteracji: {len(inertia_history)}")
    print(f"Koncowa inercja (wlasna): {inertia_history[-1]:.2f}")

    sk_model = SklearnKMeans(n_clusters=K_DEFAULT, random_state=RANDOM_STATE, n_init=10)
    sk_model.fit(X_kmeans)
    print(f"Inercja sklearn (referencja): {sk_model.inertia_:.2f}")

    # -----------------------------------------------------------------------
    # 5. Odleglosc od centroidu jako score anomalii
    # -----------------------------------------------------------------------
    dist_train = min_distance_to_centroids(X_train_scaled, centroids)
    dist_val = min_distance_to_centroids(X_val_scaled, centroids)
    dist_test = min_distance_to_centroids(X_test_scaled, centroids)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(dist_train[y_train == 0], bins=80, alpha=0.7, label="Legalne", density=True)
    axes[0].hist(dist_train[y_train == 1], bins=40, alpha=0.7, label="Fraud", density=True)
    axes[0].set_xlabel("Odleglosc do centroidu")
    axes[0].set_ylabel("Gestosc")
    axes[0].set_title("Rozklad odleglosci (train)")
    axes[0].legend()
    axes[1].boxplot(
        [dist_train[y_train == 0], dist_train[y_train == 1]],
        tick_labels=["Legalne", "Fraud"],
    )
    axes[1].set_ylabel("Odleglosc")
    axes[1].set_title("Porownanie klas")
    plt.tight_layout()
    plt.savefig("distances.png", dpi=120)
    plt.close()

    # -----------------------------------------------------------------------
    # 6. Analiza wplywu progu odciecia (na zbiorze walidacyjnym)
    # -----------------------------------------------------------------------
    percentiles = np.arange(90.0, 99.95, 0.1)
    thresholds = np.percentile(dist_train, percentiles)

    rows = []
    for pct, thresh in zip(percentiles, thresholds):
        y_pred = (dist_val > thresh).astype(int)
        rows.append({
            "percentile": pct,
            "threshold": thresh,
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
        })

    metrics_df = pd.DataFrame(rows)
    best_row = metrics_df.loc[metrics_df["f1"].idxmax()]
    best_threshold = best_row["threshold"]
    best_percentile = best_row["percentile"]

    print("\nOptymalny prog (maks. F1 na val):")
    print(best_row.to_string())

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(metrics_df["percentile"], metrics_df["precision"], label="Precision", linewidth=2)
    ax.plot(metrics_df["percentile"], metrics_df["recall"], label="Recall", linewidth=2)
    ax.plot(metrics_df["percentile"], metrics_df["f1"], label="F1-score", linewidth=2)
    ax.axvline(best_percentile, color="gray", linestyle="--", label=f"Wybrany prog (p={best_percentile:.1f})")
    ax.set_xlabel("Percentyl odleglosci (train)")
    ax.set_ylabel("Wartosc metryki")
    ax.set_title("Wplyw progu odciecia na metryki (zbior walidacyjny)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("threshold_analysis.png", dpi=120)
    plt.close()

    # -----------------------------------------------------------------------
    # 7. Ewaluacja na zbiorze testowym
    # -----------------------------------------------------------------------
    y_pred_test = (dist_test > best_threshold).astype(int)

    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred_test),
        "precision": precision_score(y_test, y_pred_test, zero_division=0),
        "recall": recall_score(y_test, y_pred_test, zero_division=0),
        "f1": f1_score(y_test, y_pred_test, zero_division=0),
    }

    print("\nMetryki na zbiorze testowym:")
    for name, value in test_metrics.items():
        print(f"  {name:10s}: {value:.4f}")

    # -----------------------------------------------------------------------
    # 8. Macierz pomylek
    # -----------------------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred_test)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: legalna", "Pred: fraud"],
        yticklabels=["True: legalna", "True: fraud"],
        ax=ax,
    )
    ax.set_title("Macierz pomylek (test)")
    ax.set_ylabel("Rzeczywista klasa")
    ax.set_xlabel("Predykcja")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    plt.close()
    print(f"\nTN={tn:,}  FP={fp:,}  FN={fn:,}  TP={tp:,}")

    # -----------------------------------------------------------------------
    # 9. Krzywa ROC
    # -----------------------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, dist_test)
    auc = roc_auc_score(y_test, dist_test)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Losowy klasyfikator")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Krzywa ROC - score = odleglosc do centroidu")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=120)
    plt.close()
    print(f"ROC AUC: {auc:.4f}")
    print("\nWykresy zapisane: elbow.png, distances.png, threshold_analysis.png, confusion_matrix.png, roc_curve.png")


if __name__ == "__main__":
    main()
