"""
Name:MALAIKA & MANAHIL | Roll No: [2258422,2258419] | Course: BSCS-AI (SPRING-2026)
Module 2: Data Pipeline, EDA, KNN (Classifier & Regressor) & K-Means
Description: Loads 'canteen_orders.csv' (or generates it if missing), cleans NaNs
             and outliers, clusters dining sectors, and trains KNN models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error


def generate_dataset(filename="canteen_orders.csv", seed=42):
    """Generates 350 synthetic canteen order records if CSV is not present."""
    np.random.seed(seed)
    n = 350
    prep = np.random.randint(1, 6, n)
    crowd = np.random.randint(10, 100, n).astype(float)
    dist = np.round(np.random.uniform(5, 120, n), 2)
    cal = np.random.randint(150, 1100, n)
    spice = np.random.randint(1, 5, n)
    meal = np.random.choice(["Snack", "FastFood", "DesiMeal", "Beverage"], n)

    time_min = np.round(np.clip(prep * 2.5 + crowd * 0.08 + dist * 0.05 + np.random.normal(0, 1.5, n), 3, 45), 2)
    score = prep * 2 + (crowd / 20.0) + (dist / 30.0)
    risk = ["Low" if s < 8.5 else ("Medium" if s < 12.5 else "High") for s in score]

    df = pd.DataFrame({
        "prep_complexity": prep, "crowd_level": crowd, "distance_meters": dist,
        "calories": cal, "spice_level": spice, "meal_type": meal,
        "delivery_time": time_min, "risk_class": risk
    })
    df.loc[5:12, "crowd_level"] = np.nan
    df.loc[20:24, "distance_meters"] = np.nan
    df.loc[0, "distance_meters"], df.loc[1, "crowd_level"] = 999.0, 500.0
    df.to_csv(filename, index=False)
    return df


def prepare_data(filename="canteen_orders.csv", show_plots=True):
    """Loads CSV dataset, performs EDA, cleans data, clusters, and scales features."""
    if not os.path.exists(filename):
        generate_dataset(filename)
    df = pd.read_csv(filename)

    print(f"\n--- DATASET OVERVIEW ({filename}) ---")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())

    # Clean missing values & clip outliers using NumPy
    df["crowd_level"] = np.clip(df["crowd_level"].fillna(df["crowd_level"].median()), 10, 100)
    df["distance_meters"] = np.clip(df["distance_meters"].fillna(df["distance_meters"].median()), 5, 120)

    # Encode categorical columns
    meal_enc = LabelEncoder()
    df["meal_encoded"] = meal_enc.fit_transform(df["meal_type"])
    df["risk_encoded"] = df["risk_class"].map({"Low": 0, "Medium": 1, "High": 2})

    # Elbow Method for K-Means (k=1 to 5)
    inertias = []
    for k in range(1, 6):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(df[["crowd_level", "distance_meters"]])
        inertias.append(km.inertia_)

    # K-Means Clustering (k=3 sectors)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["sector"] = kmeans.fit_predict(df[["crowd_level", "distance_meters"]])
    print("\nK-Means Sectors (k=3): 0=Near/Quiet, 1=Mid/Moderate, 2=Far/Crowded")

    if show_plots:
        plt.figure(figsize=(5, 3.5))
        plt.plot(range(1, 6), inertias, "bo-")
        plt.title("K-Means Elbow Method")
        plt.xlabel("Clusters (k)")
        plt.ylabel("Inertia")
        plt.tight_layout()
        plt.show()

        fig, ax = plt.subplots(2, 2, figsize=(10, 7))
        df["risk_class"].value_counts().plot(kind="bar", ax=ax[0, 0], title="1. Risk Class Distribution")
        ax[0, 1].hist(df["delivery_time"], bins=15, edgecolor="black")
        ax[0, 1].set_title("2. Delivery Time Histogram")
        ax[1, 0].boxplot([df["crowd_level"], df["distance_meters"]], tick_labels=["Crowd%", "Dist(m)"])
        ax[1, 0].set_title("3. Boxplot (Cleaned)")
        ax[1, 1].scatter(df["crowd_level"], df["distance_meters"], c=df["sector"], cmap="viridis")
        ax[1, 1].scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c="red", marker="X", s=150)
        ax[1, 1].set_title("4. K-Means Clusters & Centroids")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(6, 4))
        cols = ["prep_complexity", "crowd_level", "distance_meters", "calories", "spice_level", "delivery_time", "risk_encoded"]
        plt.imshow(df[cols].corr(), cmap="coolwarm")
        plt.colorbar()
        plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
        plt.yticks(range(len(cols)), cols)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()

    features = ["prep_complexity", "crowd_level", "distance_meters", "calories", "spice_level", "meal_encoded", "sector"]
    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        df[features].values, df["risk_encoded"].values, df["delivery_time"].values, test_size=0.20, random_state=42
    )

    scaler = StandardScaler().fit(X_train)  # Fit on training data ONLY
    return {
        "X_train": scaler.transform(X_train), "X_test": scaler.transform(X_test),
        "yc_train": yc_train, "yc_test": yc_test, "yr_train": yr_train, "yr_test": yr_test,
        "scaler": scaler, "kmeans": kmeans, "meal_encoder": meal_enc
    }


def train_knn(data, show_plots=True):
    """Tunes KNN Classifier (k=3,5,7,9 & metrics) via CV and trains KNN Regressor."""
    print("\n--- KNN TUNING (5-FOLD CV) ---")
    best_acc, best_k, best_m, euclid_scores = 0, 3, "euclidean", []
    for m in ["euclidean", "manhattan"]:
        for k in [3, 5, 7, 9]:
            acc = cross_val_score(KNeighborsClassifier(n_neighbors=k, metric=m), data["X_train"], data["yc_train"], cv=5).mean()
            print(f"k={k} | metric={m:<9} | CV Acc={acc:.4f}")
            if m == "euclidean":
                euclid_scores.append(acc)
            if acc > best_acc:
                best_acc, best_k, best_m = acc, k, m

    if show_plots:
        plt.figure(figsize=(5, 3))
        plt.plot([3, 5, 7, 9], euclid_scores, "bo-")
        plt.title("KNN Validation Accuracy vs k")
        plt.xlabel("k")
        plt.ylabel("Accuracy")
        plt.tight_layout()
        plt.show()

    knn_clf = KNeighborsClassifier(n_neighbors=best_k, metric=best_m).fit(data["X_train"], data["yc_train"])
    print(f"Best KNN Test Acc: {accuracy_score(data['yc_test'], knn_clf.predict(data['X_test'])):.4f}")

    knn_reg = KNeighborsRegressor(n_neighbors=best_k, metric=best_m).fit(data["X_train"], data["yr_train"])
    preds = knn_reg.predict(data["X_test"])
    print(f"KNN Regressor -> MAE: {mean_absolute_error(data['yr_test'], preds):.3f} | MSE: {mean_squared_error(data['yr_test'], preds):.3f}")
    return knn_clf, knn_reg


def run_module2():
    """Executes Module 2 pipeline and tests K-Means sector assignment."""
    path = input("Enter CSV filename (press Enter for 'canteen_orders.csv'): ").strip() or "canteen_orders.csv"
    data = prepare_data(filename=path, show_plots=True)
    knn_clf, knn_reg = train_knn(data, show_plots=True)
    try:
        c = float(input("Enter Crowd % (10-100) for K-Means test: "))
        d = float(input("Enter Distance m (5-120) for K-Means test: "))
        if 10 <= c <= 100 and 5 <= d <= 120:
            sec = data["kmeans"].predict(pd.DataFrame([[c, d]], columns=["crowd_level", "distance_meters"]))[0]
            print(f"Assigned Canteen Sector: Cluster {sec}")
        else:
            print("Values out of valid range.")
    except ValueError:
        print("Invalid input! Enter numeric values only.")
    return data, knn_clf, knn_reg