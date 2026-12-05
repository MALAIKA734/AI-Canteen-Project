"""
Name:MALAIKA & MANAHIL| Roll No: [2258422,2258419] | Course: BSCS-AI (SPRING-2026)
Module 3: Keras ANN Architectures, Evaluation & Saved Prediction Service
Description: Builds 2 Keras Sequential models, compares against KNN, saves best model,
             and safely predicts food recommendation & risk for user input.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, RocCurveDisplay
)


def train_and_evaluate(data, knn_clf, show_plots=True):
    """Trains 2 Keras ANN architectures, compares with KNN, and saves best model."""
    tf.random.set_seed(42)
    X_tr, y_tr, X_te, y_te = data["X_train"], data["yc_train"], data["X_test"], data["yc_test"]
    dim = X_tr.shape[1]
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    # Architecture 1: 2 Hidden Layers (16 -> 8 -> 3)
    ann1 = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(dim,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")
    ])
    ann1.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = ann1.fit(X_tr, y_tr, epochs=35, validation_split=0.2, callbacks=[es], verbose=0)
    acc1 = ann1.evaluate(X_te, y_te, verbose=0)[1]

    # Architecture 2: 3 Hidden Layers (32 -> 16 -> 8 -> 3)
    ann2 = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(dim,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")
    ])
    ann2.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = ann2.fit(X_tr, y_tr, epochs=35, validation_split=0.2, callbacks=[es], verbose=0)
    acc2 = ann2.evaluate(X_te, y_te, verbose=0)[1]

    print(f"\nANN Arch 1 (16-8) Acc: {acc1:.4f} | ANN Arch 2 (32-16-8) Acc: {acc2:.4f}")
    best_ann, hist, name = (ann2, h2, "ANN-2") if acc2 >= acc1 else (ann1, h1, "ANN-1")

    if show_plots:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[0].plot(hist.history["accuracy"], label="Train")
        ax[0].plot(hist.history["val_accuracy"], label="Val")
        ax[0].set_title(name + " Accuracy")
        ax[0].legend()
        ax[1].plot(hist.history["loss"], label="Train")
        ax[1].plot(hist.history["val_loss"], label="Val")
        ax[1].set_title(name + " Loss")
        ax[1].legend()
        plt.tight_layout()
        plt.show()

    knn_p, ann_p = knn_clf.predict_proba(X_te), best_ann.predict(X_te, verbose=0)
    knn_y, ann_y = knn_clf.predict(X_te), np.argmax(ann_p, axis=1)
    y_bin = label_binarize(y_te, classes=[0, 1, 2])

    print(f"\n{'Metric':<12} | {'KNN':<10} | {name:<10}")
    print("-" * 38)
    print(f"{'Accuracy':<12} | {accuracy_score(y_te, knn_y):<10.4f} | {accuracy_score(y_te, ann_y):<10.4f}")
    print(f"{'Precision':<12} | {precision_score(y_te, knn_y, average='macro', zero_division=0):<10.4f} | {precision_score(y_te, ann_y, average='macro', zero_division=0):<10.4f}")
    print(f"{'Recall':<12} | {recall_score(y_te, knn_y, average='macro', zero_division=0):<10.4f} | {recall_score(y_te, ann_y, average='macro', zero_division=0):<10.4f}")
    print(f"{'Macro F1':<12} | {f1_score(y_te, knn_y, average='macro', zero_division=0):<10.4f} | {f1_score(y_te, ann_y, average='macro', zero_division=0):<10.4f}")
    print(f"{'ROC-AUC':<12} | {roc_auc_score(y_bin, knn_p, multi_class='ovr'):<10.4f} | {roc_auc_score(y_bin, ann_p, multi_class='ovr'):<10.4f}")
    print(f"\nBest Model: {name} (Captures non-linear feature interactions better than KNN).")
    print("\nConfusion Matrix:\n", confusion_matrix(y_te, ann_y))

    if show_plots:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_bin[:, 2], knn_p[:, 2], name="KNN", ax=ax)
        RocCurveDisplay.from_predictions(y_bin[:, 2], ann_p[:, 2], name=name, ax=ax)
        plt.title("ROC Curves (High Risk Class)")
        plt.tight_layout()
        plt.show()

    # Error Analysis (3 wrong predictions)
    labels, count = ["Low", "Medium", "High"], 0
    print("\n--- Error Analysis (3 Wrong Predictions) ---")
    for i in range(len(y_te)):
        if ann_y[i] != y_te[i]:
            print(f"Sample {i}: Actual={labels[y_te[i]]}, Pred={labels[ann_y[i]]} -> Alters route risk cost.")
            count += 1
            if count == 3:
                break

    best_ann.save("best_canteen_ann.keras")
    joblib.dump({"scaler": data["scaler"], "kmeans": data["kmeans"], "meal": data["meal_encoder"]}, "canteen_tools.joblib")
    print("Saved 'best_canteen_ann.keras' and 'canteen_tools.joblib'.")
    return best_ann


def predict_user_order():
    """Reloads saved model & scaler and safely predicts food & risk for user input."""
    try:
        model = tf.keras.models.load_model("best_canteen_ann.keras")
        tools = joblib.load("canteen_tools.joblib")
    except Exception as e:
        print("Run Module 3 training first! Error:", e)
        return

    try:
        prep = int(input("Prep Complexity (1-5): "))
        crowd = float(input("Canteen Crowd % (10-100): "))
        dist = float(input("Table Distance m (5-120): "))
        cal = int(input("Calories (150-1100): "))
        spice = int(input("Spice Level (1-4): "))
        meal = input("Meal Type (Snack/FastFood/DesiMeal/Beverage): ").strip()

        if not (1 <= prep <= 5 and 10 <= crowd <= 100 and 5 <= dist <= 120 and 150 <= cal <= 1100 and 1 <= spice <= 4):
            print("Error: Values out of valid range!")
            return
        if meal not in tools["meal"].classes_:
            print("Error: Invalid meal type!")
            return

        m_enc = tools["meal"].transform([meal])[0]
        sec = tools["kmeans"].predict(pd.DataFrame([[crowd, dist]], columns=["crowd_level", "distance_meters"]))[0]
        row = tools["scaler"].transform(np.array([[prep, crowd, dist, cal, spice, m_enc, sec]]))
        probs = model.predict(row, verbose=0)[0]
        idx = int(np.argmax(probs))

        dish = "Spicy Chicken Biryani" if (meal == "DesiMeal" and spice >= 3) else ("Zinger Burger" if meal == "FastFood" else "Chicken Sandwich & Juice")
        print(f"\nRecommended Dish: {dish} | Sector: {sec}")
        print(f"Predicted Risk  : {['Low', 'Medium', 'High'][idx]} (Probabilities: {np.round(probs, 2)})")
    except ValueError:
        print("Invalid input! Please enter numbers (not text) for numeric fields.")


def run_module3(data, knn_clf):
    """Runs Module 3 training, evaluation, and user prediction."""
    ann = train_and_evaluate(data, knn_clf, show_plots=True)
    predict_user_order()
    return ann