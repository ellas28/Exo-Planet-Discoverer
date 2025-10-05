# src/train.py
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from prepare import load_kepler_koi, TARGET_CLASSES

OUT_DIR = "models/kepler_dense"
DATA_CSV = "data/kepler_koi.csv"   # change if your filename is different

def encode_labels(y_series: pd.Series):
    class_to_idx = {c: i for i, c in enumerate(TARGET_CLASSES)}
    y_int = y_series.map(class_to_idx).values
    return y_int, class_to_idx

def make_ds(X, y, batch=256, shuffle=True):
    y_onehot = tf.keras.utils.to_categorical(y, num_classes=len(TARGET_CLASSES))
    ds = tf.data.Dataset.from_tensor_slices((X.astype("float32"), y_onehot))
    if shuffle:
        ds = ds.shuffle(len(X), seed=42)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

def build_model(n_features: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Normalization(),              # layer[0] so we can adapt() it
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(TARGET_CLASSES), activation="softmax"),
    ])
    return model

def main():
    # 1) Load & prep
    df, features, sys_id = load_kepler_koi(DATA_CSV)
    X = df[features].values.astype("float32")
    y, class_to_idx = encode_labels(df["label"])

    # 2) Train/test split (avoid leakage by splitting by system if kepid exists)
    if sys_id:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=df[sys_id]))
    else:
        train_idx, test_idx = train_test_split(
            np.arange(len(X)), test_size=0.2, random_state=42, stratify=y
        )

    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    # 3) Class weights for imbalance
    classes = np.unique(ytr)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=ytr)
    class_weights = {int(k): float(v) for k, v in zip(classes, cw)}

    # 4) Datasets
    tr_ds = make_ds(Xtr, ytr, shuffle=True)
    te_ds = make_ds(Xte, yte, shuffle=False)

    # 5) Model
    model = build_model(n_features=len(features))
    # adapt Normalization on train only
    model.layers[0].adapt(Xtr)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    ]

    # 6) Train
    history = model.fit(
        tr_ds,
        validation_data=te_ds,
        epochs=100,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    # 7) Evaluate
    probs = model.predict(Xte, verbose=0)
    y_pred = probs.argmax(axis=1)

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(yte, y_pred, labels=[0,1,2]))
    print("\nClassification report:")
    print(classification_report(yte, y_pred, target_names=TARGET_CLASSES, digits=3))

    # 8) Save artifacts
    import os

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save(os.path.join(OUT_DIR, "model.keras"))  # ⟵ add filename + extension
    pd.Series(features).to_csv(f"{OUT_DIR}/features.csv", index=False)

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    pd.Series(idx_to_class).to_csv(f"{OUT_DIR}/idx_to_class.csv")

    print(f"\nSaved model to: {os.path.join(OUT_DIR, 'model.keras')}")
    print("Done.")

if __name__ == "__main__":
    main()
