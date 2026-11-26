from pathlib import Path
import json
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, callbacks, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 5

tf.random.set_seed(SEED)
np.random.seed(SEED)

def load_split(csv_name, class_names, shuffle):
    df = pd.read_csv(DATA_DIR / csv_name)
    label_to_id = {name: i for i, name in enumerate(class_names)}
    paths = [str(ROOT / p) for p in df["path"]]
    labels = np.array([label_to_id[x] for x in df["label"]], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32)
        return image, label

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(2000, seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def build_model(num_classes):
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="data_augmentation")

    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3), name="imagem")
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predicao")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base

def main():
    if not (DATA_DIR / "train.csv").exists():
        raise FileNotFoundError(
            "Arquivos de treino não encontrados. Execute: python prepare_data.py"
        )

    class_names = (DATA_DIR / "classes.txt").read_text(encoding="utf-8").splitlines()
    train_ds = load_split("train.csv", class_names, shuffle=True)
    val_ds = load_split("val.csv", class_names, shuffle=False)

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    model, base = build_model(len(class_names))

    best_path = MODEL_DIR / "plant_disease_model.keras"
    cbs = [
        callbacks.ModelCheckpoint(
            best_path, monitor="val_accuracy", save_best_only=True, mode="max"
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
    ]

    print("\n=== FASE 1: treinamento da cabeça ===")
    history1 = model.fit(
        train_ds, validation_data=val_ds, epochs=INITIAL_EPOCHS, callbacks=cbs
    )

    print("\n=== FASE 2: fine-tuning ===")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS, callbacks=cbs
    )

    history = {}
    for key in history1.history:
        history[key] = history1.history[key] + history2.history.get(key, [])
    (REPORT_DIR / "history.json").write_text(
        json.dumps(history), encoding="utf-8"
    )

    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nModelo salvo em: {best_path}")
    print(f"Classes salvas em: {MODEL_DIR / 'class_names.json'}")
    print("Agora execute: python evaluate.py")

if __name__ == "__main__":
    main()
