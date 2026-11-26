from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def load_test_dataset(class_names):
    df = pd.read_csv(DATA_DIR / "test.csv")
    mapping = {name: i for i, name in enumerate(class_names)}
    paths = [str(ROOT / p) for p in df["path"]]
    labels = np.array([mapping[x] for x in df["label"]], dtype=np.int32)

    def gen():
        for path, label in zip(paths, labels):
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, IMG_SIZE)
            yield image, label

    return tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(*IMG_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE), labels

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo não encontrado. Execute: python train.py")

    class_names = json.loads(
        (MODEL_DIR / "class_names.json").read_text(encoding="utf-8")
    )
    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds, y_true = load_test_dataset(class_names)

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nAcurácia no teste: {accuracy:.4f} ({accuracy*100:.2f}%)\n")

    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print(report)

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "classification_report.txt").write_text(
        f"Acurácia: {accuracy:.4f}\n\n{report}", encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred)
    fig_size = max(12, len(class_names) * 0.45)
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Matriz de Confusão - Teste")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=7)
    plt.yticks(ticks, class_names, fontsize=7)
    plt.xlabel("Classe prevista")
    plt.ylabel("Classe real")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    history_path = REPORT_DIR / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        plt.figure(figsize=(10, 5))
        plt.plot(history["accuracy"], label="Treino")
        plt.plot(history["val_accuracy"], label="Validação")
        plt.title("Acurácia por época")
        plt.xlabel("Época")
        plt.ylabel("Acurácia")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "accuracy.png", dpi=180)
        plt.close()

        plt.figure(figsize=(10, 5))
        plt.plot(history["loss"], label="Treino")
        plt.plot(history["val_loss"], label="Validação")
        plt.title("Loss por época")
        plt.xlabel("Época")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "loss.png", dpi=180)
        plt.close()

    print(f"Relatórios salvos em: {REPORT_DIR}")

if __name__ == "__main__":
    main()
