import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model("models/plant_disease_model.keras")
classes = json.load(open("models/class_names.json", encoding="utf-8"))

df = pd.read_csv("data/processed/train.csv")

y_true = []
y_pred = []

print("Avaliando todo o treino...")

for n, (_, row) in enumerate(df.iterrows(), 1):
    image = Image.open(row["path"]).convert("RGB").resize((224, 224))
    array = np.array(image).astype(np.float32)
    x = preprocess_input(np.expand_dims(array, axis=0))

    prediction = model.predict(x, verbose=0)[0]
    index = np.argmax(prediction)

    y_true.append(classes.index(row["label"]))
    y_pred.append(index)

    if n % 500 == 0:
        print(f"{n}/{len(df)}")

print()
print("=" * 80)
print("RELATORIO POR CLASSE")
print("=" * 80)

print(classification_report(
    y_true,
    y_pred,
    target_names=classes,
    digits=3,
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred)

print("=" * 80)
print("PRINCIPAIS CONFUSOES")
print("=" * 80)

confusoes = []

for i in range(len(classes)):
    for j in range(len(classes)):
        if i != j and cm[i, j] > 0:
            confusoes.append((cm[i, j], classes[i], classes[j]))

for quantidade, real, previsto in sorted(confusoes, reverse=True)[:20]:
    print(f"{quantidade:4d} | REAL: {real} -> PREVISTO: {previsto}")
