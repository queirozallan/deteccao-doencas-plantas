import json
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model("models/plant_disease_model.keras")
classes = json.load(open("models/class_names.json", encoding="utf-8"))

df = pd.read_csv("data/processed/train.csv")
df = df[df["label"] == "Pepper__bell___Bacterial_spot"].sample(10, random_state=42)

acertos = 0

for _, row in df.iterrows():
    image = Image.open(row["path"]).convert("RGB").resize((224, 224))
    array = np.array(image).astype(np.float32)
    x = preprocess_input(np.expand_dims(array, axis=0))

    prediction = model.predict(x, verbose=0)[0]
    index = np.argmax(prediction)

    previsto = classes[index]
    confianca = prediction[index] * 100

    if previsto == row["label"]:
        acertos += 1
        resultado = "OK"
    else:
        resultado = "ERRO"

    print(f"{resultado} | {previsto} | {confianca:.2f}%")

print()
print(f"ACERTOS: {acertos}/10")
