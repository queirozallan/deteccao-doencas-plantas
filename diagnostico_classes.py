import json
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model("models/plant_disease_model.keras")
classes = json.load(open("models/class_names.json", encoding="utf-8"))

df = pd.read_csv("data/processed/train.csv")

for classe in [
    "Pepper__bell___Bacterial_spot",
    "Tomato_Late_blight"
]:
    dados = df[df["label"] == classe].sample(20, random_state=42)

    acertos = 0
    print()
    print("=" * 70)
    print("CLASSE REAL:", classe)
    print("=" * 70)

    for _, row in dados.iterrows():
        image = Image.open(row["path"]).convert("RGB").resize((224, 224))
        array = np.array(image).astype(np.float32)
        x = preprocess_input(np.expand_dims(array, axis=0))

        prediction = model.predict(x, verbose=0)[0]
        index = np.argmax(prediction)
        previsto = classes[index]
        confianca = prediction[index] * 100

        if previsto == classe:
            acertos += 1

        print(f"{previsto:55s} {confianca:6.2f}%")

    print(f"\nACERTOS DA CLASSE: {acertos}/20")

