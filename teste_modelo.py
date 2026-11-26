import json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

print("Carregando modelo...")

modelo = load_model("models/plant_disease_model.keras")

with open("models/class_names.json", "r", encoding="utf-8") as arquivo:
    classes = json.load(arquivo)

print("Carregando imagem...")

imagem = Image.open("teste.jpg").convert("RGB")
imagem = imagem.resize((224, 224))

imagem_array = np.array(imagem)
imagem_array = np.expand_dims(imagem_array, axis=0)

imagem_array = preprocess_input(imagem_array)

print("Fazendo previsão...")

previsoes = modelo.predict(imagem_array, verbose=0)[0]

indices = np.argsort(previsoes)[::-1][:5]

print()
print("===== RESULTADO =====")

for indice in indices:
    print(
        classes[indice],
        "->",
        round(float(previsoes[indice]) * 100, 2),
        "%"
    )