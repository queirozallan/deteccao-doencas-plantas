import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


# =========================
# CONFIGURAÇÃO
# =========================

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
CLASSES_PATH = ROOT / "models" / "class_names.json"

st.set_page_config(
    page_title="Detector de Doenças em Folhas",
    page_icon="🌿",
    layout="centered"
)


# =========================
# TRADUÇÃO DAS CLASSES
# =========================

nomes_portugues = {
    "Pepper__bell___Bacterial_spot": "Pimentão — Mancha bacteriana",
    "Pepper__bell___healthy": "Pimentão — Saudável",

    "Potato___Early_blight": "Batata — Requeima precoce",
    "Potato___Late_blight": "Batata — Requeima tardia",
    "Potato___healthy": "Batata — Saudável",

    "Tomato_Bacterial_spot": "Tomate — Mancha bacteriana",
    "Tomato_Early_blight": "Tomate — Requeima precoce",
    "Tomato_Late_blight": "Tomate — Requeima tardia",
    "Tomato_Leaf_Mold": "Tomate — Mofo das folhas",
    "Tomato_Septoria_leaf_spot": "Tomate — Mancha de Septoria",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomate — Ácaros-aranha",

    "Tomato__Target_Spot": "Tomate — Mancha-alvo",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomate — Vírus do enrolamento amarelo das folhas",
    "Tomato__Tomato_mosaic_virus": "Tomate — Vírus do mosaico",
    "Tomato_healthy": "Tomate — Saudável"
}


def traduzir_classe(nome):
    """
    Converte o nome interno do modelo para português.
    """

    if nome in nomes_portugues:
        return nomes_portugues[nome]

    nome_formatado = nome.replace("__", " ").replace("_", " ")

    return nome_formatado


# =========================
# CARREGAMENTO DO MODELO
# =========================

@st.cache_resource
def carregar_modelo():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em: {MODEL_PATH}"
        )

    if not CLASSES_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo de classes não encontrado em: {CLASSES_PATH}"
        )

    modelo = load_model(MODEL_PATH)

    with open(CLASSES_PATH, "r", encoding="utf-8") as arquivo:
        classes = json.load(arquivo)

    return modelo, classes


modelo, classes = carregar_modelo()


# =========================
# TÍTULO
# =========================

st.title("🌿 Detector de Doenças em Folhas")

st.write(
    "Envie uma foto de uma folha de planta e o modelo de "
    "inteligência artificial tentará identificar a doença."
)

st.info(
    "O modelo foi treinado utilizando imagens do conjunto de dados PlantVillage."
)


# =========================
# UPLOAD DA IMAGEM
# =========================

st.subheader("📷 Enviar imagem")

arquivo = st.file_uploader(
    "Escolha uma foto da folha:",
    type=["jpg", "jpeg", "png", "webp"]
)


# =========================
# PROCESSAMENTO
# =========================

if arquivo is not None:

    imagem = Image.open(arquivo).convert("RGB")

    st.image(
        imagem,
        caption="Imagem enviada",
        use_container_width=True
    )

    st.write("")

    if st.button(
        "🔍 Analisar folha",
        use_container_width=True
    ):

        with st.spinner("Analisando a imagem..."):

            # =========================
            # REDIMENSIONAMENTO
            # =========================

            imagem_modelo = imagem.resize((224, 224))

            # =========================
            # CONVERSÃO PARA ARRAY
            # =========================

            imagem_array = np.array(imagem_modelo)

            # =========================
            # ADICIONA DIMENSÃO DO LOTE
            # =========================

            imagem_array = np.expand_dims(
                imagem_array,
                axis=0
            )

            # =========================
            # PREDIÇÃO
            # =========================

            previsoes = modelo.predict(
                imagem_array,
                verbose=0
            )[0]

            # =========================
            # MAIOR PROBABILIDADE
            # =========================

            indice_principal = int(
                np.argmax(previsoes)
            )

            classe_principal = classes[
                indice_principal
            ]

            confianca_principal = (
                float(previsoes[indice_principal]) * 100
            )

            # =========================
            # RESULTADO
            # =========================

            st.divider()

            st.subheader(
                "🔬 Resultado da análise"
            )

            nome_principal = traduzir_classe(
                classe_principal
            )

            st.success(
                f"**Resultado identificado:** {nome_principal}"
            )

            st.metric(
                "Confiança do modelo",
                f"{confianca_principal:.2f}%"
            )

            # =========================
            # INTERPRETAÇÃO
            # =========================

            if confianca_principal >= 90:

                st.success(
                    "🟢 Alta confiança: o modelo apresentou "
                    "uma forte probabilidade para este resultado."
                )

            elif confianca_principal >= 70:

                st.warning(
                    "🟡 Confiança moderada: o resultado é provável, "
                    "mas recomenda-se verificar a folha visualmente."
                )

            else:

                st.error(
                    "🔴 Baixa confiança: a imagem pode não estar "
                    "clara ou a folha pode apresentar características "
                    "semelhantes a outras doenças."
                )

            # =========================
            # TOP 5 RESULTADOS
            # =========================

            st.subheader(
                "📊 Principais possibilidades"
            )

            indices = np.argsort(
                previsoes
            )[::-1][:5]

            for posicao, indice in enumerate(
                indices,
                start=1
            ):

                classe = classes[indice]

                confianca = (
                    float(previsoes[indice]) * 100
                )

                nome = traduzir_classe(
                    classe
                )

                st.write(
                    f"**{posicao}. {nome}** — "
                    f"{confianca:.2f}%"
                )


# =========================
# INFORMAÇÕES DO PROJETO
# =========================

st.divider()

st.subheader(
    "ℹ️ Sobre o projeto"
)

st.write(
    "Este sistema utiliza aprendizado de máquina "
    "para classificar doenças em folhas de plantas "
    "a partir de imagens."
)

st.write(
    "**Tecnologias utilizadas:** Python, TensorFlow, "
    "Keras, NumPy e Streamlit."
)

st.write(
    "**Modelo:** MobileNetV2 com transferência de aprendizado."
)

st.write(
    "**Base de dados:** PlantVillage."
)

st.caption(
    "Projeto acadêmico — Detecção de Doenças em Folhas"
)