# 🌿 Detecção de Doenças em Folhas de Plantas

Projeto acadêmico de classificação de imagens usando **Python + TensorFlow/Keras + scikit-learn + Streamlit**.

O sistema:
1. baixa o dataset PlantVillage pelo KaggleHub;
2. encontra e organiza as imagens;
3. divide os dados em treino, validação e teste;
4. treina uma MobileNetV2 com transfer learning;
5. faz fine-tuning das últimas camadas;
6. avalia o modelo com acurácia, precision, recall, F1-score e matriz de confusão;
7. disponibiliza uma interface web para enviar uma foto e receber a previsão.

## 1. Requisitos

Recomendado:
- Windows 10/11, Linux ou macOS
- Python 3.11
- pelo menos 8 GB de RAM
- espaço livre suficiente para o dataset e os arquivos do modelo

O treinamento pode demorar dependendo do computador.

## 2. Criar ambiente virtual

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Instalar bibliotecas

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Baixar o dataset

```bash
python download_dataset.py
```

O projeto usa o dataset `emmarex/plantdisease` e o KaggleHub salva os arquivos em `data/raw`.

## 5. Preparar os dados

```bash
python prepare_data.py
```

Cria uma divisão estratificada de 70% treino, 15% validação e 15% teste.

## 6. Treinar

```bash
python train.py
```

O modelo usa MobileNetV2 pré-treinada e depois ajusta as últimas camadas.

## 7. Avaliar

```bash
python evaluate.py
```

Gera:
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`
- `reports/accuracy.png`
- `reports/loss.png`

## 8. Abrir a interface

```bash
streamlit run app.py
```

Depois, envie uma foto da folha pelo navegador.

## 9. Ordem completa

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python download_dataset.py
python prepare_data.py
python train.py
python evaluate.py

streamlit run app.py
```

## 10. Estrutura

```text
detector-doencas-folhas/
├── app.py
├── download_dataset.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── executar_tudo.bat
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   └── processed/
├── models/
└── reports/
```

## 11. Como explicar na apresentação

**Problema:** doenças em plantas podem prejudicar a produção e a identificação manual depende da observação humana.

**Solução:** criar um modelo de visão computacional que aprende padrões visuais das folhas e classifica a imagem.

**IA:** MobileNetV2 com transfer learning.

**Dados:** imagens do PlantVillage organizadas por classe.

**Avaliação:** acurácia, precision, recall, F1-score e matriz de confusão usando um conjunto de teste separado.

**Interface:** Streamlit permite enviar a imagem e visualizar a previsão e as cinco maiores probabilidades.

## 12. Limitações

O resultado depende da qualidade e do tipo da imagem. Fotos muito diferentes das imagens usadas no treinamento podem gerar previsões incorretas.

Este projeto é educacional e não substitui uma avaliação profissional de uma doença agrícola.

## 13. Melhorias futuras

- adicionar câmera diretamente no navegador;
- mostrar informações sobre cada doença;
- salvar histórico das análises;
- criar API com FastAPI;
- publicar online;
- usar Grad-CAM para mostrar regiões da folha que influenciaram a decisão.
