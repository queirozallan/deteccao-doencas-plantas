from pathlib import Path
import random
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def find_images():
    images = []
    for p in RAW_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append((str(p.relative_to(ROOT)), p.parent.name))
    return images

def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            "Dataset não encontrado. Execute primeiro: python download_dataset.py"
        )

    random.seed(SEED)
    images = find_images()
    if not images:
        raise RuntimeError("Nenhuma imagem encontrada em data/raw.")

    df = pd.DataFrame(images, columns=["path", "label"])
    print(f"Imagens encontradas: {len(df)}")
    print(f"Classes encontradas: {df['label'].nunique()}")

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"]
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    classes = sorted(df["label"].unique().tolist())
    (PROCESSED_DIR / "classes.txt").write_text("\n".join(classes), encoding="utf-8")

    print("\nDivisão criada:")
    print(f"Treino:      {len(train_df)}")
    print(f"Validação:   {len(val_df)}")
    print(f"Teste:       {len(test_df)}")
    print("\nClasses:")
    for i, cls in enumerate(classes):
        print(f"{i:02d} - {cls}")

if __name__ == "__main__":
    main()
