from pathlib import Path
import kagglehub

DATASET_HANDLE = "emmarex/plantdisease"
OUTPUT_DIR = Path("data/raw")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Baixando dataset: {DATASET_HANDLE}")
    path = kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(OUTPUT_DIR))
    print(f"\nDataset disponível em: {path}")
    print("Agora execute: python prepare_data.py")

if __name__ == "__main__":
    main()
