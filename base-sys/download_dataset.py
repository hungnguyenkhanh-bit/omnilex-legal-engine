from pathlib import Path

from datasets import load_dataset


OUTPUT_DIR = Path("data/UTS_VLC_2026")
OUTPUT_PARQUET = Path("data/UTS_VLC_2026.parquet")


def main() -> None:
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    # Tải split 2026 từ Hugging Face
    dataset = load_dataset(
        "undertheseanlp/UTS_VLC",
        split="2026",
    )

    print(dataset)
    print(dataset.features)
    print(dataset[0])

    # Lưu theo định dạng Hugging Face Dataset
    dataset.save_to_disk(str(OUTPUT_DIR))

    # Đồng thời xuất thành một file Parquet thông thường
    dataset.to_parquet(str(OUTPUT_PARQUET))

    print(f"Đã lưu dataset tại: {OUTPUT_DIR.resolve()}")
    print(f"Đã xuất Parquet tại: {OUTPUT_PARQUET.resolve()}")


if __name__ == "__main__":
    main()