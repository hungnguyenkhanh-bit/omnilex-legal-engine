from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "undertheseanlp/UTS_VLC"
SPLIT = "2026"
OUTPUT_DIR = Path("data/UTS_VLC_2026")


def get_safe_filename(filename: str, index: int) -> str:
    """
    Loại bỏ đường dẫn không mong muốn và bảo đảm file có đuôi .md.
    """

    filename = Path(filename).name.strip()

    if not filename:
        filename = f"document-{index:03d}.md"

    if not filename.lower().endswith(".md"):
        filename += ".md"

    return filename


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_dataset(
        DATASET_NAME,
        split=SPLIT,
    )

    print(f"Tìm thấy {len(dataset)} văn bản.")

    for index, document in enumerate(dataset):
        filename = get_safe_filename(
            document["filename"],
            index,
        )

        output_path = OUTPUT_DIR / filename

        output_path.write_text(
            document["content"],
            encoding="utf-8",
        )

        print(
            f"[{index + 1:03d}/{len(dataset)}] "
            f"{document['title']} -> {output_path}"
        )

    print()
    print("Đã xuất toàn bộ dataset vào:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()