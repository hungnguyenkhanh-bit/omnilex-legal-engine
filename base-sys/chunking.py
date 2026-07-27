"""Tạo tập parent/child chunk từ văn bản pháp luật ở định dạng Markdown.

Pipeline đọc và chuẩn hóa từng file, nhận diện cấu trúc Chương/Mục/Điều, tạo
parent ở cấp Điều, rồi chia parent thành các child vừa giới hạn token của mô hình
embedding. Mỗi child được gắn lại ngữ cảnh pháp lý và metadata truy vết trước khi
hai tập dữ liệu được ghi ra JSON Lines.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, PreTrainedTokenizerBase


# Các đường dẫn được neo theo vị trí file để pipeline chạy đúng từ mọi thư mục.
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "data/UTS_VLC_2026"
OUTPUT_DIR = BASE_DIR / "data/UTS_VLC_chunked"
PARENTS_OUTPUT = OUTPUT_DIR / "parent_articles.jsonl"
CHUNKS_OUTPUT = OUTPUT_DIR / "child_chunks.jsonl"

TOKENIZER_NAME = "BAAI/bge-m3"
MAX_CHUNK_TOKENS = 700
CHUNK_OVERLAP = 80
MIN_BODY_TOKENS = 150
MIN_PREAMBLE_LENGTH = 100
TOKEN_SAFETY_MARGIN = 10
CONTENT_LABEL = "Nội dung:"

# Nhóm regex này chỉ nhận diện cấu trúc; dòng Markdown gốc vẫn được giữ trong body.
MARKDOWN_PREFIX_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
TITLE_RE = re.compile(r"^\s*#\s+(.+?)\s*$", flags=re.MULTILINE)
DOCUMENT_NUMBER_RE = re.compile(
    r"\*\*Số hiệu:\*\*\s*(.+)",
    flags=re.IGNORECASE,
)
CHAPTER_RE = re.compile(
    r"^\s*(?:CHƯƠNG|Chương)\s+"
    r"(?:[IVXLCDM]+|\d+)"
    r"(?:\s*[.:\-–]\s*|\s+)?"
    r".*\s*$",
    flags=re.IGNORECASE,
)
SECTION_RE = re.compile(
    r"^\s*(?:MỤC|Mục)\s+"
    r"(?:[IVXLCDM]+|\d+)"
    r"(?:\s*[.:\-–]\s*|\s+)?"
    r".*\s*$",
    flags=re.IGNORECASE,
)
ARTICLE_RE = re.compile(
    r"^\s*(?:ĐIỀU|Điều)\s+"
    r"(\d+[a-zA-ZĐđ]?)"
    r"\s*[.:\-–]?\s*"
    r"(.*)\s*$",
    flags=re.IGNORECASE,
)

# Một số bản OCR tách "Điều 20. Tên điều" thành "Điều 2", "0", ". Tên điều".
SPLIT_ARTICLE_HEADING_RE = re.compile(
    r"^(\s*(?:#{1,6}\s*)?Điều\s+)(\d+)\s*$",
    flags=re.IGNORECASE,
)
ARTICLE_NUMBER_CONTINUATION_RE = re.compile(r"^\s*(\d+)\s*$")
ARTICLE_TITLE_CONTINUATION_RE = re.compile(r"^\s*([.:\-–])\s*(.*)$")


@dataclass
class ArticleBuffer:
    """Lưu trạng thái của một Điều trong lúc parser đang duyệt từng dòng.

    Chương và Mục được chụp ngay khi gặp heading Điều để metadata không bị thay
    đổi khi parser đi sang một Chương hoặc Mục mới.
    """

    number: str
    title: str
    heading: str
    chapter: str
    section: str
    lines: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Chuẩn hóa xuống dòng và khoảng trắng nhưng giữ cấu trúc đoạn.

    Mọi kiểu xuống dòng được đổi thành ``\n``, khoảng trắng cuối dòng bị loại bỏ,
    và chuỗi từ ba dòng trống trở lên được rút về hai dòng trống. Hàm không gộp
    các dòng nội dung vì ranh giới dòng có ý nghĩa khi nhận diện cấu trúc pháp lý.
    """

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.splitlines())
    normalized = re.sub(r"\n{4,}", "\n\n\n", normalized)
    return normalized.strip()


def repair_split_article_headings(text: str) -> str:
    """Ghép lại heading Điều có số và tiêu đề bị OCR tách thành ba dòng.

    Chỉ mẫu đủ ba thành phần ``Điều <số đầu>``, ``<số tiếp>``, và
    ``<dấu câu> <tiêu đề>`` mới được ghép. Điều kiện chặt này tránh nhầm dòng
    khoản bắt đầu bằng số với phần tiếp theo của số Điều.
    """

    lines = text.splitlines()
    repaired_lines: list[str] = []
    index = 0

    while index < len(lines):
        has_three_lines = index + 2 < len(lines)
        heading_match = SPLIT_ARTICLE_HEADING_RE.match(lines[index])

        if heading_match and has_three_lines:
            number_match = ARTICLE_NUMBER_CONTINUATION_RE.match(lines[index + 1])
            title_match = ARTICLE_TITLE_CONTINUATION_RE.match(lines[index + 2])

            if number_match and title_match:
                number = heading_match.group(2) + number_match.group(1)
                punctuation = title_match.group(1)
                title = title_match.group(2).strip()
                heading = f"{heading_match.group(1)}{number}{punctuation}"
                repaired_lines.append(f"{heading} {title}".rstrip())
                index += 3
                continue

        repaired_lines.append(lines[index])
        index += 1

    return "\n".join(repaired_lines)


def clean_heading(line: str) -> str:
    """Bỏ marker heading Markdown để regex nhận diện nội dung pháp lý thống nhất."""

    return MARKDOWN_PREFIX_RE.sub("", line).strip()


def slugify(value: str) -> str:
    """Chuyển một giá trị metadata thành thành phần ID ổn định, viết thường."""

    normalized = value.lower().strip()
    normalized = re.sub(r"[^\w]+", "-", normalized, flags=re.UNICODE)
    return normalized.strip("-")


def count_tokens(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    """Đếm token nội dung bằng tokenizer embedding, không tính special token."""

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            verbose=False,
        )
    )


def extract_document_title(text: str, path: Path) -> str:
    """Lấy heading Markdown cấp một làm tên văn bản, fallback về tên file."""

    match = TITLE_RE.search(text)
    return match.group(1).strip() if match else path.stem


def extract_document_number(text: str) -> str:
    """Trích giá trị sau trường ``**Số hiệu:**``, hoặc trả chuỗi rỗng nếu thiếu."""

    match = DOCUMENT_NUMBER_RE.search(text)
    return match.group(1).strip() if match else ""


def load_markdown_files(directory: Path) -> list[Document]:
    """Đọc đệ quy các file Markdown và tạo ``Document`` nguồn theo thứ tự tên.

    Nội dung được chuẩn hóa một lần tại đây. Metadata nguồn gồm đường dẫn tuyệt
    đối, tên file, tiêu đề và số hiệu; các trường này sẽ được kế thừa bởi mọi
    parent và child sinh ra từ file tương ứng.

    Raises:
        FileNotFoundError: Nếu thư mục không tồn tại hoặc không chứa file ``.md``.
    """

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu: {directory.resolve()}"
        )

    paths = sorted(directory.rglob("*.md"))
    if not paths:
        raise FileNotFoundError(
            f"Không tìm thấy file .md trong: {directory.resolve()}"
        )

    documents: list[Document] = []
    for path in paths:
        text = normalize_text(path.read_text(encoding="utf-8"))
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path.resolve()),
                    "filename": path.name,
                    "document_title": extract_document_title(text, path),
                    "document_number": extract_document_number(text),
                },
            )
        )

    return documents


def build_article_parent(
    article: ArticleBuffer,
    base_metadata: dict[str, Any],
    document_slug: str,
    occurrence: int,
) -> Document:
    """Đóng buffer Điều thành parent document cùng metadata và ID duy nhất.

    Lần xuất hiện đầu dùng ID ``<văn-bản>::dieu-<số>``. Các lần trùng số Điều
    nhận hậu tố occurrence để văn bản sửa đổi hoặc hợp nhất không tạo ID trùng.
    Parent chỉ giữ phần thân; heading được lưu trong metadata để tái tạo context
    cho từng child ở bước sau.
    """

    article_slug = slugify(article.number) or "unknown"
    parent_id = f"{document_slug}::dieu-{article_slug}"
    if occurrence > 1:
        parent_id += f"::occurrence-{occurrence:03d}"

    return Document(
        page_content=normalize_text("\n".join(article.lines)),
        metadata={
            **base_metadata,
            "chunk_type": "article",
            "chapter": article.chapter,
            "section": article.section,
            "article_number": article.number,
            "article_title": article.title,
            "article_heading": article.heading,
            "article_occurrence": occurrence,
            "parent_id": parent_id,
        },
    )


def parse_legal_document(document: Document) -> list[Document]:
    """Phân rã một văn bản thành parent mở đầu và các parent cấp Điều.

    Parser duyệt một lượt từ trên xuống và duy trì Chương, Mục, Điều hiện hành.
    Heading Chương/Mục đóng Điều trước đó; heading Điều vừa đóng Điều cũ vừa mở
    buffer mới. Nội dung trước Điều đầu tiên trở thành parent ``preamble`` nếu đủ
    dài. Dòng sau Điều cuối cùng được đóng khi kết thúc vòng lặp.
    """

    text = repair_split_article_headings(normalize_text(document.page_content))
    base_metadata = dict(document.metadata)
    document_identifier = (
        base_metadata.get("document_number")
        or base_metadata.get("filename")
        or base_metadata.get("document_title")
        or "unknown-document"
    )
    document_slug = slugify(str(document_identifier)) or "unknown-document"

    parents: list[Document] = []
    preamble_lines: list[str] = []
    article_occurrences: defaultdict[str, int] = defaultdict(int)
    current_chapter = ""
    current_section = ""
    current_article: ArticleBuffer | None = None
    found_first_article = False

    def flush_current_article() -> None:
        """Đưa Điều đang mở vào kết quả và xóa buffer để nhận Điều tiếp theo."""

        nonlocal current_article
        if current_article is None:
            return

        article_key = slugify(current_article.number) or "unknown"
        article_occurrences[article_key] += 1
        parents.append(
            build_article_parent(
                article=current_article,
                base_metadata=base_metadata,
                document_slug=document_slug,
                occurrence=article_occurrences[article_key],
            )
        )
        current_article = None

    for original_line in text.splitlines():
        parsed_line = clean_heading(original_line)

        if CHAPTER_RE.match(parsed_line):
            flush_current_article()
            current_chapter = parsed_line
            current_section = ""
            if not found_first_article:
                preamble_lines.append(original_line)
            continue

        if SECTION_RE.match(parsed_line):
            flush_current_article()
            current_section = parsed_line
            if not found_first_article:
                preamble_lines.append(original_line)
            continue

        article_match = ARTICLE_RE.match(parsed_line)
        if article_match:
            flush_current_article()
            found_first_article = True
            current_article = ArticleBuffer(
                number=article_match.group(1).strip(),
                title=article_match.group(2).strip(),
                heading=parsed_line,
                chapter=current_chapter,
                section=current_section,
            )
            continue

        if current_article is not None:
            current_article.lines.append(original_line)
        elif not found_first_article:
            preamble_lines.append(original_line)

    flush_current_article()

    preamble = normalize_text("\n".join(preamble_lines))
    if len(preamble) >= MIN_PREAMBLE_LENGTH:
        parents.insert(
            0,
            Document(
                page_content=preamble,
                metadata={
                    **base_metadata,
                    "chunk_type": "preamble",
                    "chapter": "",
                    "section": "",
                    "article_number": "",
                    "article_title": "",
                    "article_heading": "",
                    "parent_id": f"{document_slug}::preamble",
                },
            ),
        )

    return parents


def build_context_prefix(metadata: dict[str, Any]) -> str:
    """Tạo tiền tố ngữ cảnh theo thứ tự văn bản, số hiệu, Chương, Mục, Điều.

    Trường rỗng bị bỏ qua. Nhờ đó mỗi child vẫn có thể được hiểu độc lập khi
    embedding mà không xuất hiện các nhãn metadata không có giá trị.
    """

    context_fields = (
        ("Văn bản", metadata.get("document_title")),
        ("Số hiệu", metadata.get("document_number")),
        ("Chương", metadata.get("chapter")),
        ("Mục", metadata.get("section")),
    )
    parts = [
        f"{label}: {str(value).strip()}"
        for label, value in context_fields
        if value is not None and str(value).strip()
    ]

    article_heading = str(metadata.get("article_heading") or "").strip()
    if article_heading:
        parts.append(article_heading)

    return "\n".join(parts)


def format_embedding_text(prefix: str, body: str) -> str:
    """Ghép context và body thành đúng chuỗi sẽ được đưa vào mô hình embedding."""

    clean_body = body.strip()
    if not prefix:
        return clean_body
    return f"{prefix}\n\n{CONTENT_LABEL}\n{clean_body}"


def make_body_splitter(
    tokenizer: PreTrainedTokenizerBase,
    body_token_limit: int,
) -> RecursiveCharacterTextSplitter:
    """Tạo splitter ưu tiên cắt theo đơn vị cấu trúc của văn bản pháp luật.

    Thứ tự ranh giới là Khoản, Điểm, đoạn, dòng, câu, từ rồi ký tự. Overlap tối
    đa là ``CHUNK_OVERLAP`` nhưng không vượt 20% ngân sách body, tránh để phần lặp
    chiếm tỷ trọng quá lớn khi ngân sách còn lại nhỏ.
    """

    overlap = min(CHUNK_OVERLAP, body_token_limit // 5)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=body_token_limit,
        chunk_overlap=overlap,
        separators=[
            r"\n(?=\s*\d+\.\s+)",
            r"\n(?=\s*[a-zA-ZđĐ]\)\s+)",
            r"\n(?=\s*[a-zA-ZđĐ]\.\s+)",
            r"\n{2,}",
            r"\n",
            r"(?<=[.!?;:])\s+",
            r"\s+",
            "",
        ],
        is_separator_regex=True,
        keep_separator="start",
        add_start_index=True,
        strip_whitespace=True,
    )


def split_parent_document(
    parent: Document,
    tokenizer: PreTrainedTokenizerBase,
) -> list[Document]:
    """Tạo các child chunk có context và ID truy vết từ một parent.

    Ngân sách body bằng giới hạn toàn chunk trừ token của context, nhãn nội dung
    và vùng đệm an toàn. Parent vừa ngân sách được giữ nguyên; parent dài được
    tách theo cấu trúc pháp lý. Mỗi phần nhận ``start_index``, số thứ tự, tổng số
    phần và ``chunk_id`` ổn định.

    Raises:
        ValueError: Nếu context để lại ít hơn ``MIN_BODY_TOKENS`` cho body.
    """

    prefix = build_context_prefix(parent.metadata)
    body = parent.page_content.strip()
    fixed_text = format_embedding_text(prefix, "")
    body_token_limit = (
        MAX_CHUNK_TOKENS
        - count_tokens(tokenizer, fixed_text)
        - TOKEN_SAFETY_MARGIN
    )

    if body_token_limit < MIN_BODY_TOKENS:
        raise ValueError(
            "Metadata/context quá dài, không còn đủ token cho nội dung: "
            f"{parent.metadata.get('parent_id')}"
        )

    if count_tokens(tokenizer, body) <= body_token_limit:
        body_parts = [
            Document(
                page_content=body,
                metadata={**parent.metadata, "start_index": 0},
            )
        ]
    else:
        splitter = make_body_splitter(tokenizer, body_token_limit)
        body_parts = splitter.create_documents(
            texts=[body],
            metadatas=[parent.metadata],
        )

    parent_id = str(parent.metadata["parent_id"])
    total_parts = len(body_parts)
    return [
        Document(
            page_content=format_embedding_text(prefix, part.page_content),
            metadata={
                **part.metadata,
                "chunk_id": f"{parent_id}::part-{part_number:03d}",
                "part_number": part_number,
                "total_parts": total_parts,
            },
        )
        for part_number, part in enumerate(body_parts, start=1)
    ]


def document_to_dict(document: Document) -> dict[str, Any]:
    """Chuyển ``Document`` thành object chỉ gồm nội dung và metadata để ghi JSON."""

    return {
        "page_content": document.page_content,
        "metadata": document.metadata,
    }


def write_jsonl(path: Path, documents: list[Document]) -> None:
    """Ghi mỗi document thành một JSON object UTF-8 trên một dòng.

    Thư mục cha được tạo nếu chưa có. ``ensure_ascii=False`` giữ nguyên chữ tiếng
    Việt trong kết quả thay vì chuyển thành escape Unicode.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for document in documents:
            file.write(
                json.dumps(document_to_dict(document), ensure_ascii=False) + "\n"
            )


def validate_chunks(
    chunks: list[Document],
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    """Lưu số token vào metadata và từ chối mọi chunk vượt giới hạn.

    Hàm kiểm tra toàn bộ danh sách trước khi raise để thông báo được tổng số lỗi
    và tối đa 20 ``chunk_id`` đầu tiên, thay vì dừng ở vi phạm đầu tiên.

    Raises:
        RuntimeError: Nếu có ít nhất một chunk vượt ``MAX_CHUNK_TOKENS``.
    """

    oversized: list[tuple[str, int]] = []
    for chunk in chunks:
        token_count = count_tokens(tokenizer, chunk.page_content)
        chunk.metadata["token_count"] = token_count
        if token_count > MAX_CHUNK_TOKENS:
            oversized.append((str(chunk.metadata.get("chunk_id")), token_count))

    if not oversized:
        return

    print("\nCảnh báo: có chunk vượt giới hạn:")
    for chunk_id, token_count in oversized[:20]:
        print(f"  {chunk_id}: {token_count} tokens")
    raise RuntimeError(
        f"Có {len(oversized)} chunk vượt {MAX_CHUNK_TOKENS} token."
    )


def print_statistics(parents: list[Document], chunks: list[Document]) -> None:
    """In số lượng parent/child và phân bố token sau khi chunk hợp lệ."""

    parent_types = Counter(parent.metadata.get("chunk_type") for parent in parents)
    children_per_parent = Counter(
        str(chunk.metadata["parent_id"]) for chunk in chunks
    )
    split_parent_count = sum(
        part_count > 1 for part_count in children_per_parent.values()
    )
    token_counts = [int(chunk.metadata["token_count"]) for chunk in chunks]

    print("\n===== THỐNG KÊ =====")
    print(f"Parent Điều: {parent_types['article']}")
    print(f"Parent mở đầu: {parent_types['preamble']}")
    print(f"Tổng child chunks: {len(chunks)}")
    print(f"Parent phải chia nhỏ: {split_parent_count}")

    if token_counts:
        print(f"Token nhỏ nhất: {min(token_counts)}")
        print(f"Token lớn nhất: {max(token_counts)}")
        print(f"Token trung bình: {sum(token_counts) / len(token_counts):.2f}")


def main() -> None:
    """Chạy pipeline đọc Markdown, parse parent, chia child, kiểm tra và ghi JSONL."""

    print(f"Đang tải tokenizer:\n{TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)

    print(f"\nĐang đọc Markdown:\n{INPUT_DIR.resolve()}")
    markdown_documents = load_markdown_files(INPUT_DIR)
    print(f"Đã đọc {len(markdown_documents)} file Markdown.")

    all_parents: list[Document] = []
    for index, markdown_document in enumerate(markdown_documents, start=1):
        parents = parse_legal_document(markdown_document)
        all_parents.extend(parents)
        article_count = sum(
            parent.metadata.get("chunk_type") == "article" for parent in parents
        )
        print(
            f"[{index:03d}/{len(markdown_documents):03d}] "
            f"{markdown_document.metadata['filename']}: {article_count} Điều"
        )

    if not all_parents:
        raise RuntimeError("Không tách được parent document nào.")

    all_chunks = [
        child
        for parent in all_parents
        for child in split_parent_document(parent, tokenizer)
    ]
    validate_chunks(all_chunks, tokenizer)
    write_jsonl(PARENTS_OUTPUT, all_parents)
    write_jsonl(CHUNKS_OUTPUT, all_chunks)

    print_statistics(all_parents, all_chunks)
    print(
        f"\n===== OUTPUT =====\n"
        f"{PARENTS_OUTPUT.resolve()}\n"
        f"{CHUNKS_OUTPUT.resolve()}"
    )


if __name__ == "__main__":
    main()
