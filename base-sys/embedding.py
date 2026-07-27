"""Sinh hybrid embedding cho legal chunk và lưu kết quả vào Qdrant.

Pipeline kiểm tra file JSON Lines do ``chunking.py`` tạo ra, bảo đảm collection
đích có schema dense/sparse phù hợp, mã hóa văn bản bằng BGE-M3 và upsert các
point theo batch. Point ID được sinh ổn định từ ``chunk_id`` nên chạy lại cùng dữ
liệu sẽ cập nhật point cũ thay vì nhân bản chúng.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data/UTS_VLC_chunked/child_chunks.jsonl"

MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "omnilex_legal_chunks"
QDRANT_URL = "http://localhost:6333"

# BGE-M3 tạo dense vector 1024 chiều; hai batch size điều khiển GPU và I/O riêng.
VECTOR_SIZE = 1024
EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 1024
MODEL_MAX_LENGTH = 1024
USE_FP16 = True

# Tên này là giao diện chung giữa schema collection, bước upsert và bước search.
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

ChunkRecord = dict[str, Any]


def validate_chunk_record(
    record: Any,
    path: Path,
    line_number: int,
) -> ChunkRecord:
    """Kiểm tra schema tối thiểu của một record JSONL và trả record đã xác thực.

    Record hợp lệ phải là object, có ``page_content`` là chuỗi không rỗng và
    ``metadata.chunk_id`` là chuỗi không rỗng. Thông báo luôn chứa file và số dòng
    để có thể sửa dữ liệu đầu vào trước khi tải model hoặc kết nối Qdrant.

    Raises:
        ValueError: Nếu record không đúng schema mà pipeline embedding yêu cầu.
    """

    location = f"dòng {line_number} của {path}"
    if not isinstance(record, dict):
        raise ValueError(f"{location} phải là một JSON object.")

    page_content = record.get("page_content")
    if not isinstance(page_content, str) or not page_content.strip():
        raise ValueError(f"{location} thiếu page_content dạng chuỗi không rỗng.")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{location} thiếu metadata dạng object.")

    chunk_id = metadata.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"{location} thiếu metadata.chunk_id dạng chuỗi không rỗng.")

    return record


def load_chunk_records(path: Path) -> list[ChunkRecord]:
    """Đọc và kiểm tra toàn bộ child chunk từ file JSON Lines.

    Dòng trống được bỏ qua. Mỗi dòng JSON được kiểm tra bằng
    ``validate_chunk_record`` và mọi ``chunk_id`` phải duy nhất để hai record
    không âm thầm ghi đè cùng một Qdrant point.

    Raises:
        FileNotFoundError: Nếu chưa có file child chunk tại ``path``.
        ValueError: Nếu JSON sai cú pháp, record sai schema, ID trùng hoặc file rỗng.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy child chunks: {path}. "
            "Hãy chạy chunking.py trước khi chạy embedding.py."
        )

    records: list[ChunkRecord] = []
    first_line_by_chunk_id: dict[str, int] = {}

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON không hợp lệ tại dòng {line_number} của {path}."
                ) from error

            record = validate_chunk_record(raw_record, path, line_number)
            chunk_id = record["metadata"]["chunk_id"]
            first_line = first_line_by_chunk_id.get(chunk_id)
            if first_line is not None:
                raise ValueError(
                    f"chunk_id trùng tại dòng {line_number}: {chunk_id!r}; "
                    f"ID xuất hiện lần đầu ở dòng {first_line}."
                )

            first_line_by_chunk_id[chunk_id] = line_number
            records.append(record)

    if not records:
        raise ValueError(f"File child chunks không có dữ liệu: {path}")

    return records


def ensure_collection(client: QdrantClient) -> None:
    """Tạo collection hybrid hoặc xác nhận collection hiện có tương thích.

    Schema yêu cầu named dense vector ``dense`` có ``VECTOR_SIZE`` chiều và
    cosine distance, cùng named sparse vector ``sparse``. Collection sai schema
    chỉ gây lỗi; hàm không tự xóa hay tạo lại để tránh mất dữ liệu ngoài ý muốn.

    Raises:
        RuntimeError: Nếu collection đã tồn tại nhưng schema không tương thích.
    """

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams()
            },
        )
        return

    collection = client.get_collection(COLLECTION_NAME)
    vectors_config = collection.config.params.vectors
    sparse_vectors_config = collection.config.params.sparse_vectors or {}
    dense_config = (
        vectors_config.get(DENSE_VECTOR_NAME)
        if isinstance(vectors_config, Mapping)
        else None
    )
    has_sparse_vector = (
        isinstance(sparse_vectors_config, Mapping)
        and SPARSE_VECTOR_NAME in sparse_vectors_config
    )
    schema_is_valid = (
        dense_config is not None
        and dense_config.size == VECTOR_SIZE
        and dense_config.distance == Distance.COSINE
        and has_sparse_vector
    )

    if not schema_is_valid:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' đã tồn tại nhưng không có schema "
            f"hybrid '{DENSE_VECTOR_NAME}' ({VECTOR_SIZE}, cosine) + "
            f"'{SPARSE_VECTOR_NAME}'. Hãy đổi COLLECTION_NAME hoặc chủ động "
            "tạo lại collection trước khi chạy embedding."
        )


def sparse_vector_from_lexical_weights(
    lexical_weights: Mapping[Any, Any] | None,
) -> SparseVector:
    """Chuyển lexical weights của BGE-M3 thành sparse vector của Qdrant.

    Token ID và trọng số được ép về ``int``/``float`` một lần, trọng số bằng 0 bị
    bỏ, rồi các cặp được sắp theo token ID để biểu diễn ổn định giữa các lần chạy.
    """

    if not lexical_weights:
        return SparseVector(indices=[], values=[])

    pairs: list[tuple[int, float]] = []
    for raw_token_id, raw_weight in lexical_weights.items():
        token_id = int(raw_token_id)
        weight = float(raw_weight)
        if weight != 0.0:
            pairs.append((token_id, weight))

    pairs.sort(key=lambda pair: pair[0])
    return SparseVector(
        indices=[token_id for token_id, _ in pairs],
        values=[weight for _, weight in pairs],
    )


def point_id(record: ChunkRecord) -> str:
    """Sinh UUID v5 ổn định từ tên collection và ``metadata.chunk_id``."""

    raw_id = f"{COLLECTION_NAME}:{record['metadata']['chunk_id']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))


def point_payload(record: ChunkRecord) -> dict[str, Any]:
    """Ghép toàn bộ metadata và văn bản có context thành payload Qdrant."""

    return {
        **record["metadata"],
        "text": record["page_content"],
    }


def dense_vector_to_list(dense_vector: Any) -> list[float]:
    """Chuẩn hóa dense vector thành list số thực và kiểm tra đúng số chiều.

    BGE-M3 thường trả NumPy array nên ``tolist`` được dùng khi có; sequence thuần
    Python cũng được chấp nhận. Kiểm tra tại đây tạo lỗi dễ hiểu trước request
    Qdrant nếu model hoặc cấu hình vector không khớp.

    Raises:
        RuntimeError: Nếu vector không phải sequence hoặc không đủ
            ``VECTOR_SIZE`` chiều.
    """

    values = (
        dense_vector.tolist()
        if hasattr(dense_vector, "tolist")
        else dense_vector
    )
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise RuntimeError("Dense embedding không phải một sequence số.")

    normalized = [float(value) for value in values]
    if len(normalized) != VECTOR_SIZE:
        raise RuntimeError(
            f"Dense embedding có {len(normalized)} chiều, cần {VECTOR_SIZE} chiều."
        )
    return normalized


def build_point(
    record: ChunkRecord,
    dense_embedding: Any,
    sparse_embedding: Mapping[Any, Any] | None,
) -> PointStruct:
    """Kết hợp một record với dense/sparse embedding thành Qdrant point."""

    return PointStruct(
        id=point_id(record),
        vector={
            DENSE_VECTOR_NAME: dense_vector_to_list(dense_embedding),
            SPARSE_VECTOR_NAME: sparse_vector_from_lexical_weights(sparse_embedding),
        },
        payload=point_payload(record),
    )


def encode_batch(
    model: BGEM3FlagModel,
    records: list[ChunkRecord],
) -> list[PointStruct]:
    """Mã hóa một batch record và chuyển kết quả thành các Qdrant point.

    Dense vector phục vụ semantic search, lexical weights phục vụ sparse keyword
    search, còn ColBERT vector được tắt vì collection không lưu multi-vector.
    Số dense và sparse embedding phải khớp chính xác số record trong batch.

    Raises:
        RuntimeError: Nếu output model thiếu trường hoặc có số phần tử không khớp.
    """

    embeddings = model.encode(
        [record["page_content"] for record in records],
        batch_size=EMBED_BATCH_SIZE,
        max_length=MODEL_MAX_LENGTH,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense_embeddings = embeddings.get("dense_vecs")
    sparse_embeddings = embeddings.get("lexical_weights")

    if dense_embeddings is None or sparse_embeddings is None:
        raise RuntimeError("BGE-M3 không trả về đủ dense_vecs và lexical_weights.")
    if len(dense_embeddings) != len(records) or len(sparse_embeddings) != len(records):
        raise RuntimeError(
            "Số embedding BGE-M3 trả về không khớp với số chunk trong batch."
        )

    return [
        build_point(record, dense_embedding, sparse_embedding)
        for record, dense_embedding, sparse_embedding in zip(
            records,
            dense_embeddings,
            sparse_embeddings,
        )
    ]


def upsert_points(client: QdrantClient, points: list[PointStruct]) -> None:
    """Ghi đồng bộ một batch point vào collection và chờ Qdrant áp dụng xong."""

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )


def embed_and_upsert_records(
    client: QdrantClient,
    model: BGEM3FlagModel,
    records: list[ChunkRecord],
) -> None:
    """Mã hóa mọi record theo batch GPU và upsert theo batch I/O độc lập.

    Mỗi nhóm ``EMBED_BATCH_SIZE`` được mã hóa rồi thêm vào hàng đợi. Hàng đợi được
    ghi thành các nhóm đúng ``UPSERT_BATCH_SIZE``; phần dư chỉ được ghi sau batch
    embedding cuối. UUID ổn định giúp thao tác có tính idempotent với cùng
    collection và ``chunk_id``.
    """

    pending_points: list[PointStruct] = []
    upserted_count = 0

    for start in range(0, len(records), EMBED_BATCH_SIZE):
        batch = records[start : start + EMBED_BATCH_SIZE]
        pending_points.extend(encode_batch(model, batch))
        embedded_count = start + len(batch)

        while len(pending_points) >= UPSERT_BATCH_SIZE:
            points_to_upsert = pending_points[:UPSERT_BATCH_SIZE]
            upsert_points(client, points_to_upsert)
            del pending_points[:UPSERT_BATCH_SIZE]
            upserted_count += len(points_to_upsert)
            print(
                f"Đã embedding {embedded_count}/{len(records)}; "
                f"upsert {upserted_count}/{len(records)} chunks."
            )

    if pending_points:
        upsert_points(client, pending_points)
        upserted_count += len(pending_points)
        print(
            f"Đã embedding {len(records)}/{len(records)}; "
            f"upsert {upserted_count}/{len(records)} chunks."
        )


def main() -> None:
    """Chạy pipeline kiểm tra input, schema Qdrant, tải model và upsert embedding."""

    records = load_chunk_records(CHUNKS_PATH)
    print(f"Số chunks cần embedding: {len(records)}")

    print(f"Đang kết nối Qdrant: {QDRANT_URL}")
    client = QdrantClient(url=QDRANT_URL)
    ensure_collection(client)

    print(f"Đang tải model: {MODEL_NAME}")
    model = BGEM3FlagModel(MODEL_NAME, use_fp16=USE_FP16)
    embed_and_upsert_records(client, model, records)

    print(f"Hoàn tất embedding vào collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
