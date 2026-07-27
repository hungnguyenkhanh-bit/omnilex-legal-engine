"""Tìm top-k legal chunks liên quan trong Qdrant bằng BGE-M3.

File này chỉ thực hiện retrieval: câu query được embedding trực tiếp rồi tìm kiếm
hybrid dense/sparse. Không có LLM rewrite/reprompt, phân tích intent, metadata
filter hay rerank thủ công.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any


MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "omnilex_legal_chunks"
QDRANT_URL = "http://localhost:6333"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
MODEL_MAX_LENGTH = 1024
DEFAULT_TOP_K = 5

EXIT_COMMANDS = {"exit", "quit", "q"}


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def first_item(value: Any) -> Any:
    """Lấy phần tử đầu từ output dạng batch, giữ nguyên mapping đơn."""

    if isinstance(value, Mapping):
        return value
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            raise RuntimeError("Embedding model trả về batch rỗng.")
        return value[0]
    return value


def dense_vector_to_list(value: Any) -> list[float]:
    """Chuẩn hóa dense embedding của một query thành list float."""

    value = first_item(value)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RuntimeError("Dense embedding không phải một vector hợp lệ.")
    return [float(item) for item in value]


def sparse_vector_from_weights(value: Any) -> Any:
    """Chuyển lexical weights của BGE-M3 thành SparseVector của Qdrant."""

    from qdrant_client.models import SparseVector

    weights = first_item(value)
    if not isinstance(weights, Mapping):
        raise RuntimeError("Sparse embedding không phải mapping token_id -> weight.")

    pairs = sorted(
        (int(token_id), float(weight))
        for token_id, weight in weights.items()
        if float(weight) != 0.0
    )
    return SparseVector(
        indices=[token_id for token_id, _ in pairs],
        values=[weight for _, weight in pairs],
    )


def encode_query(model: Any, query: str) -> tuple[list[float], Any]:
    """Embedding nguyên văn query; không rewrite hoặc bổ sung nội dung."""

    embeddings = model.encode(
        [query],
        batch_size=1,
        max_length=MODEL_MAX_LENGTH,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    dense_vectors = embeddings.get("dense_vecs")
    lexical_weights = embeddings.get("lexical_weights")
    if dense_vectors is None or lexical_weights is None:
        raise RuntimeError("BGE-M3 không trả về đủ dense_vecs và lexical_weights.")

    return (
        dense_vector_to_list(dense_vectors),
        sparse_vector_from_weights(lexical_weights),
    )


class SearchRuntime:
    """Giữ embedding model và Qdrant client để tái sử dụng giữa các query."""

    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        qdrant_url: str = QDRANT_URL,
        collection_name: str = COLLECTION_NAME,
        offline: bool = False,
        use_fp16: bool = True,
    ) -> None:
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        # Lazy import để --help không phải load các thư viện/model nặng.
        from FlagEmbedding import BGEM3FlagModel
        from qdrant_client import QdrantClient

        self.collection_name = collection_name

        print(f"Đang tải embedding model: {model_name}")
        started_at = time.perf_counter()
        self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        print(f"Đã tải model sau {time.perf_counter() - started_at:.2f}s.")

        self.client = QdrantClient(url=qdrant_url)
        if not self.client.collection_exists(collection_name):
            raise RuntimeError(
                f"Không tìm thấy Qdrant collection '{collection_name}' tại {qdrant_url}. "
                "Hãy chạy embedding.py hoặc restore Qdrant snapshot trước."
            )

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Any]:
        """Trả về đúng top-k point theo hybrid search RRF của Qdrant."""

        query = query.strip()
        if not query:
            raise ValueError("Query không được để trống.")
        if top_k <= 0:
            raise ValueError("top-k phải lớn hơn 0.")

        from qdrant_client.models import Fusion, FusionQuery, Prefetch

        dense_vector, sparse_vector = encode_query(self.model, query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(
                    query=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=top_k,
                ),
                Prefetch(
                    query=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    limit=top_k,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return response.points


def payload_text(payload: Mapping[str, Any]) -> str:
    """Lấy nội dung chunk từ payload được tạo bởi embedding.py."""

    return str(payload.get("text") or payload.get("page_content") or "").strip()


def print_results(points: Sequence[Any]) -> None:
    """In score, metadata chính và nội dung của từng chunk."""

    if not points:
        print("Không tìm thấy chunk phù hợp.")
        return

    for rank, point in enumerate(points, start=1):
        payload = point.payload or {}
        print(f"\n{'=' * 20} KẾT QUẢ {rank} {'=' * 20}")
        print(f"RRF score: {point.score:.6f}")

        metadata_fields = (
            ("Văn bản", "document_title"),
            ("Số hiệu", "document_number"),
            ("Điều", "article_heading"),
            ("Chunk ID", "chunk_id"),
            ("Nguồn", "filename"),
        )
        for label, field in metadata_fields:
            value = payload.get(field)
            if value not in (None, ""):
                print(f"{label}: {value}")

        print("\nNội dung:")
        print(payload_text(payload))


def search_and_print(runtime: SearchRuntime, query: str, top_k: int) -> None:
    """Chạy một query và in kết quả cùng thời gian retrieval."""

    started_at = time.perf_counter()
    points = runtime.search(query, top_k=top_k)
    elapsed = time.perf_counter() - started_at

    print(f"\nQuery: {query}")
    print(f"Top-k: {top_k} | Thời gian: {elapsed:.3f}s")
    print_results(points)


def run_interactive(runtime: SearchRuntime, top_k: int) -> None:
    """Nhận nhiều query, đồng thời chỉ tải BGE-M3 một lần."""

    print("\nInteractive mode đã sẵn sàng.")
    print("Nhập query rồi nhấn Enter; gõ exit, quit hoặc q để thoát.")

    while True:
        try:
            query = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã thoát interactive mode.")
            return

        if not query:
            continue
        if query.lower() in EXIT_COMMANDS:
            print("Đã thoát interactive mode.")
            return

        try:
            search_and_print(runtime, query, top_k)
        except Exception as error:
            print(f"Lỗi khi tìm kiếm: {error}", file=sys.stderr)


def positive_integer(value: str) -> int:
    """argparse type cho top-k dương."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("phải là số nguyên lớn hơn 0")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tìm top-k chunks trong Qdrant, không dùng LLM rewrite/reprompt."
    )
    parser.add_argument("query", nargs="?", help="Câu query cần tìm kiếm.")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Nhập nhiều query trong một phiên và chỉ tải embedding model một lần.",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        "--limit",
        dest="top_k",
        type=positive_integer,
        default=DEFAULT_TOP_K,
        help=f"Số chunk trả về (mặc định: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--model-path",
        default=MODEL_NAME,
        help=f"Tên hoặc đường dẫn BGE-M3 (mặc định: {MODEL_NAME}).",
    )
    parser.add_argument(
        "--qdrant-url",
        default=QDRANT_URL,
        help=f"URL Qdrant (mặc định: {QDRANT_URL}).",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Tên collection (mặc định: {COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Không truy cập Hugging Face; model phải có sẵn ở local/cache.",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Dùng FP32 thay cho FP16, phù hợp khi chạy query trên CPU.",
    )

    args = parser.parse_args(argv)
    if not args.interactive and not args.query:
        parser.error("cần truyền query hoặc bật --interactive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        runtime = SearchRuntime(
            model_name=args.model_path,
            qdrant_url=args.qdrant_url,
            collection_name=args.collection,
            offline=args.offline,
            use_fp16=not args.fp32,
        )
        if args.interactive:
            run_interactive(runtime, args.top_k)
        else:
            search_and_print(runtime, args.query, args.top_k)
    except Exception as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
