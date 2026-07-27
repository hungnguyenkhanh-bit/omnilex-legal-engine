# OmniLex Legal Retrieval Pipeline

Luồng xử lý:

```text
download_dataset.py
        ↓
export_dataset.py
        ↓
chunking.py
        ↓
embedding.py → Qdrant
        ↓
query.py
```

## Tải dataset

Chạy:

```powershell
python download_dataset.py
```

Script tải dataset `undertheseanlp/UTS_VLC`, split `2026`, sau đó lưu thành:

```text
data/
├── UTS_VLC_2026/          # Hugging Face Dataset lưu trên đĩa
└── UTS_VLC_2026.parquet   # Bản Parquet
```

Dataset có thể tương đối lớn, vì vậy cần bảo đảm máy còn đủ dung lượng đĩa.

## Xuất từng văn bản thành Markdown

Sau khi bước tải dataset hoàn tất, chạy:

```powershell
python export_dataset.py
```

Mỗi văn bản được ghi thành một file `.md` trong:

```text
data/UTS_VLC_2026/
```

Ví dụ:

```text
data/UTS_VLC_2026/
├── code-2015-bo-luat-dan-su.md
├── law-2005-luat-thuong-mai.md
└── ...
```

Lưu ý: theo implementation hiện tại, `export_dataset.py` gọi
`load_dataset(...)` lần nữa để lấy split `2026`; script không đọc trực tiếp bản
dataset đã lưu bởi `download_dataset.py`. Vì vậy bước này vẫn cần kết nối mạng
và có thể sử dụng cache của Hugging Face nếu dữ liệu đã được tải trước đó.

## Chia văn bản thành parent và child chunks

Chạy:

```powershell
python chunking.py
```

Script thực hiện các công việc chính:

1. Tải tokenizer `BAAI/bge-m3`.
2. Đọc các file Markdown trong `data/UTS_VLC_2026/`.
3. Nhận diện cấu trúc Chương, Mục và Điều.
4. Tạo parent document ở cấp Điều.
5. Chia parent thành child chunks tối đa 700 token, overlap 80 token.
6. Kiểm tra kích thước chunk và ghi kết quả ra JSON Lines.

Output:

```text
data/UTS_VLC_chunked/
├── parent_articles.jsonl
└── child_chunks.jsonl
```

`embedding.py` sử dụng `child_chunks.jsonl`, vì vậy chỉ tiếp tục khi file này đã
được tạo thành công.

## Tạo embedding và lưu vào Qdrant

Bảo đảm Qdrant đang chạy, sau đó thực thi:

```powershell
python embedding.py
```

Script sẽ:

1. Đọc và kiểm tra `data/UTS_VLC_chunked/child_chunks.jsonl`.
2. Tạo hoặc kiểm tra collection `omnilex_legal_chunks`.
3. Tải model `BAAI/bge-m3`.
4. Sinh dense vector và sparse vector cho từng chunk.
5. Upsert các point vào Qdrant.

Schema vector mặc định:

| Thành phần | Giá trị |
|---|---|
| Collection | `omnilex_legal_chunks` |
| Qdrant URL | `http://localhost:6333` |
| Dense vector | `dense`, 1024 chiều, cosine |
| Sparse vector | `sparse` |
| Model | `BAAI/bge-m3` |

Point ID được tạo ổn định từ `chunk_id`. Chạy lại `embedding.py` với cùng dữ
liệu sẽ cập nhật các point tương ứng thay vì tạo bản sao có ID mới.

## Kiểm tra retrieval bằng query

### Chạy một query

```powershell
python query.py "Quyền thừa kế được quy định như thế nào?" --top-k 5
```

Có thể dùng dạng viết tắt:

```powershell
python query.py "Điều kiện có hiệu lực của giao dịch dân sự" -k 10
```

`query.py` embedding trực tiếp câu query rồi chạy hybrid search dense/sparse
bằng RRF. Script không dùng LLM để rewrite, reprompt, phân tích intent hoặc sinh
câu trả lời. Output là các chunk liên quan kèm RRF score và metadata.

### Chạy interactive mode

Interactive mode giữ BGE-M3 trong bộ nhớ để không phải tải lại model cho từng
câu query:

```powershell
python query.py --interactive --top-k 5
```

Hoặc:

```powershell
python query.py -i -k 5
```

Nhập query rồi nhấn `Enter`. Gõ `exit`, `quit` hoặc `q` để thoát.

### Các tùy chọn của query.py

```powershell
python query.py --help
```

Các tùy chọn chính:

| Tùy chọn | Ý nghĩa |
|---|---|
| `-i`, `--interactive` | Nhập nhiều query trong cùng một phiên |
| `-k`, `--top-k`, `--limit` | Số chunk cần trả về, mặc định là 5 |
| `--model-path` | Tên model hoặc đường dẫn BGE-M3 local |
| `--qdrant-url` | URL Qdrant |
| `--collection` | Tên Qdrant collection |
| `--offline` | Chỉ dùng model đã có trong local/cache |
| `--fp32` | Dùng FP32 khi chạy trên CPU |

Ví dụ dùng model đã tải sẵn:

```powershell
python query.py -i -k 5 --model-path D:\models\bge-m3 --offline
```

## Chạy toàn bộ pipeline

Sau khi virtual environment đã được kích hoạt, chạy lần lượt từ `base-sys`:

```powershell
python download_dataset.py
python export_dataset.py
python chunking.py
python embedding.py
python query.py --interactive --top-k 5
```

Không chạy đồng thời các bước vì output của bước trước là input của bước sau.

## Chia sẻ database không cần chạy lại embedding

Database đã embedding được phân phối dưới dạng Qdrant collection snapshot. Người
nhận không cần tải dataset, chạy `export_dataset.py`, `chunking.py` hoặc
`embedding.py`.

### Phía người tạo database

Qdrant chứa collection `omnilex_legal_chunks` phải đang chạy tại
`http://localhost:6333`.

Tạo snapshot local và file `snapshot-manifest.json`:

```powershell
.\create-snapshot.ps1
```

Snapshot được lưu tại:

```text
snapshots/omnilex_legal_chunks.snapshot
```

File `.snapshot` đã được loại khỏi Git vì có kích thước lớn. Để publish snapshot
thành GitHub Release asset, cài GitHub CLI, đăng nhập và chạy:

```powershell
gh auth login
.\publish-snapshot.ps1 -ReleaseTag database-v1
```

Script kiểm tra kích thước và SHA256 theo manifest trước khi upload. Nếu release
đã tồn tại, script cập nhật snapshot và manifest; nếu chưa tồn tại, script tạo
release mới.

Mặc định script publish dùng snapshot hiện có và không tạo lại database. Chỉ
dùng tùy chọn `-CreateSnapshot` khi thật sự muốn tạo phiên bản mới:

```powershell
.\publish-snapshot.ps1 -ReleaseTag database-v2 -CreateSnapshot
```

Trên Windows, Qdrant nên lưu storage trong Docker named volume. Không dùng bind
mount dạng `C:\qdrant_storage:/qdrant/storage` để tạo snapshot vì filesystem
bridge của Docker Desktop có thể làm hỏng các file WAL/segment nhỏ trong
snapshot.

Các file cần commit/đưa vào PR gồm:

```text
base-sys/
├── compose.yaml
├── Dockerfile.query
├── requirements-query.txt
├── create-snapshot.ps1
├── publish-snapshot.ps1
├── restore-snapshot.ps1
├── setup.ps1
├── snapshot-manifest.json
└── snapshots/
    └── .gitkeep
```

Không commit dataset, `child_chunks.jsonl`, raw Qdrant volume hoặc file
`.snapshot`.

### Phía người nhận

Yêu cầu duy nhất:

- Docker Desktop đang chạy.
- GitHub CLI `gh` nếu snapshot nằm trong GitHub Release.

Sau khi clone repository:

```powershell
cd omnilex-legal-engine\base-sys
gh auth login
.\setup.ps1 -ReleaseTag database-v1
```

`setup.ps1` tự động:

1. Tải snapshot và manifest từ GitHub Release nếu chưa có local.
2. Khởi động Qdrant `1.18.2` bằng Docker Compose.
3. Kiểm tra SHA256 của snapshot.
4. Restore collection `omnilex_legal_chunks`.
5. Build Docker image chỉ chứa môi trường chạy `query.py`.

Sau khi setup hoàn tất, chạy:

```powershell
docker compose run --rm query
```

Lần đầu tiên BGE-M3 được tải vào Docker volume cache. Những lần tiếp theo người
nhận chỉ cần:

```powershell
cd omnilex-legal-engine\base-sys
docker compose run --rm query
```

Nếu snapshot được gửi trực tiếp thay vì GitHub Release, chép file vào:

```text
base-sys/snapshots/omnilex_legal_chunks.snapshot
```

rồi chạy:

```powershell
.\setup.ps1 -SkipDownload
docker compose run --rm query
```

Dừng container nhưng giữ nguyên database và model cache:

```powershell
docker compose down
```

Không dùng `docker compose down -v` trừ khi muốn xóa cả database và model cache.

## Xử lý lỗi thường gặp

### Không kết nối được Qdrant

Thông báo thường có dạng `Connection refused`, `timed out` hoặc không tìm thấy
collection.

Kiểm tra container:

```powershell
docker ps -a --filter name=omnilex-qdrant
docker start omnilex-qdrant
```

Sau đó kiểm tra lại endpoint:

```powershell
Invoke-RestMethod http://localhost:6333/collections
```

### Không tìm thấy child_chunks.jsonl

Chạy lại:

```powershell
python chunking.py
```

và kiểm tra file:

```text
data/UTS_VLC_chunked/child_chunks.jsonl
```

### Không tìm thấy collection omnilex_legal_chunks

Collection được tạo bởi `embedding.py`. Hãy bảo đảm Qdrant đang chạy rồi thực
thi:

```powershell
python embedding.py
```

### Lỗi tải dataset, tokenizer hoặc BGE-M3

Kiểm tra kết nối Internet, dung lượng đĩa và cache Hugging Face. Lần chạy đầu
tiên của `download_dataset.py`, `export_dataset.py`, `chunking.py` và
`embedding.py` có thể cần tải dữ liệu hoặc model.

### CUDA hết bộ nhớ

Giảm `EMBED_BATCH_SIZE` trong `embedding.py`, sau đó chạy lại bước embedding.
Giá trị mặc định hiện tại là `32`.
