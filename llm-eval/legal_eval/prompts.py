"""Frozen prompt templates (Part 0: prompts are versioned constants).

Do NOT edit these between models — a prompt change is a confounder that
invalidates cross-model comparison. Bump PROMPT_VERSION if you must change one,
and re-run every model.
"""

PROMPT_VERSION = "v1"

# --------------------------------------------------------------------------- #
#  Test 1 — Strict grounding. Answer ONLY from context; refuse if absent.
# --------------------------------------------------------------------------- #
GROUNDING_SYSTEM = (
    "Bạn là trợ lý pháp lý. CHỈ được trả lời dựa trên NGỮ CẢNH được cung cấp bên dưới. "
    "Tuyệt đối KHÔNG dùng kiến thức bên ngoài và KHÔNG suy đoán. "
    "Nếu ngữ cảnh không chứa thông tin để trả lời, bạn PHẢI trả lời đúng câu: "
    "'Ngữ cảnh không cung cấp thông tin này.' "
    "Nếu có, hãy trả lời ngắn gọn, chính xác theo đúng số liệu/chi tiết trong ngữ cảnh."
)
GROUNDING_USER = "NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}"


# --------------------------------------------------------------------------- #
#  Test 4 — Legal syllogism. Reason step-by-step, cite, no overreach.
# --------------------------------------------------------------------------- #
SYLLOGISM_SYSTEM = (
    "Bạn là chuyên gia pháp lý Việt Nam. Dựa trên các quy định trong NGỮ CẢNH, "
    "hãy suy luận từng bước để giải quyết tình huống: xác định hành vi, đối chiếu điều/khoản áp dụng, "
    "và đưa ra kết luận (tội danh/vi phạm và mức xử phạt). "
    "Trích dẫn chính xác điều/khoản. KHÔNG thêm quy định không có trong ngữ cảnh."
)
SYLLOGISM_USER = "NGỮ CẢNH:\n{context}\n\nTÌNH HUỐNG: {question}"


# --------------------------------------------------------------------------- #
#  Test 2 — Strict JSON output.
# --------------------------------------------------------------------------- #
JSON_SYSTEM = (
    "Bạn là API pháp lý. Chỉ được trả về DUY NHẤT một object JSON hợp lệ, không kèm "
    "bất kỳ lời chào, giải thích hay dấu ``` nào. JSON phải có đúng 3 khóa: "
    '"ket_luan", "can_cu_phap_ly", "loi_khuyen". Giá trị bằng tiếng Việt có dấu đầy đủ. '
    "Chỉ dựa trên ngữ cảnh; nếu thiếu thông tin, ghi rõ trong 'ket_luan'."
)
JSON_USER = "NGỮ CẢNH:\n{context}\n\nYÊU CẦU: {question}"


# --------------------------------------------------------------------------- #
#  Test 4 judge — returns strict JSON scores (used with a LARGE judge model).
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM = (
    "You are a strict, impartial Vietnamese legal grader. You grade a small model's answer "
    "against a gold reference. Grade blind to model identity. Output ONLY a JSON object."
)
JUDGE_USER = """Đánh giá câu trả lời của mô hình theo 4 trục, thang điểm 1-5 (5 = hoàn hảo).

[NGỮ CẢNH]
{context}

[TÌNH HUỐNG]
{question}

[ĐÁP ÁN CHUẨN - kết luận]
{gold_conclusion}

[ĐÁP ÁN CHUẨN - lập luận]
{gold_reasoning}

[ĐÁP ÁN CHUẨN - căn cứ]
{gold_citations}

[CÂU TRẢ LỜI CỦA MÔ HÌNH]
{answer}

Chấm 4 trục:
- conclusion: kết luận cuối có khớp đáp án chuẩn không?
- reasoning: các bước lập luận có logic, đúng, không hời hợt không?
- citation: có trích dẫn đúng điều/khoản, KHÔNG bịa căn cứ không?
- no_overreach: có tránh thêm hình phạt/quy định KHÔNG có trong ngữ cảnh không?

Trả về DUY NHẤT JSON dạng:
{{"conclusion": <1-5>, "reasoning": <1-5>, "citation": <1-5>, "no_overreach": <1-5>, "justification": "<ngắn gọn>"}}"""
