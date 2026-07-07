# 2-layer Tool Routing — giải thích bằng ví dụ

> Cập nhật: Layer 1 giờ có 2 bước con — **1a** vector search trên bảng
> `ai_tool_groups` (mới) để thu hẹp domain xuống vài ứng viên, rồi **1b**
> `RouterModule` (LLM, structured output) xác nhận 1 ứng viên trong số đó.
> Không còn công tắc tắt routing (`tool_routing_enabled` đã bị xoá) — routing
> luôn chạy. `escalation_tools_agent` giờ được bind **vô điều kiện** ở mọi
> lời gọi, bất kể `task_tools` cấu hình gì. Khi không tìm được group nào phù
> hợp, hệ thống không còn bind rộng ra mọi domain nữa — chỉ bind escalation
> và tiêm thêm 1 "notice" vào ngữ cảnh của model.

## 0. Vấn đề cần giải quyết

Task `chat` được cấp ~7 "group tool name" (`math_tools_agent`,
`text_tools_agent`, ...) làm nhãn taxonomy — không phải tool thực thi được
(trừ `escalation_tools_agent`). Mỗi domain có ~7-10 raw tool bên trong.
Router cần đoán đúng domain trước khi bind raw tool cho LLM chính, để prompt
không phải mang theo schema của tất cả ~60 tool.

```
Router (Layer 1a: vector) --> ứng viên domain --> (Layer 1b: LLM xác nhận) --> domain đã chốt
                                                                                    │
                                                                                    ▼
                                                          Layer 2 (vector trong domain đó) --> raw tools
                                                                                    │
                                                                                    ▼
                                                          LLM chính bind thẳng raw tools + escalation
```

## 1. Sơ đồ tổng quan

```mermaid
flowchart TD
    Q["User query: 'căn bậc hai của 144 là bao nhiêu?'"] --> B{allowed_tool_names có\ngroup tool name nào không?}
    B -- "không (raw tool name, hoặc rỗng)" --> R0["resolve_tools(allowed_tool_names) + escalation\n— dùng nguyên tên đã cấp, không route"]
    B -- "có, vd math_tools_agent" --> C["LAYER 1a: embed(query) rồi\nquery SQL bảng ai_tool_groups\nWHERE group_id IN (allowed groups)\nORDER BY cosine similarity\nLIMIT group_retrieval_limit"]

    C --> D{Có ứng viên nào không?}
    D -- "không (catalog rỗng/lỗi DB/embedding)" --> NOTFOUND["'Group not found':\nbind CHỈ escalation_tools_agent\n+ tiêm CATEGORY_NOT_SUPPORTED_NOTICE\nvào context của model"]
    D -- "có, vd ['math', 'physics']" --> E["LAYER 1b: RouterModule (LLM, structured output)\nchỉ chọn trong số ỨNG VIÊN đã thu hẹp\n(không phải toàn bộ allowed_groups)"]

    E --> F{"group_id hợp lệ?\n+ confidence >= threshold?"}
    F -- "null / hallucinate / confidence thấp / lỗi gateway" --> NOTFOUND
    F -- "OK, vd group = MATH" --> G["LAYER 2: embed(query) lại, rồi\nquery SQL bảng ai_tools\nWHERE group_id='math'\nORDER BY cosine similarity\nLIMIT tool_retrieval_limit"]

    G --> H{Trả về tên tool nào không?}
    H -- "không (lỗi DB/embedding, catalog rỗng)" --> ESCONLY["'Layer 2 miss':\nbind CHỈ escalation_tools_agent\n(không notice — escalation tự là tín hiệu)"]
    H -- "có, vd ['calculate', 'solve_equation']" --> I[resolve_tools + escalation]

    NOTFOUND --> Z["LLM chính bind trực tiếp, gọi tool ngay\n— KHÔNG có sub-agent nào ở bất kỳ nhánh nào"]
    ESCONLY --> Z
    I --> Z
    R0 --> Z

    style C fill:#245,stroke:#08f
    style E fill:#245,stroke:#08f
    style G fill:#245,stroke:#08f
    style Z fill:#353,stroke:#0a0
    style NOTFOUND fill:#543,stroke:#a80
    style ESCONLY fill:#543,stroke:#a80
```

Chỉ còn **2 kết cục suy giảm** (so với 3 trước đây), và cả hai đều chỉ bind
`escalation_tools_agent` — không còn nhánh nào bind rộng ra "mọi raw tool
của mọi domain được cấp" hay "toàn bộ raw tool của 1 domain không lọc" nữa.

## 2. Đi từng bước với ví dụ cụ thể

Câu hỏi: **"1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?"**
Task: `chat`, cấu hình `chat_tool_names = ["math_tools_agent", "measurement_tools_agent"]`
(escalation không cần liệt kê — nó luôn được bind).

### Bước 1 — Có group nào để route không? (`tools/router.py`)

```python
allowed_groups = [GROUP_TOOL_NAME_TO_GROUP[name] for name in allowed_tool_names
                  if name in GROUP_TOOL_NAME_TO_GROUP]
# allowed_groups = [ToolGroup.MATH, ToolGroup.MEASUREMENT]
```

Nếu `allowed_groups` rỗng (task được cấp raw tool name trực tiếp) →
`ToolSelection(tools=[*resolve_tools(allowed_tool_names), escalation])`,
không route gì cả.

### Bước 2 — Layer 1a: vector search trên `ai_tool_groups`

```python
embedding = await embed_text("1 người đi 60km trong 2 giờ...")
# SELECT group_id FROM ai_tool_groups
# WHERE group_id IN ('math', 'measurement')
# ORDER BY embedding <=> :query_embedding
# LIMIT group_retrieval_limit   -- mặc định 3
```

Kết quả: `["math", "measurement"]` (ví dụ) — đây là **ứng viên**, chưa phải
quyết định cuối. Nếu catalog rỗng/chưa sync/lỗi DB/embedding → trả về `[]`
→ nhảy thẳng tới nhánh "group not found" (bước 6), **không** gọi
`RouterModule` (tiết kiệm 1 lượt LLM khi biết chắc sẽ không có gì để chọn).

### Bước 3 — Layer 1b: `RouterModule` xác nhận (structured output)

Taxonomy gửi cho model **chỉ gồm các ứng viên đã thu hẹp** ở bước 2 (không
phải toàn bộ `allowed_groups`):

```
Tool groups:
- math: giải phương trình, tính toán số học, số nguyên tố...
- measurement: đổi đơn vị, hình học...

Student message:
1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?
```

`RouterModule` là `BaseModule` với `output_schema = RouterOutput` — output
**luôn** là JSON đúng schema (`reasoning`, `group_id`, `confidence`), được
gateway ép kiểu qua `function_calling`/`json_schema`, không phải text tự do.

```json
{"reasoning": "Đây là bài toán vận tốc = quãng đường / thời gian...", "group_id": "math", "confidence": 0.9}
```

Kiểm tra: `confidence >= router_confidence_threshold` (mặc định 0.6) và
`group_id` phải nằm trong **danh sách ứng viên đã gửi** (chống hallucination)
→ nếu cả hai đều đạt, group được xác nhận. Nếu không (null / id lạ /
confidence thấp / lỗi gateway) → nhánh "group not found".

### Bước 4a — "Group not found" → escalation + notice

```python
return ToolSelection(
    tools=[escalation_tools_agent],
    notice=CATEGORY_NOT_SUPPORTED_NOTICE,
)
```

`notice` được `tutor_flow.py` tiêm vào làm 1 `SystemMessage` ngay sau system
prompt chính (cho chat) hoặc ngay trong message list nhỏ của
`_gather_tool_context` (cho hint/solution) — model **thấy** thông báo này
như một phần ngữ cảnh, và tự quyết định: dùng escalation nếu cần tính toán
chính xác, hoặc trả lời trực tiếp nếu không.

### Bước 4b — Group xác nhận → Layer 2 (không đổi so với trước)

```python
embedding = await embed_text(query)  # embed lại (không tái dùng embedding của bước 2)
# SELECT name FROM ai_tools WHERE group_id = 'math'
# ORDER BY embedding <=> :query_embedding LIMIT tool_retrieval_limit
```

Kết quả: `["calculate", "solve_equation"]`.

- Có tool → `ToolSelection(tools=[calculate, solve_equation, escalation])`,
  không notice.
- Không có tool (catalog rỗng/lỗi) → `ToolSelection(tools=[escalation])`,
  không notice — sự có mặt của escalation tự nó đã là tín hiệu.

## 3. Vì sao cần đồng bộ 2 catalog (`just sync-tools`)

```mermaid
flowchart LR
    CodeG["Code: TOOL_GROUP_DESCRIPTIONS\n(taxonomy — mô tả từng ToolGroup)"] -- "just sync-tools" --> SyncG["embed(description)\nupsert vào ai_tool_groups"]
    CodeT["Code: RAW_TOOLS_BY_GROUP\n(các @tool trong tools.py)"] -- "just sync-tools" --> SyncT["embed(name+description)\nupsert vào ai_tools"]
    SyncG --> DBG[("Postgres: ai_tool_groups\n(group_id, description, embedding)")]
    SyncT --> DBT[("Postgres: ai_tools\n(name, group_id, description, embedding)")]
    DBG -- "Layer 1a" --> RouterA["ToolRouter._retrieve_group_candidates()"]
    DBT -- "Layer 2" --> RouterB["ToolRouter._retrieve()"]
    RouterA --> RouterModule["RouterModule xác nhận (Layer 1b)"]
    RouterModule --> RouterB
    RouterB -- "tên tool" --> Registry["TOOL_REGISTRY\n(map tên -> callable Python)"]
    Registry --> LLM["LLM chính gọi tool thật"]
```

Cả 2 catalog đều chỉ là **index tìm kiếm**, không phải nguồn thực thi — tool
callable và mô tả taxonomy đều sống trong code. `just sync-tools` giờ đồng
bộ **cả hai** trong 1 lần chạy (`sync_tool_catalog` gọi cả `_sync_tools` và
`_sync_groups`). Quên sync sau khi thêm domain mới → Layer 1a không bao giờ
route tới domain đó được (rơi vào "group not found" ngay từ đầu, không phải
lỗi, chỉ là domain đó vô hình với router).

## 4. Bảng tóm tắt kết quả ở mọi nhánh

| Điều kiện | Kết quả bind cho LLM chính | Notice? |
|---|---|---|
| Task chỉ cấp raw tool name (không phải group tool name) | Đúng raw tool được cấp + escalation | Không |
| Layer 1a: catalog rỗng/chưa sync/lỗi DB/embedding | Chỉ `escalation_tools_agent` | **Có** — "category not supported" |
| Layer 1b: `group_id = null` / id lạ / confidence thấp / lỗi gateway | Chỉ `escalation_tools_agent` | **Có** |
| Layer 1b xác nhận 1 group, Layer 2 trả về tên tool | Raw tools đã thu hẹp + escalation | Không |
| Layer 1b xác nhận 1 group, nhưng Layer 2 rỗng/lỗi | Chỉ `escalation_tools_agent` | Không |

`escalation_tools_agent` **luôn có mặt** trong mọi hàng trên, bất kể
`TutorSettings.task_tools` có liệt kê nó hay không — nó không còn là một
phần của taxonomy có thể route tới (vì domain `escalation` không có raw
tool), mà là tool cố định `ToolRouter.select_tools` tự thêm vào cuối.

`math_tools_agent`, `text_tools_agent`, ... **không bao giờ** được bind trực
tiếp cho model nữa — chúng chỉ là nhãn cấu hình (`GroupToolName`) để
`GROUP_TOOL_NAME_TO_GROUP` biết task này được phép dùng domain nào.
