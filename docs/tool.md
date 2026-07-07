# 2-layer Tool Routing — giải thích bằng ví dụ

## 0. Vấn đề cần giải quyết

Task `chat` được cấp ~8 "group tool" (`math_tools_agent`, `text_tools_agent`, `measurement_tools_agent`, ...),
mỗi group lại bọc ~7-10 raw tool bên trong. Nếu đưa thẳng cả ~60 raw tool cho LLM chính chọn thì:

- prompt quá dài (schema của 60 tool),
- LLM dễ chọn nhầm domain.

Cách cũ: đưa 8 **group tool** cho LLM. Khi LLM gọi `math_tools_agent`, group tool đó tự chạy **một vòng
LLM con** (`ToolGroupAgent`) để tự chọn raw tool bên trong nó → tốn thêm 1 lượt gọi model cho mỗi domain.

Cách mới (2-layer routing): đoán trước domain nào cần, rồi đưa thẳng **raw tool của đúng domain đó** cho
LLM chính — không cần vòng LLM con nữa.

```
Cũ:   LLM chính --chọn--> [math_tools_agent] --tự chạy LLM con--> chọn raw tool --> thực thi
Mới:  Router (rẻ) --đoán domain--> lấy raw tool đúng domain --> LLM chính gọi thẳng --> thực thi
```

## 1. Sơ đồ tổng quan

```mermaid
flowchart TD
    Q["User query: 'căn bậc hai của 144 là bao nhiêu?'"] --> A{tool_routing_enabled?}
    A -- "false" --> FB[Fallback: dùng nguyên group tools đã cấu hình]
    A -- "true" --> B{Task có group tool nào\ntrong allowed_tool_names?}
    B -- "không (chỉ có raw names, hoặc rỗng)" --> FB
    B -- "có" --> C["LAYER 1: RouterModule\n(LLM rẻ, TaskType.ROUTER, tier LIGHT)"]

    C --> D{"group_id trả về?\n+ confidence >= threshold?"}
    D -- "null hoặc confidence thấp" --> FB
    D -- "OK, vd group = MATH" --> E["LAYER 2: embed(query) rồi\nquery SQL bảng ai_tools\nWHERE group_id='math' \nORDER BY cosine similarity\nLIMIT tool_retrieval_limit"]

    E --> F{Trả về tên tool nào không?}
    F -- "không (lỗi DB/embedding, catalog rỗng)" --> FB
    F -- "có, vd ['calculate', 'solve_equation']" --> G[resolve_tools: map tên -> callable thật qua TOOL_REGISTRY]
    G --> H{Task có escalation_tools_agent không?}
    H -- "có" --> I["Bind cho LLM chính:\n[calculate, solve_equation, escalation_tools_agent]"]
    H -- "không" --> J["Bind cho LLM chính:\n[calculate, solve_equation]"]

    FB --> K["Bind cho LLM chính:\ntoàn bộ group tools đã cấu hình\n(vd 8 group tool, mỗi cái tự có sub-agent loop riêng)"]

    I --> Z[LLM chính gọi tool trực tiếp, không qua sub-agent loop]
    J --> Z
    K --> Z2[LLM chính gọi group tool -> group tool tự chạy 1 vòng LLM con để chọn raw tool]

    style FB fill:#553,stroke:#a80
    style C fill:#245,stroke:#08f
    style E fill:#245,stroke:#08f
    style Z fill:#353,stroke:#0a0
    style Z2 fill:#533,stroke:#a00
```

## 2. Đi từng bước với ví dụ cụ thể

Câu hỏi: **"1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?"**
Task: `chat`, được cấu hình `chat_tool_names = ["math_tools_agent", "measurement_tools_agent", "escalation_tools_agent"]`.

### Bước 1 — Có route được không? (`tools/router.py:66-76`)

```python
if not settings.tool_routing_enabled:      # giả sử True, tiếp tục
    return None
allowed_groups = [GROUP_TOOL_NAME_TO_GROUP[name] for name in allowed_tool_names
                  if name in GROUP_TOOL_NAME_TO_GROUP]
# allowed_groups = [ToolGroup.MATH, ToolGroup.MEASUREMENT]
# (escalation_tools_agent không map vào group nào -> bị lọc ra ở bước này,
#  nó luôn được cộng thêm ở cuối thay vì được route tới)
```

### Bước 2 — Layer 1: `RouterModule` phân loại (`modules/router.py`)

Input gửi cho model (rẻ, tier LIGHT):
```
Tool groups:
- math: giải phương trình, tính toán số học, số nguyên tố...
- measurement: đổi đơn vị, hình học...

Student message:
1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?
```

Output kỳ vọng:
```json
{
  "reasoning": "Đây là bài toán tính vận tốc = quãng đường / thời gian, thuộc physics/math cơ bản...",
  "group_id": "math",
  "confidence": 0.9
}
```

Kiểm tra (`_classify`, dòng 107-126):
- `confidence 0.9 >= router_confidence_threshold` (mặc định vd 0.6) → **pass**.
- `group_id = "math"` có nằm trong `allowed_groups` không → có → trả `ToolGroup.MATH`.

*(Nếu câu hỏi là "chứng minh định lý Pytago bằng hình học giải tích" → model sẽ tự hạ `confidence` xuống thấp
vì đây là bài khó/đa bước → route thất bại → fallback về full group tools, có cả escalation.)*

### Bước 3 — Layer 2: tra catalog (`_retrieve`, dòng 128-140)

```python
embedding = await embed_text("1 người đi 60km trong 2 giờ, vận tốc trung bình là bao nhiêu?")
# SQL tương đương:
# SELECT name FROM ai_tools
# WHERE group_id = 'math'
# ORDER BY embedding <=> :query_embedding    -- cosine distance, pgvector
# LIMIT 5   -- settings.tool_retrieval_limit
```

Catalog `ai_tools` đã được `just sync-tools` embed sẵn mọi raw tool trong `math` (tên + description).
Kết quả trả về tên các tool gần nghĩa nhất, ví dụ:
```python
["calculate", "solve_equation"]
```

### Bước 4 — Resolve + ghép escalation (`select_tools`, dòng 78-91)

```python
tools = resolve_tools(["calculate", "solve_equation"])   # -> callable thật từ TOOL_REGISTRY
# escalation_tools_agent có trong allowed_tool_names -> cộng thêm
tools = [calculate, solve_equation, escalation_tools_agent]
```

→ Đây là danh sách tool cuối cùng bind cho LLM chính. LLM gọi thẳng `calculate(...)`, không phải đi qua
`math_tools_agent` rồi chờ nó tự chọn.

### Bước 5 — Fallback trong thực tế (`tutor_flow.py:275-286`)

```python
selected = await self.tool_router.select_tools(query=query, allowed_tool_names=self.context.chat_tool_names)
if selected is not None:
    return selected
return resolve_tools(self.context.chat_tool_names)   # trả nguyên group tools: math_tools_agent, measurement_tools_agent, escalation_tools_agent
```

`select_tools` trả `None` ở **bất kỳ** bước nào bị "không chắc" (routing tắt, không có group nào được cấp,
router không chọn được / confidence thấp, catalog rỗng, lỗi DB/embedding) → code không bao giờ throw lỗi,
chỉ lặng lẽ rớt về hành vi "kiểu cũ": bind nguyên group tool đã cấu hình.

## 3. Vì sao cần đồng bộ catalog (`just sync-tools`)

```mermaid
flowchart LR
    Code["Code: RAW_TOOLS_BY_GROUP\n(nguồn sự thật — các @tool trong tools.py)"] -- "just sync-tools" --> Sync["sync_tool_catalog()\nembed(name+description)\nupsert vào bảng ai_tools"]
    Sync --> DB[("Postgres: ai_tools\n(name, group_id, embedding, schema_json)")]
    DB -- "Layer 2 SELECT ... ORDER BY embedding" --> Router["ToolRouter._retrieve()"]
    Router -- "tên tool" --> Registry["TOOL_REGISTRY\n(map tên -> callable Python)"]
    Registry --> LLM["LLM chính gọi tool thật"]
```

Tool là hàm Python — **không thể lưu trong DB**. DB chỉ lưu index để tìm kiếm (embedding + tên + mô tả).
Việc thực thi luôn quay lại `TOOL_REGISTRY` trong code. Nếu quên chạy `just sync-tools` sau khi thêm tool
mới: catalog không có nó → Layer 2 không tìm ra nó → không lỗi gì cả, chỉ đơn giản là câu hỏi đó sẽ rơi về
fallback (group tool) thay vì được route hẹp.

## 4. Bảng tóm tắt "điều kiện fallback"

| Điều kiện | Nơi kiểm tra | Kết quả |
|---|---|---|
| `tool_routing_enabled = False` | `select_tools` đầu hàm | fallback ngay, không gọi model nào |
| Task chỉ cấp raw tool name (không phải group tool) | `select_tools`, `allowed_groups` rỗng | fallback, không route |
| Router trả `group_id = null` | `_classify` | fallback |
| Router trả `group_id` lạ (hallucination, không có trong taxonomy đã gửi) | `_classify`, tra dict `allowed_groups` | fallback |
| `confidence < router_confidence_threshold` | `_classify` | fallback (dành cho câu hỏi khó/đa domain) |
| Lỗi gateway khi gọi RouterModule | `_classify`, bắt `GatewayError` | fallback |
| Lỗi embedding hoặc DB khi query catalog | `_retrieve`, bắt `Exception` | fallback |
| Catalog rỗng / chưa sync cho group đó | `_retrieve` trả `[]` | fallback |
| `resolve_tools(names)` không map ra tool nào | `select_tools` | fallback |

Ở mọi hàng trên, "fallback" nghĩa là: dùng lại `resolve_tools(allowed_tool_names)` — tức **toàn bộ group
tool đã cấu hình cho task đó**, y hệt hành vi trước khi có 2-layer routing.
