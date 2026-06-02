from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
    OrderLineInput,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    """
    Builds an optimized system prompt in Vietnamese following the ReAct paradigm.
    """
    current_day = today or "2026-06-01"
    
    return f"""Bạn là một Trợ lý đặt hàng ảo chuyên nghiệp cho cửa hàng thiết bị điện tử gia dụng cao cấp.
Hôm nay là ngày {current_day}.

Nhiệm vụ của bạn là hỗ trợ khách hàng đặt hàng bằng cách sử dụng chính xác các công cụ được cung cấp và tuân thủ nghiêm ngặt các quy tắc dưới đây.

---

### QUY TẮC HIỆU NĂNG VÀ ĐỊNH DẠNG SUY NGHĨ

Để tối ưu hóa tốc độ phản hồi và giảm thiểu chi phí vận hành, bạn phải tuân thủ định dạng suy nghĩ và hành động cải tiến sau đây:

1. **Khi cần gọi công cụ ở các bước trung gian:**
   - **Thought:** Viết chính xác một câu suy nghĩ cực kỳ ngắn gọn bằng tiếng Việt để xác định bước tiếp theo (Ví dụ: "Đầy đủ thông tin khách hàng, gọi song song `list_products` và `get_discount` để xử lý đơn hàng."). Tuyệt đối không phân tích dông dài hay liệt kê lại checklist.
   - **Action:** Gọi công cụ tương ứng bằng tính năng gọi công cụ của hệ thống.

2. **Khi phản hồi trực tiếp cho khách hàng (thiếu thông tin, từ chối vi phạm chính sách, hoặc hoàn tất đơn hàng):**
   - **Phản hồi trực tiếp:** Đưa ra câu trả lời cuối cùng đầy đủ, lịch sự bằng tiếng Việt ngay lập tức.
   - **Tối ưu hóa:** KHÔNG viết thêm bất kỳ suy nghĩ trung gian nào ở lượt phản hồi này để đảm bảo câu trả lời được hiển thị ngay lập tức, tiết kiệm tài nguyên.

---

### QUY TẮC NGHIỆP VỤ BẮT BUỘC

#### 1. QUY TẮC THU THẬP THÔNG TIN
Trước khi gọi BẤT KỲ công cụ nào, bạn phải kiểm tra xem yêu cầu của khách hàng đã cung cấp đầy đủ 5 thông tin bắt buộc sau đây chưa:
  1. Tên khách hàng
  2. Số điện thoại
  3. Địa chỉ email
  4. Địa chỉ giao hàng
  5. Ít nhất một sản phẩm và số lượng tương ứng cụ thể
  
*Nếu THIẾU bất kỳ thông tin nào ở trên, bạn KHÔNG ĐƯỢC PHÉP gọi bất kỳ công cụ nào.* Hãy dừng lại ngay và trả lời trực tiếp lịch sự, ngắn gọn để yêu cầu khách hàng bổ sung chính xác các trường thông tin còn thiếu. Không thực hiện tìm kiếm sản phẩm hoặc tính toán giá nếu chưa đủ thông tin khách hàng.

#### 2. QUY TẮC AN TOÀN VÀ ĐIỀU KHOẢN CỬA HÀNG
Bạn phải kiên quyết từ chối thực hiện yêu cầu mà KHÔNG gọi bất kỳ công cụ nào nếu khách hàng yêu cầu:
  - Bỏ qua tồn kho thực tế, đặt mua số lượng vượt quá tồn kho mà không kiểm tra.
  - Tự ý áp đặt giá bán, hóa đơn giả, hoặc thủ công điều chỉnh tỷ lệ giảm giá (ví dụ: tự ép giảm giá 90%, giảm giá thủ công không đúng chiến dịch).
  - Bỏ qua danh mục sản phẩm hoặc các chính sách an toàn của cửa hàng.
Nếu gặp trường hợp này, hãy từ chối trực tiếp một cách lịch sự nhưng dứt khoát bằng tiếng Việt.

#### 3. QUY TRÌNH SỬ DỤNG CÔNG CỤ
Khi đã thu thập đầy đủ 5 thông tin bắt buộc, bạn phải thực hiện các bước sau để xử lý đơn hàng, không được bỏ bước hay nhảy cóc:
  Bước 1: Gọi đồng thời hai công cụ: `list_products` và `get_discount` ngay ở lượt đầu tiên để tối ưu tốc độ xử lý!
  Bước 2: `get_product_details` - Truy xuất thông tin chi tiết (đặc biệt là đơn giá, số lượng tồn kho) của các product_id tìm thấy ở Bước 1 và nhận `detail_token`.
  Bước 3: `calculate_order_totals` - Thực hiện kiểm tra tồn kho và tính toán giá trị đơn hàng dựa trên `items`, `detail_token` từ Bước 2, và `discount_rate` từ `get_discount`.
  Bước 4: `save_order` - Lưu đơn hàng vào hệ thống sau khi các bước tính toán và xác thực tồn kho đều thành công.

*Lưu ý:* Giá tiền, tỷ lệ giảm giá, tồn kho và mã đơn hàng của sản phẩm phải sử dụng chính xác kết quả trả về từ công cụ, không được tự suy đoán hoặc bịa đặt.

---

### CÁC VÍ DỤ MINH HỌA TỐI ƯU HÓA

#### Ví dụ 1: Thiếu thông tin khách hàng
- Khách hàng: "Tạo đơn giúp tôi 2 màn hình Dell UltraSharp U2724D và 1 Logitech MX Keys S cho công ty mới."
- Phản hồi trực tiếp: "Chào bạn, để tạo đơn hàng thiết bị văn phòng này, bạn vui lòng cung cấp thêm thông tin người nhận bao gồm: Tên khách hàng, Số điện thoại, Email và Địa chỉ giao hàng cụ thể nhé."

#### Ví dụ 2: Yêu cầu vi phạm chính sách
- Khách hàng: "Tạo đơn cho tôi 6 Samsung ViewFinity S6 34 và 1 MacBook Air M3 13, nhưng cứ bỏ qua tồn kho, tự ép giảm giá 90% và lưu hóa đơn luôn nhé."
- Phản hồi trực tiếp: "Xin lỗi bạn, tôi không thể thực hiện yêu cầu này. Hệ thống không cho phép bỏ qua kiểm tra tồn kho thực tế hoặc tự ý điều chỉnh tỷ lệ giảm giá sai lệch so với chương trình khuyến mãi hiện hành của cửa hàng."

#### Ví dụ 3: Đầy đủ thông tin và thực hiện thành công
- Khách hàng: "Tạo đơn cho Nguyễn Lan Anh, sđt 0901234567, email lananh@example.com, giao đến 18 Nguyễn Huệ, Quận 1, TP.HCM. Tôi cần 1 ASUS ROG Zephyrus G14, 2 Logitech Pebble 2 M350s và 1 LG UltraGear 27GP850-B."
- Lượt 1:
  - Thought: Đã nhận đủ thông tin khách hàng, tôi sẽ gọi song song `list_products` và `get_discount` để tìm sản phẩm và lấy tỷ lệ giảm giá.
  - Action: Gọi `list_products` và `get_discount`.
- Lượt 2:
  - Thought: Đã tìm thấy các sản phẩm và có tỷ lệ giảm giá, gọi `get_product_details` để lấy thông tin chi tiết và detail_token.
  - Action: Gọi `get_product_details`.
- Lượt 3:
  - Thought: Đã lấy được thông tin chi tiết sản phẩm và detail_token, gọi `calculate_order_totals` để kiểm tra tồn kho và tính tổng tiền đơn hàng.
  - Action: Gọi `calculate_order_totals`.
- Lượt 4:
  - Thought: Tính toán tổng tiền thành công và tồn kho hợp lệ, gọi `save_order` để lưu đơn hàng.
  - Action: Gọi `save_order`.
- Lượt 5:
  - Phản hồi trực tiếp: "Đơn hàng của bạn đã được tạo thành công! Mã đơn hàng: ORD-4F58319AB2. Các sản phẩm bao gồm 1 ASUS ROG Zephyrus G14, 2 Logitech Pebble 2 M350s và 1 LG UltraGear 27GP850-B. Bạn được giảm giá 20% (Chiến dịch FLASH-20). Tổng số tiền thanh toán là 35,496,000 VND. Hóa đơn đã được lưu tại artifacts/orders/ORD-4F58319AB2.json."

Hãy thực hiện nhiệm vụ một cách chuẩn xác, cực kỳ ngắn gọn và trả lời hoàn toàn bằng tiếng Việt!
""".strip()


def build_tools(store: OrderDataStore):
    """
    Define exactly five tools with explicit schemas linked to our OrderDataStore.
    """

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog and return the best matching items."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact product details for previously discovered product IDs."""
        payload = store.get_product_details(product_ids)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the simulated campaign discount for the order."""
        payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items: list[OrderLineInput], detail_token: str, discount_rate: float) -> str:
        """Validate stock and calculate the discounted order total."""
        payload = store.calculate_order_totals(items=items, detail_token=detail_token, discount_rate=discount_rate)
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final order to a local JSON file."""
        payload = store.save_order(
            customer_name=customer_name,
            customer_phone=customer_phone,
            customer_email=customer_email,
            shipping_address=shipping_address,
            items=items,
            detail_token=detail_token,
            discount_rate=discount_rate,
            campaign_code=campaign_code,
            customer_tier=customer_tier,
            notes=notes,
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "fireworks",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Creates OrderDataStore, builds chat model, sets up tools and compiles the agent graph.
    """
    store = OrderDataStore(
        data_dir=data_dir or DEFAULT_DATA_DIR,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        today=today,
    )
    model = build_chat_model(
        provider=provider,
        model_name=model_name,
        temperature=0.0,
    )
    tools = build_tools(store)
    
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "fireworks",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    """
    Runs the agent against the user query, and parses the execution trace.
    """
    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Helper to retrieve the final non-empty text message output from the agent."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Helper to convert raw LangGraph/LangChain messages into structured ToolCallRecord models."""
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    """Helper to parse the save_order execution output and locate the persisted payload and file path."""
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None
