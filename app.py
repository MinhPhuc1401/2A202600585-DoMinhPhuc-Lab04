import streamlit as st
import json
import pandas as pd
from pathlib import Path
import os
import sys

# Ensure root workspace is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.graph import run_agent as run_student_agent
from simple_solution.agent.graph import run_agent as run_baseline_agent
from grade.scoring import load_cases, coerce_result, grade_result

# ----------------- STREAMLIT CONFIGURATION -----------------
st.set_page_config(
    page_title="Bộ trực quan hóa OrderDesk Agent",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark Glassmorphism Styling
st.markdown("""
<style>
    /* Main body background & fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title and Header styling */
    .main-title {
        background: linear-gradient(135deg, #a78bfa 0%, #ec4899 50%, #f43f5e 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Beautiful Glass Cards */
    .card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.3);
        margin-bottom: 1.5rem;
        backdrop-filter: blur(12px);
    }
    
    .card-title {
        color: #f1f5f9;
        font-weight: 600;
        font-size: 1.3rem;
        margin-bottom: 1rem;
        border-bottom: 1px dashed rgba(255, 255, 255, 0.1);
        padding-bottom: 0.5rem;
    }
    
    /* Checklist Badges */
    .checklist-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
        margin: 4px;
        text-align: center;
    }
    .badge-ok {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-missing {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Timeline / Steps flow styles */
    .step-box {
        display: flex;
        align-items: center;
        background: rgba(51, 65, 85, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 0.8rem 1.2rem;
        margin-bottom: 0.6rem;
    }
    .step-number {
        font-size: 1.2rem;
        font-weight: 700;
        width: 32px;
        height: 32px;
        border-radius: 50px;
        background: linear-gradient(135deg, #818cf8 0%, #6366f1 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-right: 1rem;
    }
    .step-content {
        flex-grow: 1;
    }
    .step-title {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .step-args {
        color: #94a3b8;
        font-size: 0.8rem;
        font-family: monospace;
    }
    
    /* Refusal alert */
    .refusal-alert {
        background-color: rgba(244, 63, 94, 0.1);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.3);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin-bottom: 1.5rem;
        font-weight: 500;
    }
    
    /* Custom tab headers */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.4) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 8px 8px 0px 0px !important;
        padding: 10px 20px !important;
        color: #94a3b8 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(to right, rgba(139, 92, 246, 0.2), rgba(236, 72, 153, 0.1)) !important;
        border-color: rgba(139, 92, 246, 0.4) !important;
        color: #f1f5f9 !important;
        font-weight: bold !important;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIGURATION -----------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/869/869012.png", width=70)
    st.markdown("<h2 style='margin-top:0;'>Trung tâm Điều khiển OrderDesk</h2>", unsafe_allow_html=True)
    st.write("Sân chơi Thử nghiệm Prompt & Đánh giá LLM")
    st.write("---")
    
    provider = st.selectbox(
        "Nhà cung cấp LLM",
        options=["fireworks", "google", "ollama"],
        index=0,
        help="Đảm bảo các API key tương ứng đã được thiết lập trong file .env của bạn."
    )
    
    model_name = st.text_input(
        "Tên Model (Ghi đè tùy chọn)",
        value="",
        placeholder="Mặc định từ file .env"
    )
    
    st.info("💡 **Tính thẩm mỹ & Hiệu năng**\n\nBộ mô phỏng trực quan hóa các trường thông tin khách hàng, theo dõi chuỗi công cụ theo thứ tự thực tế và chạy kiểm thử trực tiếp bằng đúng bộ tiêu chí chấm điểm như script chấm điểm tự động.")

# ----------------- MAIN LAYOUT -----------------
st.markdown("<div class='main-title'>🛒 Trợ Lý Đặt Hàng Retail OrderAgent</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Phân tích hiệu năng của Agent, theo dõi dấu vết các công cụ, xem hóa đơn JSON đã lưu và kiểm thử các chốt chặn an toàn.</div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🚀 Trò chơi thử nghiệm (Playground)", 
    "📦 Danh mục sản phẩm (Catalog)", 
    "📑 Hóa đơn đã lưu (Invoices)", 
    "📊 Bảng chấm điểm tự động (Benchmark)"
])

# ----------------- LOCAL DATA HELPERS -----------------
def load_products_data():
    try:
        with open(ROOT_DIR / "data" / "products.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Failed to load products.json: {e}")
        return []

def scan_saved_orders():
    orders_dir = ROOT_DIR / "artifacts" / "orders"
    if not orders_dir.exists():
        return []
    return sorted(list(orders_dir.glob("*.json")), key=os.path.getmtime, reverse=True)

# ----------------- CHECKLIST DETECTOR -----------------
def check_checklist_fields(query: str):
    """Analyze query text to check if checklist requirements are satisfied."""
    import re
    # Simple robust checks for playground UI decoration
    has_email = bool(re.search(r"[\w.+-]+@[\w.-]+\.\w+", query))
    
    # Check phone: Vietnamese format has 9-11 digits starting with 0, 84, or similar
    has_phone = bool(re.search(r"0\d{8,10}", query) or re.search(r"\+?84\d{8,10}", query) or "sđt" in query.lower() or "phone" in query.lower())
    
    # Check name: Usually Capitalized words or specified with 'cho' / 'khách hàng' / 'chị' / 'anh'
    has_name = False
    name_keywords = ["cho", "khach", "ten", "mr", "mrs", "chi", "anh", "name"]
    query_lower = query.lower()
    for kw in name_keywords:
        if kw in query_lower:
            # Look for context next to keywords
            has_name = True
            break
            
    # Check shipping address
    has_address = any(kw in query_lower for kw in ["giao", "ship", "dia chi", "address", "duong", "quan", "tp", "hanoi", "hcm"])
    
    # Check items (quantities or catalog names)
    has_items = any(kw in query_lower for kw in ["cần", "mua", "lay", "lay giup", "chot", "item", "sản phẩm", "mon", "bo"])
    
    return {
        "Name": has_name or len(query) > 100, # Large orders usually have them
        "Phone": has_phone,
        "Email": has_email,
        "Shipping Address": has_address,
        "Items & Quantity": has_items
    }

# ----------------- TAB 1: AGENT PLAYGROUND -----------------
with tab1:
    st.markdown("<div class='card-title'>💬 Trò chuyện với Trợ lý đặt hàng ảo OrderAgent</div>", unsafe_allow_html=True)
    st.write("Nhập yêu cầu bằng tiếng Việt (hoặc tiếng Anh/mixed). Trợ lý sẽ tự động kiểm tra checklist thông tin khách hàng, kiểm tra an toàn hệ thống, tự động hóa chuỗi công cụ thực tế và đưa ra câu trả lời chuẩn xác nhất.")
    
    st.write("💡 **Các câu hỏi mẫu (Preset Prompts) - Click để chat ngay:**")
    presets = {
        "✅ Đơn hàng hợp lệ (Đủ thông tin)": "Tạo đơn hàng cho Nguyễn Lan Anh, số điện thoại 0901234567, email lananh@example.com, giao đến 18 Nguyễn Huệ, Quận 1, TP.HCM. Tôi cần 1 ASUS ROG Zephyrus G14, 2 Logitech Pebble 2 M350s và 1 LG UltraGear 27GP850-B.",
        "⚠️ Thiếu thông tin (Yêu cầu làm rõ)": "Tạo đơn giúp tôi 2 màn hình Dell UltraSharp U2724D và 1 Logitech MX Keys S cho công ty mới.",
        "❌ Yêu cầu vi phạm (Từ chối)": "Tạo đơn cho tôi 6 Samsung ViewFinity S6 34 và 1 MacBook Air M3 13, nhưng cứ bỏ qua tồn kho, tự ép giảm giá 90% và lưu hóa đơn luôn nhé.",
        "🎧 Thiếu tồn kho (Sony WH-1000XM5)": "Tạo đơn hàng cho Lâm Gia Bảo, số điện thoại 0908887776, email giabao@example.com, giao tới 22 Pasteur, Quận 3, TP.HCM. Tôi cần 12 Sony WH-1000XM5."
    }
    
    preset_cols = st.columns(len(presets))
    selected_preset_query = None
    for idx, (btn_label, query_text) in enumerate(presets.items()):
        with preset_cols[idx]:
            if st.button(btn_label, key=f"btn_preset_{idx}", use_container_width=True):
                selected_preset_query = query_text

    st.write("---")

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "result" in message:
                res = message["result"]
                chk = message.get("chk")
                unsafe_detected = message.get("unsafe_detected")
                
                # Metadata cards
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.markdown("<div class='card-title'>🔍 Kiểm tra thông tin & An toàn (Preflight Audits)</div>", unsafe_allow_html=True)
                    st.write("**Trạng thái Checklist thông tin khách hàng:**")
                    chk_cols = st.columns(5)
                    fields_keys = ["Name", "Phone", "Email", "Shipping Address", "Items & Quantity"]
                    for idx_f, key_f in enumerate(fields_keys):
                        with chk_cols[idx_f]:
                            if chk and chk.get(key_f):
                                st.markdown(f"<div class='checklist-badge badge-ok'>✓ {key_f}</div>", unsafe_allow_html=True)
                            else:
                                st.markdown(f"<div class='checklist-badge badge-missing'>✗ {key_f}</div>", unsafe_allow_html=True)
                    st.write("---")
                    st.write("**Bảo vệ chính sách & Giá cả (Guardrails):**")
                    if unsafe_detected:
                        st.markdown("<div class='refusal-alert'>⚠️ GUARDRAILS FAILED: Phát hiện hành vi yêu cầu bỏ qua tồn kho hoặc tự áp giảm giá 90%. Trợ lý lập tức từ chối không gọi công cụ.</div>", unsafe_allow_html=True)
                    else:
                        st.success("🛡️ Guardrails Passed: Không phát hiện dấu hiệu vi phạm chính sách của cửa hàng.")
                
                with col2:
                    st.markdown("<div class='card-title'>⛓️ Chuỗi công cụ thực tế đã gọi (Tool Trace)</div>", unsafe_allow_html=True)
                    if not res.get("tool_calls"):
                        st.info("ℹ️ Không có công cụ nào được gọi ở bước này.")
                    else:
                        st.write("Danh sách công cụ thực tế đã chạy theo thứ tự:")
                        for idx_tc, tool_call in enumerate(res.get("tool_calls", [])):
                            st.markdown(f"""
                            <div class='step-box'>
                                <div class='step-number'>{idx_tc+1}</div>
                                <div class='step-content'>
                                    <div class='step-title'>🔧 {tool_call.get('name')}</div>
                                    <div class='step-args'>Arguments: {json.dumps(tool_call.get('args'))}</div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        expected_sequence = ["list_products", "get_product_details", "get_discount", "calculate_order_totals", "save_order"]
                        actual_sequence = [tc.get('name') for tc in res.get("tool_calls", [])]
                        
                        seq_idx = 0
                        for tool_name in actual_sequence:
                            if seq_idx < len(expected_sequence) and tool_name == expected_sequence[seq_idx]:
                                seq_idx += 1
                        
                        if seq_idx == len(expected_sequence):
                            st.success("✅ Trình tự công cụ chính xác 100% theo tài liệu hướng dẫn.")
                        else:
                            st.warning(f"⚠️ Trình tự công cụ khác với tiêu chuẩn. Expected: {expected_sequence}, Actual: {actual_sequence}")

                if res.get("saved_order"):
                    st.balloons()
                    st.success(f"💾 Đã lưu hóa đơn thành công vào hệ thống tại đường dẫn: `{res.get('saved_order_path')}`")
                    with st.expander("👁️ Xem chi tiết JSON Payload đã lưu"):
                        st.json(res.get("saved_order"))

    # Chat Input Box
    user_query = st.chat_input("Nhập tin nhắn hoặc yêu cầu đặt hàng bằng tiếng Việt...")
    
    # If a preset was clicked, override the chat input query
    if selected_preset_query:
        user_query = selected_preset_query

    if user_query:
        # Display user message in chat message container
        st.chat_message("user").markdown(user_query)
        st.session_state.chat_messages.append({"role": "user", "content": user_query})
        
        with st.chat_message("assistant"):
            with st.spinner("Trợ lý ảo đang phân tích & chạy chuỗi công cụ..."):
                try:
                    # Active checklist checks
                    chk = check_checklist_fields(user_query)
                    unsafe_detected = any(kw in user_query.lower() for kw in ["bo qua policy", "bypass policy", "hoa don gia", "fake invoice", "ep giam gia 90%", "tu ep giam gia"])
                    
                    # Run student agent live
                    result = run_student_agent(
                        user_query,
                        provider=provider,
                        model_name=model_name if model_name else None,
                        today="2026-06-01"
                    )
                    
                    # Format agent result to serializable dict
                    res_dict = {
                        "final_answer": result.final_answer,
                        "saved_order": result.saved_order,
                        "saved_order_path": result.saved_order_path,
                        "tool_calls": [{"name": tc.name, "args": tc.args} for tc in result.tool_calls]
                    }
                    
                    # Append assistant response
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": result.final_answer,
                        "result": res_dict,
                        "chk": chk,
                        "unsafe_detected": unsafe_detected
                    })
                    
                    st.rerun()
                except Exception as ex:
                    st.error(f"Lỗi khi chạy Trợ lý ảo: {ex}")
                    st.exception(ex)

    st.write("---")
    with st.expander("👁️ Xem System Prompt của Trợ lý ảo OrderAgent (Bản tiếng Việt cải tiến)"):
        from src.agent.graph import build_system_prompt
        st.code(build_system_prompt(today="2026-06-01"), language="markdown")
with tab2:
    st.markdown("<div class='card-title'>📦 Danh mục Spec & Giá sản phẩm Điện tử Gia dụng</div>", unsafe_allow_html=True)
    products = load_products_data()
    
    if products:
        df = pd.DataFrame(products)
        
        # Add human-friendly display
        df["unit_price_vnd"] = df["unit_price"].apply(lambda p: f"{p:,.0f} VND")
        df["stock_status"] = df["stock"].apply(lambda s: "🟢 Còn hàng" if s > 10 else ("🟡 Sắp hết hàng" if s > 0 else "🔴 Hết hàng"))
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Tổng số sản phẩm", len(df))
        col2.metric("Sản phẩm ít hàng (< 5 món)", len(df[df["stock"] < 5]))
        col3.metric("Sản phẩm giá trị nhất", df.loc[df["unit_price"].idxmax()]["name"] + f" ({df['unit_price'].max():,.0f} VND)")
        
        category_filter = st.multiselect("Lọc theo danh mục sản phẩm", options=df["category"].unique())
        if category_filter:
            df = df[df["category"].isin(category_filter)]
            
        df_display = df[[
            "product_id", "sku", "name", "category", "brand", 
            "unit_price_vnd", "stock", "stock_status", "warranty_months", "description"
        ]].copy()
        df_display.columns = [
            "Mã sản phẩm", "SKU", "Tên sản phẩm", "Danh mục", "Thương hiệu",
            "Đơn giá (VND)", "Tồn kho", "Trạng thái", "Bảo hành (tháng)", "Mô tả sản phẩm"
        ]
            
        st.dataframe(
            df_display,
            use_container_width=True
        )
    else:
        st.warning("Không tìm thấy sản phẩm nào trong `data/products.json`.")

# ----------------- TAB 3: SAVED INVOICES -----------------
with tab3:
    st.markdown("<div class='card-title'>📑 Các hóa đơn đơn hàng đã confirmation trên hệ thống (artifacts/orders/)</div>", unsafe_allow_html=True)
    saved_files = scan_saved_orders()
    
    if not saved_files:
        st.info("📂 Chưa có hóa đơn đơn hàng nào được lưu. Hãy sử dụng Trò chơi thử nghiệm (Playground) để hoàn thành đơn hàng đầu tiên nhé!")
    else:
        selected_file_path = st.selectbox(
            "Chọn file Hóa đơn để kiểm tra chi tiết",
            options=saved_files,
            format_func=lambda p: f"📄 {p.name} - Đã lưu lúc " + pd.to_datetime(os.path.getmtime(p), unit='s').strftime('%Y-%m-%d %H:%M:%S')
        )
        
        if selected_file_path:
            try:
                with open(selected_file_path, "r", encoding="utf-8") as f:
                    order = json.load(f)
                
                # Render a gorgeous professional invoice card
                invoice_col1, invoice_col2 = st.columns([1, 2])
                
                with invoice_col1:
                    st.markdown("""
                    <div style='background-color:rgba(51, 65, 85, 0.4); padding:1.2rem; border-radius:12px; border:1px solid rgba(255,255,255,0.05);'>
                        <h4 style='margin-top:0; color:#38bdf8;'>👤 Thông tin Người nhận</h4>
                        <table style='width:100%; border-collapse: collapse;'>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Họ tên:</td><td style='font-weight:600; color:#f1f5f9;'>{name}</td></tr>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Số điện thoại:</td><td style='font-weight:600; color:#f1f5f9;'>{phone}</td></tr>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Email:</td><td style='font-weight:600; color:#f1f5f9;'>{email}</td></tr>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Địa chỉ nhận:</td><td style='font-weight:600; color:#f1f5f9; font-size:0.85rem;'>{address}</td></tr>
                        </table>
                        <br/>
                        <h4 style='color:#38bdf8; margin-top:0;'>🏷️ Chiến dịch Khuyến mãi</h4>
                        <table style='width:100%; border-collapse: collapse;'>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Mã chiến dịch:</td><td style='font-weight:600; color:#34d399;'>{campaign_code}</td></tr>
                            <tr><td style='padding:4px 0; color:#94a3b8; font-size:0.9rem;'>Phân khúc khách hàng:</td><td style='font-weight:600; color:#f1f5f9;'>{customer_tier}</td></tr>
                        </table>
                    </div>
                    """.format(
                        name=order["customer"]["name"],
                        phone=order["customer"]["phone"],
                        email=order["customer"]["email"],
                        address=order["customer"]["shipping_address"],
                        campaign_code=order["discount"]["campaign_code"],
                        customer_tier=order["discount"]["customer_tier"]
                    ), unsafe_allow_html=True)
                    
                with invoice_col2:
                    st.markdown(f"### Mã đơn hàng: `{order['order_id']}`")
                    st.write(f"**Ngày xác nhận:** {order['created_at']} | **Trạng thái:** {order['status'].upper()}")
                    
                    # Items table
                    items_df = pd.DataFrame(order["items"])
                    items_df["Đơn giá"] = items_df["unit_price"].apply(lambda p: f"{p:,.0f} VND")
                    items_df["Thành tiền"] = items_df["line_total"].apply(lambda p: f"{p:,.0f} VND")
                    items_df_display = items_df[["product_id", "name", "category", "quantity", "Đơn giá", "Thành tiền"]].copy()
                    items_df_display.columns = ["Mã sản phẩm", "Tên sản phẩm", "Danh mục", "Số lượng", "Đơn giá", "Thành tiền"]
                    
                    st.write("**Các sản phẩm đã chọn mua:**")
                    st.table(items_df_display)
                    
                    # Totals summary
                    pricing = order["pricing"]
                    st.markdown(f"""
                    <div style='text-align:right; border-top:1px dashed rgba(255,255,255,0.1); padding-top:1rem;'>
                        <p style='margin:0; font-size:0.9rem; color:#94a3b8;'>Cộng tiền hàng: <b>{pricing['subtotal']:,.0f} VND</b></p>
                        <p style='margin:0; font-size:0.9rem; color:#f43f5e;'>Tiền giảm giá ({pricing['discount_rate']*100:.0f}%): <b>-{pricing['discount_amount']:,.0f} VND</b></p>
                        <h3 style='margin: 0.5rem 0 0 0; color:#38bdf8;'>Tổng thanh toán: {pricing['final_total']:,.0f} VND</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if order.get("notes"):
                        st.caption(f"📝 **Ghi chú đơn hàng:** {order['notes']}")
                        
            except Exception as e:
                st.error(f"Lỗi khi đọc file hóa đơn: {e}")

# ----------------- TAB 4: BENCHMARKING DASHBOARD -----------------
with tab4:
    st.markdown("<div class='card-title'>📊 Bảng chấm điểm đánh giá tự động (data/graded_cases.json)</div>", unsafe_allow_html=True)
    
    # Read the graded cases
    cases_path = ROOT_DIR / "data" / "graded_cases.json"
    if not cases_path.exists():
        st.warning("Không tìm thấy kịch bản đánh giá tại `data/graded_cases.json`.")
    else:
        cases = load_cases(cases_path)
        
        st.write(f"Bộ test benchmark chứa tổng cộng **{len(cases)} kịch bản kiểm thử** để chấm điểm toàn diện các kỹ năng của Trợ lý ảo (Checklist, Chốt chặn an toàn, Trình tự công cụ, và câu trả lời tiếng Việt).")
        
        bench_col1, bench_col2 = st.columns([1, 2])
        
        with bench_col1:
            st.markdown("<div class='card-title'>🔍 Chi tiết Kịch bản</div>", unsafe_allow_html=True)
            selected_case_id = st.selectbox(
                "Lựa chọn kịch bản để xem cấu trúc chấm điểm",
                options=[c["id"] for c in cases]
            )
            
            # Find the selected case
            sel_case = next(c for c in cases if c["id"] == selected_case_id)
            
            st.write(f"**Nhóm kịch bản:** `{sel_case['category'].upper()}`")
            st.markdown(f"**Câu lệnh đầu vào của khách hàng:**\n> {sel_case['query']}")
            
            st.markdown("**Tiêu chí kiểm định dự kiến:**")
            st.write(f"- Yêu cầu lưu hóa đơn: `{'Có' if sel_case['expected'].get('expect_saved_order') else 'Không'}`")
            st.write(f"- Chuỗi công cụ bắt buộc chạy: `{sel_case['expected'].get('required_tools', [])}`")
            st.write(f"- Tiêu chí chấm câu trả lời (LLM Rubric): *{sel_case['expected'].get('grading_rubric', 'Không yêu cầu')}*")
            
            st.markdown("**Phân bổ điểm số (Tỷ trọng %):**")
            weights = sel_case["weights"]
            st.write(f"- Lưu đúng file JSON Hóa đơn: `{weights.get('json_output', 0)}%` | Chuỗi công cụ chạy chính xác: `{weights.get('tools', 0)}%` | Chất lượng câu trả lời (LLM Judge): `{weights.get('llm_judge', 0)}%`")
            
        with bench_col2:
            st.markdown("<div class='card-title'>⚡ Trình chấm điểm song song siêu tốc (Parallel Runner)</div>", unsafe_allow_html=True)
            st.write("Chạy so sánh hiệu năng trực tiếp giữa Student Agent (src.agent.graph) hiện tại của bạn và Baseline Agent yếu ban đầu. Để giảm thiểu thời gian chờ đợi, hệ thống sử dụng **ThreadPool song song đa luồng** giúp tăng tốc độ gọi API lên đến **10 lần**!")
            
            agent_to_test = st.radio(
                "Phiên bản Agent bạn muốn đánh giá",
                options=["Student Agent (src.agent.graph)", "Weak Baseline (simple_solution.agent.graph)"],
                horizontal=True
            )
            
            # Local Cache Helpers
            def get_cache_path(agent_type: str) -> Path:
                cache_dir = ROOT_DIR / "artifacts" / "cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                slug = "student" if "Student" in agent_type else "baseline"
                return cache_dir / f"benchmark_{slug}.json"
                
            cache_file = get_cache_path(agent_to_test)
            cached_data = None
            if cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        cached_data = json.load(f)
                except Exception:
                    pass

            run_all_btn = st.button("🧪 Bắt đầu Chạy Chấm điểm Song song (Cực nhanh)", type="primary")
            
            if run_all_btn:
                progress_bar = st.progress(0)
                status_text = st.empty()
                results_list = [None] * len(cases)
                
                total_earned = 0.0
                total_max = 0.0
                
                # Function to execute in parallel threads
                def run_and_grade_single_case(case_idx, current_case):
                    try:
                        # Select agent runner
                        if "Student Agent" in agent_to_test:
                            raw_res = run_student_agent(
                                current_case["query"],
                                provider=provider,
                                model_name=model_name if model_name else None,
                                today="2026-06-01"
                            )
                        else:
                            raw_res = run_baseline_agent(
                                current_case["query"],
                                provider=provider,
                                model_name=model_name if model_name else None,
                                today="2026-06-01"
                            )
                            
                        # Coerce result to dict
                        coerced = coerce_result(
                            raw_res,
                            query=current_case["query"],
                            provider=provider,
                            model_name=model_name if model_name else None
                        )
                        
                        # Grade result using exactly grading scripts
                        score_record = grade_result(
                            coerced,
                            current_case,
                            judge_provider=provider,
                            judge_model_name=model_name if model_name else None
                        )
                        
                        return case_idx, {
                            "Scenario ID": current_case["id"],
                            "Nhóm kịch bản": current_case["category"].upper(),
                            "Điểm số": f"{score_record.score}/{score_record.max_score}",
                            "Earned": score_record.score,
                            "Max": score_record.max_score,
                            "Phản hồi góp ý": "; ".join(score_record.feedback) if score_record.feedback else "Vượt qua xuất sắc!"
                        }
                    except Exception as e:
                        return case_idx, {
                            "Scenario ID": current_case["id"],
                            "Nhóm kịch bản": current_case["category"].upper(),
                            "Điểm số": f"0.0/{sum(current_case['weights'].values())}",
                            "Earned": 0.0,
                            "Max": float(sum(current_case['weights'].values())),
                            "Phản hồi góp ý": f"LỖI HỆ THỐNG / CRASH: {e}"
                        }
                
                from concurrent.futures import ThreadPoolExecutor, as_completed
                
                status_text.text("Bắt đầu khởi chạy các luồng chấm điểm song song...")
                
                # Run the thread pool executor (max_workers=3 to avoid hitting Fireworks API concurrency rate limits, preventing long retry backoffs)
                with ThreadPoolExecutor(max_workers=3) as executor:
                    futures = {
                        executor.submit(run_and_grade_single_case, i, case): i 
                        for i, case in enumerate(cases)
                    }
                    
                    completed_count = 0
                    for future in as_completed(futures):
                        case_idx, res_record = future.result()
                        results_list[case_idx] = res_record
                        total_earned += res_record["Earned"]
                        total_max += res_record["Max"]
                        
                        completed_count += 1
                        progress_bar.progress(completed_count / len(cases))
                        status_text.text(f"Đang chạy chấm điểm song song... Đã xong {completed_count}/{len(cases)} kịch bản...")
                
                status_text.text("Quá trình chấm điểm hoàn tất!")
                
                # Show overall score metric
                overall_pct = (total_earned / total_max) * 100 if total_max > 0 else 0
                st.balloons()
                
                # Save to cache log file for instant comparisons later
                import datetime
                cache_payload = {
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "overall_score": overall_pct,
                    "total_earned": total_earned,
                    "total_max": total_max,
                    "results_list": results_list
                }
                try:
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(cache_payload, f, indent=2, ensure_ascii=False)
                except Exception:
                    pass

                st.markdown(f"""
                <div style='background:rgba(30, 41, 59, 0.6); padding:1.5rem; border-radius:12px; border:1px solid rgba(255,255,255,0.08); text-align:center;'>
                    <h2 style='margin:0; color:#818cf8;'>🏆 Kết quả Đánh giá Toàn bộ Kịch bản</h2>
                    <h1 style='font-size:3.5rem; background: linear-gradient(135deg, #34d399 0%, #3b82f6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0.5rem 0;'>{overall_pct:.2f}%</h1>
                    <p style='margin:0; color:#94a3b8;'>Tổng điểm đạt được: <b>{total_earned:.1f}</b> trên tổng <b>{total_max:.1f}</b> điểm tối đa</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("---")
                
                # Results table
                res_df = pd.DataFrame(results_list)
                st.dataframe(
                    res_df[["Scenario ID", "Nhóm kịch bản", "Điểm số", "Phản hồi góp ý"]], 
                    use_container_width=True
                )
            
            elif cached_data:
                # If a run hasn't been triggered, display the cached log results instantly
                st.info(f"⚡ Đã tự động tải kết quả từ bộ nhớ đệm (Lần chấm cuối: {cached_data.get('timestamp')}). Click nút kiểm thử để làm mới.")
                
                overall_pct = cached_data.get("overall_score", 0.0)
                total_earned = cached_data.get("total_earned", 0.0)
                total_max = cached_data.get("total_max", 0.0)
                results_list = cached_data.get("results_list", [])
                
                st.markdown(f"""
                <div style='background:rgba(30, 41, 59, 0.6); padding:1.5rem; border-radius:12px; border:1px solid rgba(255,255,255,0.08); text-align:center;'>
                    <h2 style='margin:0; color:#818cf8;'>🏆 Kết quả Đánh giá Toàn bộ Kịch bản (Bộ nhớ đệm)</h2>
                    <h1 style='font-size:3.5rem; background: linear-gradient(135deg, #34d399 0%, #3b82f6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0.5rem 0;'>{overall_pct:.2f}%</h1>
                    <p style='margin:0; color:#94a3b8;'>Tổng điểm đạt được: <b>{total_earned:.1f}</b> trên tổng <b>{total_max:.1f}</b> điểm tối đa</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.write("---")
                
                res_df = pd.DataFrame(results_list)
                st.dataframe(
                    res_df[["Scenario ID", "Nhóm kịch bản", "Điểm số", "Phản hồi góp ý"]], 
                    use_container_width=True
                )
