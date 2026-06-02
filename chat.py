import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure root workspace is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Load environment variables
load_dotenv()

from src.agent.graph import run_agent

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    clear_screen()
    print("=" * 60)
    print("        🛒 TRỢ LÝ ĐẶT HÀNG ĐIỆN TỬ TỰ ĐỘNG (OrderAgent) 🛒        ")
    print("=" * 60)
    print("  Chào mừng bạn đến với hệ thống đặt hàng thông minh!")
    print("  Ngôn ngữ giao tiếp: TIẾNG VIỆT 🇻🇳")
    print(f"  Model đang sử dụng: {os.getenv('LLM_MODEL', 'accounts/fireworks/models/deepseek-v4-pro')}")
    print("  Gõ 'exit' hoặc 'thoát' để đóng chương trình.")
    print("=" * 60)
    print()

    while True:
        try:
            query = input("\n📝 Nhập yêu cầu đặt hàng của bạn:\n> ").strip()
            
            if not query:
                continue
                
            if query.lower() in ["exit", "quit", "thoat", "t"]:
                print("\n👋 Cảm ơn bạn đã sử dụng dịch vụ! Hẹn gặp lại.")
                break
                
            print("\n🔄 Đang xử lý yêu cầu đặt hàng của bạn...")
            print("   (Hệ thống đang chạy quy trình suy nghĩ và gọi các công cụ thực tế...)\n")
            
            # Execute the agent
            result = run_agent(
                query,
                provider="fireworks",
                today="2026-06-01"
            )
            
            print("-" * 50)
            print("📋 TRACE CỦA HỆ THỐNG:")
            
            # Print sequence of tools executed
            if not result.tool_calls:
                print("   ℹ️ Không có công cụ nào được gọi (Bị chặn bởi Checklist/Guardrails).")
            else:
                print("   🛠️ Các bước xử lý đã thực hiện:")
                for idx, tool_call in enumerate(result.tool_calls):
                    print(f"     {idx + 1}. [{tool_call.name}] -> Arguments: {tool_call.args}")
                    
            print("-" * 50)
            print("💬 CÂU TRẢ LỜI CỦA TRỢ LÝ:")
            print(result.final_answer)
            
            # Print invoice save details if successful
            if result.saved_order:
                print("\n💾 HÓA ĐƠN ĐÃ LƯU THÀNH CÔNG:")
                print(f"   • Mã đơn hàng: {result.saved_order.get('order_id')}")
                print(f"   • Đường dẫn file: {result.saved_order_path}")
                print(f"   • Tổng tiền thanh toán: {result.saved_order.get('pricing', {}).get('final_total', 0):,} VND")
            
            print("=" * 60)
            
        except KeyboardInterrupt:
            print("\n👋 Đã dừng chương trình bằng tổ hợp phím ngắt. Tạm biệt!")
            break
        except Exception as e:
            print(f"\n❌ Đã xảy ra lỗi trong quá trình xử lý: {e}")
            print("=" * 60)

if __name__ == "__main__":
    main()
