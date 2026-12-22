import re
import json
import ast
from tools import BusinessTools

class AgentExecutor:
    def __init__(self, rules_path: str = "business_rules.json"):
        self.tools = BusinessTools(rules_path)
        # ลงทะเบียนเครื่องมือที่อนุญาตให้ AI เรียกใช้ได้เท่านั้น (Security Whitelist)
        self.available_tools = {
            "calculate_ad_profitability": self.tools.calculate_ad_profitability,
            "validate_sales_offer": self.tools.validate_sales_offer
        }

    def parse_and_execute(self, model_output: str) -> str:
        """
        ดักจับรูปแบบ <call_tool: function_name(arg1=val1, arg2=val2)> จากข้อความของ AI
        """
        pattern = r"<call_tool:\s*([a-zA-Z0-9_]+)\((.*?)\)>"
        match = re.search(pattern, model_output)

        if not match:
            return None  # โมเดลตอบเป็นข้อความปกติ ไม่มีการเรียกใช้เครื่องมือ

        func_name = match.group(1)
        args_str = match.group(2)

        if func_name not in self.available_tools:
            return json.dumps({"error": f"ไม่อนุญาตให้เรียกใช้เครื่องมือ '{func_name}'"}, ensure_ascii=False)

        try:
            # แปลงข้อความพารามิเตอร์ให้เป็น Dictionary อย่างปลอดภัยด้วย ast.literal_eval
            kwargs = {}
            if args_str.strip():
                for pair in args_str.split(","):
                    key, val = pair.split("=", 1)
                    kwargs[key.strip()] = ast.literal_eval(val.strip())

            # รันฟังก์ชันจริงพร้อมตรวจสอบกฎธุรกิจ
            result = self.available_tools[func_name](**kwargs)
            return json.dumps(result, ensure_ascii=False)

        except Exception as e:
            return json.dumps({"error": f"รูปแบบพารามิเตอร์ไม่ถูกต้อง: {str(e)}"}, ensure_ascii=False)

# --- ตัวอย่างการจำลองการทำงาน (Simulation) ---
if __name__ == "__main__":
    executor = AgentExecutor()

    # สมมติว่าโมเดล PyTorch ของคุณสร้างข้อความนี้เมื่อลูกค้าขอส่วนลด 20% และเครดิต 60 วัน
    ai_raw_output = "<call_tool: validate_sales_offer(order_total=80000, discount_percent=20, credit_days=60)>"
    
    tool_result = executor.parse_and_execute(ai_raw_output)
    print("AI สั่งเรียกเครื่องมือ:", ai_raw_output)
    print("ผลลัพธ์จากระบบกฎธุรกิจ:", tool_result)
