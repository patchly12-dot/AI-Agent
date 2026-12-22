import json
from typing import Dict, Any

class BusinessTools:
    def __init__(self, rules_path: str = "business_rules.json"):
        with open(rules_path, "r", encoding="utf-8") as f:
            self.rules = json.load(f)

    def calculate_ad_profitability(self, ad_spend: float, revenue: float, cogs_percent: float) -> Dict[str, Any]:
        """เครื่องมือคำนวณ ROAS และกำไรสุทธิ พร้อมประเมินตามเกณฑ์กำไรขั้นต่ำของบริษัท"""
        if ad_spend <= 0:
            return {"status": "ERROR", "message": "งบโฆษณาต้องมากกว่า 0"}

        roas = round(revenue / ad_spend, 2)
        cogs = revenue * (cogs_percent / 100.0)
        net_profit = round(revenue - cogs - ad_spend, 2)
        actual_margin = round((net_profit / revenue) * 100, 2) if revenue > 0 else 0

        min_margin = self.rules["min_profit_margin_percent"]
        decision = "SCALE" if actual_margin >= min_margin else "OPTIMIZE_OR_STOP"

        return {
            "roas": roas,
            "net_profit": net_profit,
            "actual_margin_percent": actual_margin,
            "rule_min_margin": min_margin,
            "recommendation_code": decision
        }

    def validate_sales_offer(self, order_total: float, discount_percent: float, credit_days: int = 30) -> Dict[str, Any]:
        """เครื่องมือตรวจสอบข้อเสนอการขายว่าขัดต่อกฎบริษัทหรือไม่"""
        violations = []
        requires_human_approval = False

        # กฎข้อ 1: ตรวจสอบเพดานส่วนลด
        if discount_percent > self.rules["max_discount_percent"]:
            violations.append(
                f"ส่วนลด {discount_percent}% เกินเพดานที่กำหนด (สูงสุด {self.rules['max_discount_percent']}%)"
            )

        # กฎข้อ 2: ตรวจสอบเครดิตเทอม
        credit_rule = self.rules["credit_term_rules"]
        if credit_days > credit_rule["max_days"]:
            violations.append(f"เครดิตเทอม {credit_days} วัน เกินกำหนดสูงสุด ({credit_rule['max_days']} วัน)")
        elif credit_days > credit_rule["default_days"] and order_total < credit_rule["min_order_for_max_credit"]:
            violations.append(
                f"เครดิต {credit_days} วัน ต้องมียอดสั่งซื้อขั้นต่ำ {credit_rule['min_order_for_max_credit']:,} บาท"
            )

        # กฎข้อ 3: ตรวจสอบวงเงินที่ต้องขออนุมัติจากผู้จัดการ (Human-in-the-loop)
        final_price = order_total * (1 - discount_percent / 100.0)
        if final_price >= self.rules["require_approval_above_baht"]:
            requires_human_approval = True

        return {
            "is_valid": len(violations) == 0,
            "violations": violations,
            "final_price": round(final_price, 2),
            "requires_human_approval": requires_human_approval
        }
