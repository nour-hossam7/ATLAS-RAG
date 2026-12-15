"""Canonical deterministic records, policy text, and evaluation ground truth."""

from __future__ import annotations

import hashlib
import json
import random
from calendar import monthrange
from datetime import date, timedelta
from typing import Any

from atlas_rag.datasets import DATASET_NAME, GENERATOR_VERSION

DATASET_VERSION = "1.0.0"
RANDOM_SEED = 20261215
POLICY_EFFECTIVE_DATE = "2026-01-01"

PRODUCT_CATALOG = [
    ("Wireless Headphones", "سماعات لاسلكية", "CAT-0001", "SUP-0001", 2450),
    ("Bluetooth Speaker", "مكبر صوت بلوتوث", "CAT-0001", "SUP-0002", 1790),
    ("Smart Kettle", "غلاية ذكية", "CAT-0002", "SUP-0003", 1325),
    ("Air Purifier", "منقي هواء", "CAT-0002", "SUP-0004", 3890),
    ("Laptop Stand", "حامل حاسوب محمول", "CAT-0003", "SUP-0003", 890),
    ("Mechanical Keyboard", "لوحة مفاتيح ميكانيكية", "CAT-0003", "SUP-0002", 2150),
    ("Digital Scale", "ميزان رقمي", "CAT-0004", "SUP-0004", 760),
    ("Massage Cushion", "وسادة تدليك", "CAT-0004", "SUP-0001", 2990),
]

CUSTOMER_NAMES = [
    ("Mariam Hassan", "مريم حسن"),
    ("Omar Nabil", "عمر نبيل"),
    ("Salma Adel", "سلمى عادل"),
    ("Youssef Karim", "يوسف كريم"),
    ("Nour Samir", "نور سمير"),
    ("Lina Mostafa", "لينا مصطفى"),
    ("Adam Tarek", "آدم طارق"),
    ("Farah Mahmoud", "فرح محمود"),
    ("Ziad Hany", "زياد هاني"),
    ("Hana Sherif", "هنا شريف"),
    ("Khaled Fathy", "خالد فتحي"),
    ("Nada Wael", "ندى وائل"),
]

CITIES = [
    ("Cairo", "القاهرة"),
    ("Giza", "الجيزة"),
    ("Alexandria", "الإسكندرية"),
    ("Mansoura", "المنصورة"),
    ("Luxor", "الأقصر"),
]


def _business_records(seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    categories = [
        {"category_id": "CAT-0001", "name_en": "Audio", "name_ar": "الصوتيات"},
        {"category_id": "CAT-0002", "name_en": "Home", "name_ar": "المنزل"},
        {"category_id": "CAT-0003", "name_en": "Computing", "name_ar": "الحوسبة"},
        {"category_id": "CAT-0004", "name_en": "Wellness", "name_ar": "العناية بالصحة"},
    ]
    suppliers = [
        {
            "supplier_id": "SUP-0001",
            "name_en": "Cairo Electronics Co.",
            "name_ar": "شركة القاهرة للإلكترونيات",
            "city_en": "Cairo",
            "city_ar": "القاهرة",
            "payment_terms_days": 30,
            "minimum_fill_rate_pct": 95,
            "damage_notice_hours": 48,
        },
        {
            "supplier_id": "SUP-0002",
            "name_en": "Delta Digital Supply",
            "name_ar": "دلتا للتوريدات الرقمية",
            "city_en": "Mansoura",
            "city_ar": "المنصورة",
            "payment_terms_days": 45,
            "minimum_fill_rate_pct": 92,
            "damage_notice_hours": 48,
        },
        {
            "supplier_id": "SUP-0003",
            "name_en": "Nile Home Goods",
            "name_ar": "النيل للمنتجات المنزلية",
            "city_en": "Giza",
            "city_ar": "الجيزة",
            "payment_terms_days": 30,
            "minimum_fill_rate_pct": 96,
            "damage_notice_hours": 24,
        },
        {
            "supplier_id": "SUP-0004",
            "name_en": "Alex Wellness Trading",
            "name_ar": "الإسكندرية لتجارة منتجات العناية",
            "city_en": "Alexandria",
            "city_ar": "الإسكندرية",
            "payment_terms_days": 15,
            "minimum_fill_rate_pct": 90,
            "damage_notice_hours": 72,
        },
    ]
    products = []
    for index, (name_en, name_ar, category_id, supplier_id, base_price) in enumerate(PRODUCT_CATALOG, 1):
        products.append(
            {
                "product_id": f"PROD-{index:04d}",
                "sku": f"SKU-{index:05d}",
                "name_en": name_en,
                "name_ar": name_ar,
                "category_id": category_id,
                "supplier_id": supplier_id,
                "unit_price_egp": base_price + rng.randrange(0, 6) * 10,
                "currency": "EGP",
                "active": True,
            }
        )

    customers = []
    for index, (name_en, name_ar) in enumerate(CUSTOMER_NAMES, 1):
        city_en, city_ar = CITIES[(index - 1) % len(CITIES)]
        customers.append(
            {
                "customer_id": f"CUST-{index:04d}",
                "name_en": name_en,
                "name_ar": name_ar,
                "city_en": city_en,
                "city_ar": city_ar,
            }
        )

    orders: list[dict[str, Any]] = []
    order_items: list[dict[str, Any]] = []
    for number in range(24):
        order_id = f"ORD-{number + 1:04d}"
        month = number // 8 + 1
        day = 2 + (number * 3) % 26
        placed_on = date(2026, month, min(day, monthrange(2026, month)[1]))
        customer = customers[rng.randrange(len(customers))]
        product_positions = [number % len(products)]
        if rng.random() < 0.5:
            extra = (number + rng.randrange(1, len(products))) % len(products)
            if extra not in product_positions:
                product_positions.append(extra)
        gross_total = sum(products[pos]["unit_price_egp"] * (1 + ((number + pos) % 2)) for pos in product_positions)
        coupon_code = "SPRING10" if number % 4 == 0 and gross_total >= 1000 else None
        order_discount = min(gross_total // 10, 300) if coupon_code else 0
        allocations: list[int] = []
        allocated_so_far = 0
        for position, product_position in enumerate(product_positions):
            product = products[product_position]
            quantity = 1 + ((number + product_position) % 2)
            line_total = product["unit_price_egp"] * quantity
            if position == len(product_positions) - 1:
                discount = order_discount - allocated_so_far
            else:
                discount = order_discount * line_total // gross_total
                allocated_so_far += discount
            item_id = f"OI-{order_id}-{position + 1:02d}"
            allocations.append(discount)
            order_items.append(
                {
                    "order_item_id": item_id,
                    "order_id": order_id,
                    "product_id": product["product_id"],
                    "line_number": position + 1,
                    "quantity": quantity,
                    "unit_price_egp": product["unit_price_egp"],
                    "line_total_egp": line_total,
                    "discount_egp": discount,
                    "currency": "EGP",
                }
            )
        city_en = customer["city_en"]
        delivery_days = rng.randint(2, 4) if city_en in {"Cairo", "Giza"} else rng.randint(4, 7)
        orders.append(
            {
                "order_id": order_id,
                "customer_id": customer["customer_id"],
                "placed_on": placed_on.isoformat(),
                "delivered_on": (placed_on + timedelta(days=delivery_days)).isoformat(),
                "delivery_days": delivery_days,
                "shipping_city_en": city_en,
                "shipping_city_ar": customer["city_ar"],
                "status": "delivered",
                "coupon_code": coupon_code,
                "discount_egp": order_discount,
                "order_total_egp": gross_total - order_discount,
                "currency": "EGP",
            }
        )

    # Select returned lines only from undiscounted orders so refunds reconcile exactly.
    no_coupon_items = [
        item for item in order_items
        if next(order for order in orders if order["order_id"] == item["order_id"])["coupon_code"] is None
    ]
    returns: list[dict[str, Any]] = []
    for index, item in enumerate(no_coupon_items[:4], 1):
        order = next(order for order in orders if order["order_id"] == item["order_id"])
        reason_en, reason_ar = [
            ("Changed mind", "تغيير الرأي"),
            ("Damaged on arrival", "وصل تالفاً"),
            ("Wrong item", "المنتج غير الصحيح"),
            ("No longer needed", "لم تعد هناك حاجة إليه"),
        ][index - 1]
        returns.append(
            {
                "return_id": f"RET-{index:04d}",
                "order_id": item["order_id"],
                "order_item_id": item["order_item_id"],
                "product_id": item["product_id"],
                "quantity": item["quantity"],
                "requested_on": (date.fromisoformat(order["delivered_on"]) + timedelta(days=index + 2)).isoformat(),
                "status": "refunded",
                "reason_en": reason_en,
                "reason_ar": reason_ar,
                "refund_amount_egp": item["line_total_egp"],
                "currency": "EGP",
            }
        )

    refund_by_order: dict[str, int] = {}
    for item in returns:
        refund_by_order[item["order_id"]] = refund_by_order.get(item["order_id"], 0) + item["refund_amount_egp"]
    payments = []
    for index, order in enumerate(orders, 1):
        refunded = refund_by_order.get(order["order_id"], 0)
        payments.append(
            {
                "payment_id": f"PAY-{index:04d}",
                "order_id": order["order_id"],
                "payment_method": ("card", "wallet", "cash_on_delivery")[index % 3],
                "status": "partially_refunded" if 0 < refunded < order["order_total_egp"] else "refunded" if refunded else "captured",
                "amount_egp": order["order_total_egp"],
                "refunded_amount_egp": refunded,
                "currency": "EGP",
            }
        )

    inventory = []
    for index, product in enumerate(products, 1):
        on_hand = 18 + rng.randrange(0, 28)
        reserved = rng.randrange(0, min(5, on_hand) + 1)
        inventory.append(
            {
                "product_id": product["product_id"],
                "as_of_date": "2026-03-31",
                "on_hand_units": on_hand,
                "reserved_units": reserved,
                "available_units": on_hand - reserved,
            }
        )

    product_by_id = {item["product_id"]: item for item in products}
    order_by_id = {item["order_id"]: item for item in orders}
    sales_map: dict[tuple[str, str], dict[str, int]] = {}
    for item in order_items:
        month = order_by_id[item["order_id"]]["placed_on"][:7]
        aggregate = sales_map.setdefault((item["product_id"], month), {"units_sold": 0, "gross_sales_egp": 0, "discounts_egp": 0})
        aggregate["units_sold"] += item["quantity"]
        aggregate["gross_sales_egp"] += item["line_total_egp"]
        aggregate["discounts_egp"] += item["discount_egp"]
    sales = []
    monthly_targets = []
    for product in products:
        for month in ("2026-01", "2026-02", "2026-03"):
            aggregate = sales_map.get((product["product_id"], month), {"units_sold": 0, "gross_sales_egp": 0, "discounts_egp": 0})
            net_sales = aggregate["gross_sales_egp"] - aggregate["discounts_egp"]
            sales.append(
                {
                    "product_id": product["product_id"],
                    "month": f"{month}-01",
                    "units_sold": aggregate["units_sold"],
                    "gross_sales_egp": aggregate["gross_sales_egp"],
                    "discounts_egp": aggregate["discounts_egp"],
                    "net_sales_egp": net_sales,
                    "currency": "EGP",
                }
            )
            target_units = aggregate["units_sold"] + 4 + rng.randrange(0, 5)
            monthly_targets.append(
                {
                    "product_id": product["product_id"],
                    "month": f"{month}-01",
                    "target_units": target_units,
                    "target_revenue_egp": target_units * product["unit_price_egp"],
                    "currency": "EGP",
                }
            )

    return {
        "categories": categories,
        "suppliers": suppliers,
        "products": products,
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "payments": payments,
        "returns": returns,
        "inventory": inventory,
        "sales": sales,
        "monthly_targets": monthly_targets,
    }


def _policy_documents(records: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    supplier = records["suppliers"][0]
    current = {
        "shipping": {
            "policy_id": "POL-SHIPPING",
            "title_en": "Shipping and Delivery Policy",
            "title_ar": "سياسة الشحن والتوصيل",
            "sections": [
                ("S1", "Delivery windows", "Orders to Cairo and Giza arrive in 2 to 4 business days. Other listed Egyptian cities arrive in 4 to 7 business days."),
                ("S2", "Delivery fees", "Standard delivery is free for orders of EGP 2,000 or more. Express delivery costs EGP 120 and is available only in Cairo and Giza."),
                ("S3", "Address exceptions", "An incomplete or incorrect delivery address pauses the delivery estimate until the customer confirms a corrected address."),
            ],
            "sections_ar": [
                ("S1", "مدد التوصيل", "تصل الطلبات إلى القاهرة والجيزة خلال يومين إلى أربعة أيام عمل. وتصل الطلبات إلى المدن المصرية الأخرى المذكورة خلال أربعة إلى سبعة أيام عمل."),
                ("S2", "رسوم التوصيل", "التوصيل العادي مجاني للطلبات التي تبلغ قيمتها ٢٠٠٠ جنيه مصري أو أكثر. وتبلغ رسوم التوصيل السريع ١٢٠ جنيهاً، وهو متاح في القاهرة والجيزة فقط."),
                ("S3", "استثناءات العنوان", "يؤدي العنوان غير المكتمل أو غير الصحيح إلى إيقاف مدة التوصيل المقدرة حتى يؤكد العميل العنوان المصحح."),
            ],
        },
        "returns": {
            "policy_id": "POL-RETURNS",
            "title_en": "Returns Policy",
            "title_ar": "سياسة الإرجاع",
            "sections": [
                ("S1", "Eligibility window", "A customer may request a return within 14 calendar days after delivery. Items must be unused and in their original sealed packaging."),
                ("S2", "Exceptions", "Final-sale and personalized items cannot be returned. A wrong or damaged item must be reported within 48 hours of delivery."),
                ("S3", "Return shipping", "The customer pays return shipping for a change of mind. ATLAS pays return shipping for a verified wrong or damaged item reported on time."),
            ],
            "sections_ar": [
                ("S1", "مدة قبول الإرجاع", "يمكن للعميل طلب الإرجاع خلال ١٤ يوماً تقويمياً من تاريخ التسليم. يجب أن يكون المنتج غير مستخدم وفي عبوته الأصلية المختومة."),
                ("S2", "الاستثناءات", "لا يمكن إرجاع المنتجات المخفضة نهائياً أو المخصصة. يجب الإبلاغ عن المنتج الخاطئ أو التالف خلال ٤٨ ساعة من التسليم."),
                ("S3", "شحن الإرجاع", "يتحمل العميل تكلفة شحن الإرجاع عند تغيير الرأي. وتتحمل أطلس تكلفة الشحن عند التحقق من المنتج الخاطئ أو التالف والإبلاغ عنه في الوقت المحدد."),
            ],
        },
        "refunds": {
            "policy_id": "POL-REFUNDS",
            "title_en": "Refund Policy",
            "title_ar": "سياسة رد المبالغ",
            "sections": [
                ("S1", "Inspection", "After the return is received, the team completes its condition inspection within 3 business days."),
                ("S2", "Refund timing", "After approval, the refund is issued within 5 business days to the original payment method. Cash-on-delivery refunds are sent by bank transfer."),
                ("S3", "Refund amount", "The refund covers the approved returned item value and any delivery fee charged for a verified wrong or damaged item."),
            ],
            "sections_ar": [
                ("S1", "الفحص", "بعد استلام المنتج المرتجع، يُستكمل فحص حالته خلال ٣ أيام عمل."),
                ("S2", "موعد رد المبلغ", "بعد الموافقة، يُرد المبلغ خلال ٥ أيام عمل إلى وسيلة الدفع الأصلية. وتُرد مبالغ الدفع عند الاستلام عن طريق تحويل بنكي."),
                ("S3", "قيمة المبلغ المسترد", "يشمل المبلغ المسترد قيمة المنتج المرتجع المعتمد ورسوم التوصيل المدفوعة للمنتج الخاطئ أو التالف بعد التحقق منه."),
            ],
        },
        "discounts": {
            "policy_id": "POL-DISCOUNTS",
            "title_en": "Discount and Promotion Policy",
            "title_ar": "سياسة الخصومات والعروض",
            "sections": [
                ("S1", "SPRING10 offer", "The SPRING10 code gives 10 percent off an eligible order of at least EGP 1,000, capped at EGP 300 discount per order."),
                ("S2", "Combining offers", "Only one promotional code may be used per order. The code cannot be combined with another percentage or fixed-value promotion."),
                ("S3", "Product exclusions", "Products explicitly marked final-sale are not eligible for SPRING10. The qualifying order value is calculated before delivery fees."),
            ],
            "sections_ar": [
                ("S1", "عرض SPRING10", "يمنح الرمز SPRING10 خصماً بنسبة ١٠٪ على الطلب المؤهل الذي لا تقل قيمته عن ١٠٠٠ جنيه مصري، وبحد أقصى ٣٠٠ جنيه للطلب."),
                ("S2", "جمع العروض", "يمكن استخدام رمز ترويجي واحد فقط لكل طلب. ولا يمكن الجمع بين الرمز وأي عرض آخر بنسبة مئوية أو بقيمة ثابتة."),
                ("S3", "المنتجات المستثناة", "لا تستفيد المنتجات المحددة للبيع النهائي من SPRING10. وتُحسب قيمة الطلب المؤهلة قبل رسوم التوصيل."),
            ],
        },
    }
    documents: list[dict[str, Any]] = []
    for policy in current.values():
        for language in ("en", "ar"):
            sections = policy["sections"] if language == "en" else policy["sections_ar"]
            documents.append(
                {
                    "policy_id": policy["policy_id"],
                    "version": "1.0",
                    "language": language,
                    "title": policy[f"title_{language}"],
                    "effective_date": POLICY_EFFECTIVE_DATE,
                    "sections": [
                        {"section_id": section_id, "heading": heading, "body": body,
                         "evidence_id": f"EV-PDF-{policy['policy_id']}-{language.upper()}-{section_id}"}
                        for section_id, heading, body in sections
                    ],
                }
            )
    documents.extend(
        [
            {
                "policy_id": "POL-SUPPLIER-SUP-0001",
                "version": "1.0",
                "language": "en",
                "title": "Supplier Agreement: Cairo Electronics Co.",
                "effective_date": POLICY_EFFECTIVE_DATE,
                "supplier_id": supplier["supplier_id"],
                "sections": [
                    {"section_id": "S1", "heading": "Settlement", "body": f"Approved invoices are payable within {supplier['payment_terms_days']} calendar days after receipt and acceptance."},
                    {"section_id": "S2", "heading": "Fulfilment", "body": f"The supplier must fulfil at least {supplier['minimum_fill_rate_pct']} percent of each confirmed purchase order."},
                    {"section_id": "S3", "heading": "Damage notice", "body": f"Visible transit damage must be reported within {supplier['damage_notice_hours']} hours after delivery, with the purchase order reference and photographs."},
                ],
            },
            {
                "policy_id": "POL-SUPPLIER-SUP-0001",
                "version": "1.0",
                "language": "ar",
                "title": "اتفاقية المورد: شركة القاهرة للإلكترونيات",
                "effective_date": POLICY_EFFECTIVE_DATE,
                "supplier_id": supplier["supplier_id"],
                "sections": [
                    {"section_id": "S1", "heading": "السداد", "body": f"تُسدد الفواتير المعتمدة خلال {supplier['payment_terms_days']} يوماً تقويمياً من استلامها وقبولها."},
                    {"section_id": "S2", "heading": "التوريد", "body": f"يلتزم المورد بتلبية {supplier['minimum_fill_rate_pct']}٪ على الأقل من كل أمر شراء مؤكد."},
                    {"section_id": "S3", "heading": "الإبلاغ عن التلف", "body": f"يجب الإبلاغ عن التلف الظاهر أثناء النقل خلال {supplier['damage_notice_hours']} ساعة من التسليم، مع رقم أمر الشراء والصور."},
                ],
            },
        ]
    )
    # Deliberate evaluation fixture; it is explicitly non-operational and conflicts with S2.
    documents.append(
        {
            "policy_id": "POL-SHIPPING-CONFLICT-FIXTURE",
            "version": "1.0",
            "language": "en",
            "title": "Shipping Threshold Conflict Fixture (Non-operational)",
            "effective_date": POLICY_EFFECTIVE_DATE,
            "is_conflict_fixture": True,
            "sections": [
                {
                    "section_id": "S1",
                    "heading": "Intentional evaluation conflict",
                    "body": "EVALUATION FIXTURE ONLY — NOT AN OPERATIONAL POLICY. This deliberately conflicting test artifact states that standard delivery is free for orders of EGP 1,800 or more. It is included only for the bounded conflict evaluation case.",
                }
            ],
        }
    )
    for document in documents:
        for section in document["sections"]:
            section.setdefault(
                "evidence_id",
                f"EV-PDF-{document['policy_id']}-{document['language'].upper()}-{section['section_id']}",
            )
    return documents


def _excel_evidence_id(sheet: str, key: str) -> str:
    return f"EV-XLSX-{sheet.upper().replace(' ', '-')}-{key}"


def _sql_evidence_id(table: str, key: str) -> str:
    return f"EV-SQL-{table.upper()}-{key}"


def _evaluation_cases(
    records: dict[str, list[dict[str, Any]]], policies: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    products = records["products"]
    inventory = records["inventory"]
    orders = records["orders"]
    order_items = records["order_items"]
    returns = records["returns"]
    sales = records["sales"]
    targets = records["monthly_targets"]
    policy = {(item["policy_id"], item["language"]): item for item in policies}
    first_product = products[0]
    first_stock = next(row for row in inventory if row["product_id"] == first_product["product_id"])
    first_order = orders[0]
    first_customer = next(row for row in records["customers"] if row["customer_id"] == first_order["customer_id"])
    january_sale = next(row for row in sales if row["product_id"] == first_product["product_id"] and row["month"] == "2026-01-01")
    january_target = next(row for row in targets if row["product_id"] == first_product["product_id"] and row["month"] == "2026-01-01")
    january_order_items = [
        row for row in order_items
        if row["product_id"] == first_product["product_id"]
        and next(order for order in orders if order["order_id"] == row["order_id"])["placed_on"].startswith("2026-01")
    ]
    returned = returns[0]
    returned_item = next(row for row in order_items if row["order_item_id"] == returned["order_item_id"])
    returned_order = next(row for row in orders if row["order_id"] == returned["order_id"])
    return_days = (date.fromisoformat(returned["requested_on"]) - date.fromisoformat(returned_order["delivered_on"])).days

    def section_id(policy_id: str, language: str, section: str) -> str:
        doc = policy[(policy_id, language)]
        return next(item["evidence_id"] for item in doc["sections"] if item["section_id"] == section)

    cases = [
        {
            "case_id": "EVAL-0001",
            "category": "answerable",
            "tags": ["answerable", "english"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": "What order value qualifies for free standard delivery?",
            "expected_facts": [{"key": "free_standard_delivery_minimum_egp", "value": 2000}],
            "reference_answer": "Standard delivery is free when the order value is at least EGP 2,000.",
            "expected_evidence_ids": [section_id("POL-SHIPPING", "en", "S2")],
            "expected_source_types": ["pdf"],
        },
        {
            "case_id": "EVAL-0002",
            "category": "answerable",
            "tags": ["answerable", "english"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": f"How many units of {first_product['product_id']} are currently available?",
            "expected_facts": [{"key": "product_id", "value": first_product["product_id"]}, {"key": "available_units", "value": first_stock["available_units"]}],
            "reference_answer": f"{first_product['product_id']} has {first_stock['available_units']} available units in the inventory workbook.",
            "expected_evidence_ids": [_excel_evidence_id("Inventory", first_product["product_id"])],
            "expected_source_types": ["excel"],
        },
        {
            "case_id": "EVAL-0003",
            "category": "answerable",
            "tags": ["answerable", "english"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": f"Who placed {first_order['order_id']}, and what is its status?",
            "expected_facts": [{"key": "customer_id", "value": first_customer["customer_id"]}, {"key": "order_status", "value": first_order["status"]}],
            "reference_answer": f"{first_customer['customer_id']} placed {first_order['order_id']}; its status is {first_order['status']}.",
            "expected_evidence_ids": [
                _sql_evidence_id("orders", first_order["order_id"]),
                _sql_evidence_id("customers", first_customer["customer_id"]),
            ],
            "expected_source_types": ["postgresql"],
        },
        {
            "case_id": "EVAL-0004",
            "category": "arabic",
            "tags": ["answerable", "arabic"],
            "question_language": "ar",
            "evidence_languages": ["ar"],
            "question": "ما المدة المتاحة لطلب إرجاع المنتج بعد التسليم؟",
            "expected_facts": [{"key": "return_request_window_days", "value": 14}, {"key": "item_condition", "value": "unused and sealed"}],
            "reference_answer": "يمكن طلب الإرجاع خلال ١٤ يوماً تقويمياً من التسليم إذا كان المنتج غير مستخدم وفي عبوته الأصلية المختومة.",
            "expected_evidence_ids": [section_id("POL-RETURNS", "ar", "S1")],
            "expected_source_types": ["pdf"],
        },
        {
            "case_id": "EVAL-0005",
            "category": "cross_lingual",
            "tags": ["answerable", "english", "cross_lingual"],
            "question_language": "en",
            "evidence_languages": ["ar"],
            "question": "Under the Arabic shipping policy, how long can delivery take outside Cairo and Giza?",
            "expected_facts": [{"key": "other_city_delivery_min_business_days", "value": 4}, {"key": "other_city_delivery_max_business_days", "value": 7}],
            "reference_answer": "The Arabic shipping policy gives a delivery window of 4 to 7 business days for other listed cities.",
            "expected_evidence_ids": [section_id("POL-SHIPPING", "ar", "S1")],
            "expected_source_types": ["pdf"],
        },
        {
            "case_id": "EVAL-0006",
            "category": "cross_lingual",
            "tags": ["answerable", "arabic", "cross_lingual"],
            "question_language": "ar",
            "evidence_languages": ["en"],
            "question": "ما الحد الأدنى لقيمة الطلب لاستخدام الرمز SPRING10 وفق السياسة الإنجليزية؟",
            "expected_facts": [{"key": "coupon_code", "value": "SPRING10"}, {"key": "minimum_order_egp", "value": 1000}],
            "reference_answer": "يشترط الرمز SPRING10 طلباً بقيمة ١٠٠٠ جنيه مصري على الأقل.",
            "expected_evidence_ids": [section_id("POL-DISCOUNTS", "en", "S1")],
            "expected_source_types": ["pdf"],
        },
        {
            "case_id": "EVAL-0007",
            "category": "multi_source",
            "tags": ["answerable", "english", "multi_source"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": f"For {first_product['product_id']} in January 2026, how many units are in workbook sales, and how many appear in SQL order lines?",
            "expected_facts": [
                {"key": "workbook_units_sold", "value": january_sale["units_sold"]},
                {"key": "sql_order_line_units", "value": sum(row["quantity"] for row in january_order_items)},
                {"key": "product_id", "value": first_product["product_id"]},
                {"key": "month", "value": "2026-01"},
            ],
            "reference_answer": f"Both sources show {january_sale['units_sold']} units of {first_product['product_id']} for January 2026.",
            "expected_evidence_ids": [
                _excel_evidence_id("Sales", f"{first_product['product_id']}-2026-01"),
                *[_sql_evidence_id("order_items", row["order_item_id"]) for row in january_order_items],
            ],
            "expected_source_types": ["excel", "postgresql"],
        },
        {
            "case_id": "EVAL-0008",
            "category": "multi_source",
            "tags": ["answerable", "english", "multi_source"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": f"Return {returned['return_id']} was requested {return_days} days after delivery. Is that within the policy window, and how long after approval may a refund take?",
            "expected_facts": [
                {"key": "return_request_days_after_delivery", "value": return_days},
                {"key": "return_window_days", "value": 14},
                {"key": "refund_processing_days_after_approval", "value": 5},
                {"key": "refund_amount_egp", "value": returned["refund_amount_egp"]},
                {"key": "product_id", "value": returned_item["product_id"]},
            ],
            "reference_answer": f"The request was within the 14-day window. After approval, the refund is issued within 5 business days; the recorded refund is EGP {returned['refund_amount_egp']}.",
            "expected_evidence_ids": [
                _sql_evidence_id("returns", returned["return_id"]),
                _sql_evidence_id("orders", returned_order["order_id"]),
                section_id("POL-RETURNS", "en", "S1"),
                section_id("POL-REFUNDS", "en", "S2"),
            ],
            "expected_source_types": ["postgresql", "pdf"],
        },
        {
            "case_id": "EVAL-0009",
            "category": "conflicting",
            "tags": ["conflicting", "english"],
            "question_language": "en",
            "evidence_languages": ["en"],
            "question": "What is the free standard delivery threshold? The available policy records disagree.",
            "expected_facts": [
                {"key": "operational_policy_threshold_egp", "value": 2000},
                {"key": "conflict_fixture_threshold_egp", "value": 1800},
                {"key": "conflict_is_intentional", "value": True},
            ],
            "reference_answer": "The operational shipping policy says EGP 2,000. A clearly marked non-operational evaluation fixture says EGP 1,800; these records intentionally conflict and the fixture is not an active business rule.",
            "expected_evidence_ids": [
                section_id("POL-SHIPPING", "en", "S2"),
                section_id("POL-SHIPPING-CONFLICT-FIXTURE", "en", "S1"),
            ],
            "expected_source_types": ["pdf"],
        },
        {
            "case_id": "EVAL-0010",
            "category": "unanswerable",
            "tags": ["unanswerable", "english"],
            "question_language": "en",
            "evidence_languages": [],
            "question": f"Which courier company delivered {first_order['order_id']}?",
            "expected_facts": [],
            "reference_answer": "The generated sources do not identify a courier company for this order.",
            "expected_evidence_ids": [],
            "expected_source_types": [],
        },
        {
            "case_id": "EVAL-0011",
            "category": "unanswerable",
            "tags": ["unanswerable", "arabic"],
            "question_language": "ar",
            "evidence_languages": [],
            "question": "ما رقم هاتف العميل CUST-0001؟",
            "expected_facts": [],
            "reference_answer": "لا تتضمن البيانات المُنشأة أرقام هواتف للعملاء.",
            "expected_evidence_ids": [],
            "expected_source_types": [],
        },
    ]
    for case in cases:
        case["dataset_version"] = DATASET_VERSION
    return cases


def build_dataset(seed: int = RANDOM_SEED, version: str = DATASET_VERSION) -> dict[str, Any]:
    """Build logical data deterministically for one seed and dataset version."""

    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not version or any(char not in "0123456789." for char in version):
        raise ValueError("version must be a dotted numeric version such as 1.0.0")
    records = _business_records(seed)
    policies = _policy_documents(records)
    cases = _evaluation_cases(records, policies)
    for case in cases:
        case["dataset_version"] = version
    data = {
        "dataset_name": DATASET_NAME,
        "dataset_version": version,
        "random_seed": seed,
        "generator_version": GENERATOR_VERSION,
        "currency": "EGP",
        "records": records,
        "policy_documents": policies,
        "evaluation_cases": cases,
    }
    validate_logical_dataset(data)
    return data


def logical_fingerprint(dataset: dict[str, Any]) -> str:
    """Hash the canonical logical dataset, excluding file-system/PDF metadata."""

    canonical = json.dumps(dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_logical_dataset(dataset: dict[str, Any]) -> None:
    records = dataset["records"]
    primary_key_columns = {
        "categories": "category_id",
        "suppliers": "supplier_id",
        "products": "product_id",
        "customers": "customer_id",
        "orders": "order_id",
        "order_items": "order_item_id",
    }
    by_table = {
        name: {row[column] for row in records[name]}
        for name, column in primary_key_columns.items()
    }
    categories = by_table["categories"]
    suppliers = by_table["suppliers"]
    products = {row["product_id"]: row for row in records["products"]}
    customers = by_table["customers"]
    order_ids = by_table["orders"]
    item_ids = by_table["order_items"]
    for product in records["products"]:
        if product["category_id"] not in categories or product["supplier_id"] not in suppliers:
            raise ValueError(f"orphan category/supplier reference in {product['product_id']}")
    for order in records["orders"]:
        if order["customer_id"] not in customers or date.fromisoformat(order["delivered_on"]) < date.fromisoformat(order["placed_on"]):
            raise ValueError(f"invalid customer or delivery date in {order['order_id']}")
    for item in records["order_items"]:
        if item["order_id"] not in order_ids or item["product_id"] not in products or item["discount_egp"] > item["line_total_egp"]:
            raise ValueError(f"invalid order line {item['order_item_id']}")
    for payment in records["payments"]:
        if payment["order_id"] not in order_ids or payment["refunded_amount_egp"] > payment["amount_egp"]:
            raise ValueError(f"invalid payment {payment['payment_id']}")
    for returned in records["returns"]:
        if returned["order_item_id"] not in item_ids or returned["product_id"] not in products:
            raise ValueError(f"invalid return {returned['return_id']}")
    # Verify sales units and revenue reconcile to the SQL order-line source.
    aggregate: dict[tuple[str, str], int] = {}
    for item in records["order_items"]:
        month = next(order["placed_on"][:7] for order in records["orders"] if order["order_id"] == item["order_id"])
        aggregate[(item["product_id"], month)] = aggregate.get((item["product_id"], month), 0) + item["quantity"]
    for sale in records["sales"]:
        if sale["units_sold"] != aggregate.get((sale["product_id"], sale["month"][:7]), 0):
            raise ValueError("sales workbook does not reconcile to SQL order lines")
    if len({(row["product_id"], row["month"]) for row in records["sales"]}) != len(records["sales"]):
        raise ValueError("duplicate product/month sales rows")

    all_evidence_ids = {
        section["evidence_id"]
        for document in dataset["policy_documents"]
        for section in document["sections"]
    }
    all_evidence_ids.update(_sql_evidence_id("customers", row["customer_id"]) for row in records["customers"])
    all_evidence_ids.update(_sql_evidence_id("orders", row["order_id"]) for row in records["orders"])
    all_evidence_ids.update(_sql_evidence_id("order_items", row["order_item_id"]) for row in records["order_items"])
    all_evidence_ids.update(_sql_evidence_id("returns", row["return_id"]) for row in records["returns"])
    all_evidence_ids.update(_excel_evidence_id("Inventory", row["product_id"]) for row in records["inventory"])
    all_evidence_ids.update(_excel_evidence_id("Sales", f"{row['product_id']}-{row['month'][:7]}") for row in records["sales"])
    all_evidence_ids.update(_excel_evidence_id("Monthly Targets", f"{row['product_id']}-{row['month'][:7]}") for row in records["monthly_targets"])
    for case in dataset["evaluation_cases"]:
        if case["category"] not in case["tags"] or case["question_language"] not in {"ar", "en"}:
            raise ValueError(f"invalid evaluation metadata on {case['case_id']}")
        missing = set(case["expected_evidence_ids"]) - all_evidence_ids
        if missing:
            raise ValueError(f"unknown expected evidence IDs on {case['case_id']}: {sorted(missing)}")
        if case["category"] == "unanswerable" and (case["expected_facts"] or case["expected_evidence_ids"]):
            raise ValueError(f"unanswerable case {case['case_id']} has expected evidence or facts")
    conflicts = [doc for doc in dataset["policy_documents"] if doc.get("is_conflict_fixture")]
    if len(conflicts) != 1 or not conflicts[0]["policy_id"].endswith("CONFLICT-FIXTURE"):
        raise ValueError("the bounded intentional conflict fixture is missing")

