"""Static allowlist for the synthetic external ecommerce source."""

from __future__ import annotations

SCHEMA_COLUMNS: dict[str, tuple[str, ...]] = {
    "categories": ("category_id", "name_en", "name_ar"),
    "suppliers": (
        "supplier_id", "name_en", "name_ar", "city_en", "city_ar",
        "payment_terms_days", "minimum_fill_rate_pct", "damage_notice_hours",
    ),
    "products": (
        "product_id", "sku", "name_en", "name_ar", "category_id",
        "supplier_id", "unit_price_egp", "currency", "active",
    ),
    "customers": ("customer_id", "name_en", "name_ar", "city_en", "city_ar"),
    "orders": (
        "order_id", "customer_id", "placed_on", "delivered_on", "delivery_days",
        "shipping_city_en", "shipping_city_ar", "status", "coupon_code",
        "discount_egp", "order_total_egp", "currency",
    ),
    "order_items": (
        "order_item_id", "order_id", "product_id", "line_number", "quantity",
        "unit_price_egp", "line_total_egp", "discount_egp", "currency",
    ),
    "payments": (
        "payment_id", "order_id", "payment_method", "status", "amount_egp",
        "refunded_amount_egp", "currency",
    ),
    "returns": (
        "return_id", "order_id", "order_item_id", "product_id", "quantity",
        "requested_on", "status", "reason_en", "reason_ar", "refund_amount_egp",
        "currency",
    ),
    "inventory": (
        "product_id", "as_of_date", "on_hand_units", "reserved_units", "available_units",
    ),
    "sales": (
        "product_id", "month", "units_sold", "gross_sales_egp",
        "discounts_egp", "net_sales_egp", "currency",
    ),
    "monthly_targets": (
        "product_id", "month", "target_units", "target_revenue_egp", "currency",
    ),
}

TABLE_ALLOWLIST = frozenset(SCHEMA_COLUMNS)
ALLOWED_SCHEMAS = frozenset({"ecommerce"})
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "dataset_metadata": ("dataset_name",),
    "categories": ("category_id",),
    "suppliers": ("supplier_id",),
    "products": ("product_id",),
    "customers": ("customer_id",),
    "orders": ("order_id",),
    "order_items": ("order_item_id",),
    "payments": ("payment_id",),
    "returns": ("return_id",),
    "inventory": ("product_id",),
    "sales": ("product_id", "month"),
    "monthly_targets": ("product_id", "month"),
}
ALLOWED_FUNCTIONS = frozenset({
    "count", "sum", "avg", "min", "max",
    "coalesce", "lower", "upper",
})
