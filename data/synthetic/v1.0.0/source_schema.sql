-- ATLAS synthetic e-commerce source database schema.
-- Apply only to the isolated atlas_ecommerce_source database as atlas_source_owner.
CREATE SCHEMA IF NOT EXISTS ecommerce AUTHORIZATION atlas_source_owner;

CREATE TABLE IF NOT EXISTS ecommerce.dataset_metadata (
    dataset_name TEXT PRIMARY KEY,
    dataset_version TEXT NOT NULL,
    random_seed BIGINT NOT NULL CHECK (random_seed >= 0),
    logical_sha256 CHAR(64) NOT NULL,
    generator_version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ecommerce.categories (
    category_id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_ar TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ecommerce.suppliers (
    supplier_id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_ar TEXT NOT NULL,
    city_en TEXT NOT NULL,
    city_ar TEXT NOT NULL,
    payment_terms_days INTEGER NOT NULL CHECK (payment_terms_days > 0),
    minimum_fill_rate_pct NUMERIC(5, 2) NOT NULL CHECK (minimum_fill_rate_pct BETWEEN 0 AND 100),
    damage_notice_hours INTEGER NOT NULL CHECK (damage_notice_hours > 0)
);

CREATE TABLE IF NOT EXISTS ecommerce.products (
    product_id TEXT PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    name_en TEXT NOT NULL,
    name_ar TEXT NOT NULL,
    category_id TEXT NOT NULL REFERENCES ecommerce.categories(category_id) ON DELETE RESTRICT,
    supplier_id TEXT NOT NULL REFERENCES ecommerce.suppliers(supplier_id) ON DELETE RESTRICT,
    unit_price_egp NUMERIC(12, 2) NOT NULL CHECK (unit_price_egp >= 0),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP'),
    active BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS ecommerce.customers (
    customer_id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_ar TEXT NOT NULL,
    city_en TEXT NOT NULL,
    city_ar TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ecommerce.orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES ecommerce.customers(customer_id) ON DELETE RESTRICT,
    placed_on DATE NOT NULL,
    delivered_on DATE NOT NULL CHECK (delivered_on >= placed_on),
    delivery_days INTEGER NOT NULL CHECK (delivery_days > 0),
    shipping_city_en TEXT NOT NULL,
    shipping_city_ar TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('delivered')),
    coupon_code TEXT,
    discount_egp NUMERIC(12, 2) NOT NULL CHECK (discount_egp >= 0),
    order_total_egp NUMERIC(12, 2) NOT NULL CHECK (order_total_egp >= 0),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP')
);

CREATE TABLE IF NOT EXISTS ecommerce.order_items (
    order_item_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES ecommerce.orders(order_id) ON DELETE CASCADE,
    product_id TEXT NOT NULL REFERENCES ecommerce.products(product_id) ON DELETE RESTRICT,
    line_number INTEGER NOT NULL CHECK (line_number > 0),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_egp NUMERIC(12, 2) NOT NULL CHECK (unit_price_egp >= 0),
    line_total_egp NUMERIC(12, 2) NOT NULL CHECK (line_total_egp >= 0),
    discount_egp NUMERIC(12, 2) NOT NULL CHECK (discount_egp >= 0 AND discount_egp <= line_total_egp),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP'),
    UNIQUE (order_id, line_number)
);

CREATE TABLE IF NOT EXISTS ecommerce.payments (
    payment_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL UNIQUE REFERENCES ecommerce.orders(order_id) ON DELETE CASCADE,
    payment_method TEXT NOT NULL CHECK (payment_method IN ('card', 'wallet', 'cash_on_delivery')),
    status TEXT NOT NULL CHECK (status IN ('captured', 'partially_refunded', 'refunded')),
    amount_egp NUMERIC(12, 2) NOT NULL CHECK (amount_egp >= 0),
    refunded_amount_egp NUMERIC(12, 2) NOT NULL CHECK (refunded_amount_egp >= 0 AND refunded_amount_egp <= amount_egp),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP')
);

CREATE TABLE IF NOT EXISTS ecommerce.returns (
    return_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES ecommerce.orders(order_id) ON DELETE CASCADE,
    order_item_id TEXT NOT NULL UNIQUE REFERENCES ecommerce.order_items(order_item_id) ON DELETE RESTRICT,
    product_id TEXT NOT NULL REFERENCES ecommerce.products(product_id) ON DELETE RESTRICT,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    requested_on DATE NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('refunded')),
    reason_en TEXT NOT NULL,
    reason_ar TEXT NOT NULL,
    refund_amount_egp NUMERIC(12, 2) NOT NULL CHECK (refund_amount_egp >= 0),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP')
);

CREATE TABLE IF NOT EXISTS ecommerce.inventory (
    product_id TEXT PRIMARY KEY REFERENCES ecommerce.products(product_id) ON DELETE CASCADE,
    as_of_date DATE NOT NULL,
    on_hand_units INTEGER NOT NULL CHECK (on_hand_units >= 0),
    reserved_units INTEGER NOT NULL CHECK (reserved_units >= 0 AND reserved_units <= on_hand_units),
    available_units INTEGER NOT NULL CHECK (available_units = on_hand_units - reserved_units)
);

CREATE TABLE IF NOT EXISTS ecommerce.sales (
    product_id TEXT NOT NULL REFERENCES ecommerce.products(product_id) ON DELETE CASCADE,
    month DATE NOT NULL,
    units_sold INTEGER NOT NULL CHECK (units_sold >= 0),
    gross_sales_egp NUMERIC(14, 2) NOT NULL CHECK (gross_sales_egp >= 0),
    discounts_egp NUMERIC(14, 2) NOT NULL CHECK (discounts_egp >= 0 AND discounts_egp <= gross_sales_egp),
    net_sales_egp NUMERIC(14, 2) NOT NULL CHECK (net_sales_egp = gross_sales_egp - discounts_egp),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP'),
    PRIMARY KEY (product_id, month)
);

CREATE TABLE IF NOT EXISTS ecommerce.monthly_targets (
    product_id TEXT NOT NULL REFERENCES ecommerce.products(product_id) ON DELETE CASCADE,
    month DATE NOT NULL,
    target_units INTEGER NOT NULL CHECK (target_units >= 0),
    target_revenue_egp NUMERIC(14, 2) NOT NULL CHECK (target_revenue_egp >= 0),
    currency CHAR(3) NOT NULL CHECK (currency = 'EGP'),
    PRIMARY KEY (product_id, month)
);

GRANT USAGE ON SCHEMA ecommerce TO atlas_source_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA ecommerce TO atlas_source_reader;
ALTER DEFAULT PRIVILEGES FOR ROLE atlas_source_owner IN SCHEMA ecommerce
    GRANT SELECT ON TABLES TO atlas_source_reader;
