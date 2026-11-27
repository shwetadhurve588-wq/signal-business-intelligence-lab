from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "portfolio.db"


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: Path | str = DB_PATH) -> Path:
    """Create reproducible multi-table telecom and commerce demo data once."""
    random.seed(41)
    rng = np.random.default_rng(41)
    connection = connect(db_path)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS accounts (
            customer_id INTEGER PRIMARY KEY,
            signup_date TEXT NOT NULL,
            contract_type TEXT NOT NULL,
            internet_service TEXT NOT NULL,
            paperless_billing INTEGER NOT NULL,
            monthly_charge REAL NOT NULL,
            churned INTEGER NOT NULL CHECK (churned IN (0, 1))
        );
        CREATE TABLE IF NOT EXISTS monthly_usage (
            usage_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES accounts(customer_id),
            usage_month TEXT NOT NULL,
            data_gb REAL NOT NULL,
            calls INTEGER NOT NULL,
            UNIQUE(customer_id, usage_month)
        );
        CREATE TABLE IF NOT EXISTS payments (
            payment_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES accounts(customer_id),
            payment_date TEXT NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES accounts(customer_id),
            opened_at TEXT NOT NULL,
            category TEXT NOT NULL,
            resolution_hours REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            customer_city TEXT NOT NULL,
            customer_state TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS products (
            product_id TEXT PRIMARY KEY,
            product_category TEXT NOT NULL,
            product_name TEXT NOT NULL,
            price REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            order_status TEXT NOT NULL,
            order_purchase_timestamp TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            product_id TEXT NOT NULL REFERENCES products(product_id),
            price REAL NOT NULL,
            freight_value REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS order_payments (
            payment_id INTEGER PRIMARY KEY,
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            payment_type TEXT NOT NULL,
            payment_value REAL NOT NULL
        );
        """
    )
    existing = connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
    if existing:
        connection.close()
        return Path(db_path)

    account_rows = []
    usage_rows = []
    payment_rows = []
    ticket_rows = []
    today = date(2025, 1, 1)
    for customer_id in range(1, 1201):
        tenure = int(rng.integers(1, 73))
        contract = random.choices(
            ["Month-to-month", "One year", "Two year"], [0.56, 0.24, 0.20]
        )[0]
        service = random.choice(["Fiber optic", "DSL", "No internet"])
        charge = round(float(rng.normal(82 if service == "Fiber optic" else 57, 18)), 2)
        charge = max(20.0, charge)
        paperless = random.choice([0, 1])
        churn_logit = (
            -2.35
            + (contract == "Month-to-month") * 1.15
            + (service == "Fiber optic") * 0.38
            + (charge > 85) * 0.28
            - (tenure > 24) * 0.75
        )
        churn_prob = 1 / (1 + np.exp(-churn_logit))
        churned = int(rng.random() < churn_prob)
        signup_date = today - timedelta(days=30 * tenure)
        account_rows.append(
            (
                customer_id,
                signup_date.isoformat(),
                contract,
                service,
                paperless,
                charge,
                churned,
            )
        )
        for month_index in range(min(tenure, 12)):
            usage_month = (today - timedelta(days=30 * month_index)).replace(day=1)
            data_gb = max(0.0, float(rng.normal(42 if service != "No internet" else 0, 18)))
            calls = max(0, int(rng.normal(90, 32)))
            usage_rows.append(
                (customer_id, usage_month.isoformat(), round(data_gb, 2), calls)
            )
            late_probability = 0.12 + (contract == "Month-to-month") * 0.08
            status = "late" if rng.random() < late_probability else "paid"
            payment_rows.append(
                (
                    customer_id,
                    usage_month.isoformat(),
                    charge,
                    status,
                )
            )
        n_tickets = int(rng.poisson(1.0 + churned * 1.1))
        for _ in range(n_tickets):
            ticket_date = today - timedelta(days=int(rng.integers(1, 365)))
            ticket_rows.append(
                (
                    customer_id,
                    ticket_date.isoformat(),
                    random.choice(["Billing", "Connectivity", "Cancellation", "Other"]),
                    round(max(0.5, float(rng.gamma(2.0, 5.0))), 1),
                )
            )

    connection.executemany(
        """INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?)""", account_rows
    )
    connection.executemany(
        """INSERT INTO monthly_usage(customer_id, usage_month, data_gb, calls)
           VALUES (?, ?, ?, ?)""",
        usage_rows,
    )
    connection.executemany(
        """INSERT INTO payments(customer_id, payment_date, amount, status)
           VALUES (?, ?, ?, ?)""",
        payment_rows,
    )
    connection.executemany(
        """INSERT INTO support_tickets(customer_id, opened_at, category, resolution_hours)
           VALUES (?, ?, ?, ?)""",
        ticket_rows,
    )

    states = ["CA", "TX", "FL", "NY", "IL", "PA", "OH", "GA", "NC", "WA"]
    customer_rows = []
    for customer_id in range(1, 251):
        customer_rows.append(
            (
                "C%04d" % customer_id,
                random.choice(["Austin", "Miami", "Seattle", "Chicago", "Denver"]),
                random.choice(states),
            )
        )
    categories = ["Electronics", "Home", "Sports", "Books", "Beauty", "Garden"]
    product_rows = [
        (
            "P%03d" % product_id,
            categories[(product_id - 1) % len(categories)],
            "%s Item %d" % (categories[(product_id - 1) % len(categories)], product_id),
            round(float(rng.uniform(12, 360)), 2),
        )
        for product_id in range(1, 61)
    ]
    connection.executemany("INSERT INTO customers VALUES (?, ?, ?)", customer_rows)
    connection.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", product_rows)
    order_rows = []
    item_rows = []
    commerce_payment_rows = []
    statuses = ["delivered", "delivered", "delivered", "shipped", "canceled"]
    for order_num in range(1, 1001):
        order_id = "O%05d" % order_num
        customer_id = "C%04d" % random.randint(1, 250)
        order_date = date(2024, 1, 1) + timedelta(days=random.randint(0, 729))
        order_status = random.choice(statuses)
        order_rows.append(
            (order_id, customer_id, order_status, order_date.isoformat() + " 12:00:00")
        )
        order_total = 0.0
        for item_num in range(random.randint(1, 3)):
            product = random.choice(product_rows)
            price = product[3]
            freight = round(random.uniform(2, 24), 2)
            item_rows.append(
                (
                    len(item_rows) + 1,
                    order_id,
                    product[0],
                    price,
                    freight,
                )
            )
            order_total += price + freight
        commerce_payment_rows.append(
            (
                len(commerce_payment_rows) + 1,
                order_id,
                random.choice(["credit_card", "debit_card", "voucher", "boleto"]),
                round(order_total, 2),
            )
        )
    connection.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", order_rows)
    connection.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", item_rows)
    connection.executemany(
        "INSERT INTO order_payments VALUES (?, ?, ?, ?)", commerce_payment_rows
    )
    connection.commit()
    connection.close()
    return Path(db_path)
