from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from portfolio.database import connect


@dataclass(frozen=True)
class Example:
    question: str
    sql: str
    category: str


_INTENTS = [
    (
        "revenue_by_state",
        [
            "Which states generate the most payment revenue?",
            "Show sales revenue grouped by customer state.",
            "Rank states by total amount paid for orders.",
            "What is the payment total for each state?",
            "Compare order revenue across customer states.",
        ],
        """SELECT c.customer_state, ROUND(SUM(p.payment_value), 2) AS revenue
           FROM order_payments p
           JOIN orders o ON o.order_id = p.order_id
           JOIN customers c ON c.customer_id = o.customer_id
           GROUP BY c.customer_state ORDER BY revenue DESC""",
    ),
    (
        "top_products",
        [
            "List the five best-selling products by item revenue.",
            "Which products have the highest sales?",
            "Rank products by the total value of their order items.",
            "Show the top five products based on revenue.",
            "What are our best performing products by sales amount?",
        ],
        """SELECT p.product_name, ROUND(SUM(i.price), 2) AS revenue
           FROM order_items i JOIN products p ON p.product_id = i.product_id
           GROUP BY p.product_id, p.product_name
           ORDER BY revenue DESC LIMIT 5""",
    ),
    (
        "monthly_revenue",
        [
            "Show monthly order revenue over time.",
            "How much payment revenue did we make each month?",
            "Calculate sales by purchase month.",
            "Give me a month-by-month revenue trend.",
            "What is the total order payment amount for every month?",
        ],
        """SELECT substr(o.order_purchase_timestamp, 1, 7) AS month,
                  ROUND(SUM(p.payment_value), 2) AS revenue
           FROM orders o JOIN order_payments p ON p.order_id = o.order_id
           GROUP BY month ORDER BY month""",
    ),
    (
        "orders_by_status",
        [
            "Count orders grouped by their current status.",
            "How many orders are delivered, shipped, or canceled?",
            "Show the number of orders for every order status.",
            "Give me an order status breakdown.",
            "What is the distribution of orders by status?",
        ],
        """SELECT order_status, COUNT(*) AS order_count FROM orders
           GROUP BY order_status ORDER BY order_count DESC""",
    ),
    (
        "average_order_value",
        [
            "What is the average payment value per order?",
            "Calculate average order value.",
            "How much does an order cost on average?",
            "Show the mean payment total for each order.",
            "What is our overall average order spend?",
        ],
        """SELECT ROUND(AVG(order_total), 2) AS average_order_value FROM (
               SELECT order_id, SUM(payment_value) AS order_total
               FROM order_payments GROUP BY order_id
           )""",
    ),
    (
        "customers_without_orders",
        [
            "Find customers who have never placed an order.",
            "Which customers have no purchases?",
            "List the customer IDs without any associated orders.",
            "Show buyers that have not ordered yet.",
            "Who is in the customer table but missing from orders?",
        ],
        """SELECT c.customer_id, c.customer_city, c.customer_state
           FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id
           WHERE o.order_id IS NULL ORDER BY c.customer_id""",
    ),
    (
        "city_customers",
        [
            "Count customers in each city.",
            "How many customers live in each customer city?",
            "Show the customer count by city.",
            "Which cities have the most customers?",
            "Group our customer base by city and count them.",
        ],
        """SELECT customer_city, COUNT(*) AS customer_count FROM customers
           GROUP BY customer_city ORDER BY customer_count DESC""",
    ),
    (
        "payment_types",
        [
            "Break down order payment value by payment method.",
            "Which payment types contribute the most money?",
            "Show total revenue for each payment type.",
            "Compare payment methods by amount collected.",
            "How much was paid using each type of payment?",
        ],
        """SELECT payment_type, ROUND(SUM(payment_value), 2) AS total_paid
           FROM order_payments GROUP BY payment_type ORDER BY total_paid DESC""",
    ),
    (
        "category_revenue",
        [
            "Rank product categories by total item sales.",
            "Which product categories generate the highest revenue?",
            "Show sales revenue for each product category.",
            "Give me the total item amount grouped by product category.",
            "Compare product category performance by sales.",
        ],
        """SELECT p.product_category, ROUND(SUM(i.price), 2) AS revenue
           FROM order_items i JOIN products p ON p.product_id = i.product_id
           GROUP BY p.product_category ORDER BY revenue DESC""",
    ),
]

BENCHMARK = [
    Example(question, sql, category)
    for category, questions, sql in _INTENTS
    for question in questions
]
TABLE_NAMES = [
    "accounts",
    "monthly_usage",
    "payments",
    "support_tickets",
    "customers",
    "products",
    "orders",
    "order_items",
    "order_payments",
]


def schema_documents(connection: sqlite3.Connection | None = None) -> list[str]:
    owns = connection is None
    connection = connection or connect()
    documents = []
    try:
        for table in TABLE_NAMES:
            columns = connection.execute(
                "SELECT name, type FROM pragma_table_info(?)", (table,)
            ).fetchall()
            if columns:
                documents.append(
                    "Table %s: %s"
                    % (
                        table,
                        ", ".join("%s %s" % (row["name"], row["type"]) for row in columns),
                    )
                )
        return documents
    finally:
        if owns:
            connection.close()


def retrieve(question: str, limit: int = 4) -> list[Example]:
    corpus = [example.question for example in BENCHMARK]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = scores.argsort()[::-1][:limit]
    return [BENCHMARK[int(index)] for index in order]


def generate_local_sql(
    question: str, min_similarity: float = 0.08
) -> dict[str, Any]:
    """Match a question to a vetted benchmark example without an external LLM."""
    corpus = [example.question for example in BENCHMARK]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()
    best_index = int(scores.argmax())
    confidence = float(scores[best_index])
    if confidence < min_similarity:
        raise ValueError(
            "I couldn't match that question confidently to a built-in query. "
            "Try a question about revenue, products, order status, customers, or payment types."
        )
    example = BENCHMARK[best_index]
    return {
        "sql": validate_sql(example.sql, set(TABLE_NAMES)),
        "matched_question": example.question,
        "category": example.category,
        "similarity": confidence,
    }


def validate_sql(sql: str, allowed_tables: set[str] | None = None) -> str:
    statements = sqlglot.parse(sql, read="sqlite")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Submit exactly one SQL statement.")
    statement = statements[0]
    if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise ValueError("Only read-only SELECT queries are allowed.")
    if statement.find(exp.Into) or statement.find(exp.Lock):
        raise ValueError("SELECT INTO and locking clauses are not allowed.")
    if allowed_tables is not None:
        referenced = {table.name.lower() for table in statement.find_all(exp.Table)}
        invalid = referenced - {name.lower() for name in allowed_tables}
        if invalid:
            raise ValueError("Query uses tables outside the available schema.")
    return statement.sql(dialect="sqlite")


def execute_readonly(sql: str, db_path=None, row_limit: int = 200) -> pd.DataFrame:
    safe_sql = validate_sql(sql, set(TABLE_NAMES))
    connection = connect(db_path) if db_path is not None else connect()
    try:
        connection.execute("PRAGMA query_only = ON")
        cursor = connection.execute(safe_sql)
        columns = [column[0] for column in cursor.description or []]
        rows = cursor.fetchmany(row_limit + 1)
        if len(rows) > row_limit:
            rows = rows[:row_limit]
        return pd.DataFrame(rows, columns=columns)
    except sqlite3.Error as error:
        raise ValueError("SQLite could not run the validated query: %s" % error) from error
    finally:
        connection.close()


def call_llm(
    prompt: str,
    api_key: str | None = None,
    api_base_url: str | None = None,
    model: str | None = None,
) -> str:
    key = (
        api_key
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if not key:
        raise ValueError("Enter an OpenRouter API key in the sidebar.")
    endpoint = (
        api_base_url
        or os.getenv("OPENROUTER_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://openrouter.ai/api/v1"
    ).rstrip("/")
    headers = {"Authorization": "Bearer " + key}
    if "openrouter.ai" in endpoint:
        headers["HTTP-Referer"] = "http://localhost"
        headers["X-Title"] = "Signal Business Intelligence Lab"
    response = requests.post(
        endpoint + "/chat/completions",
        headers=headers,
        json={
            "model": model
            or os.getenv("OPENROUTER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "openai/gpt-4o-mini",
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only the requested content. Never invent database columns.",
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=45,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        if response.status_code == 401:
            raise ValueError(
                "OpenRouter rejected this API key (HTTP 401). Check that it is an "
                "active OpenRouter key copied from openrouter.ai, with no extra "
                "characters, and that it has not been revoked."
            ) from error
        raise
    choices = response.json().get("choices", [])
    if not choices:
        raise ValueError("The language model returned no response.")
    return str(choices[0]["message"]["content"]).strip()


def generate_sql(
    question: str,
    api_key: str | None = None,
    api_base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    examples = retrieve(question)
    schemas = schema_documents()
    prompt = (
        "Answer the business question with one SQLite SELECT statement only. "
        "Use only these tables and columns. Do not write or modify data.\n\n"
        + "\n".join(schemas)
        + "\n\nRelevant examples:\n"
        + "\n".join("Q: %s\nSQL: %s" % (item.question, item.sql) for item in examples)
        + "\n\nQuestion: "
        + question
        + "\nSQL:"
    )
    sql = call_llm(
        prompt,
        api_key=api_key,
        api_base_url=api_base_url,
        model=model,
    )
    sql = sql.removeprefix("```sql").removesuffix("```").strip()
    return {"sql": validate_sql(sql, set(TABLE_NAMES)), "examples": examples}


def _same_result(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        return False
    return left.astype(str).equals(right.astype(str))


def run_retrieval_benchmark() -> dict[str, Any]:
    """Leave-one-question-out paraphrase retrieval, scored by SQL result equality."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    questions = [item.question for item in BENCHMARK]
    matrix = vectorizer.fit_transform(questions)
    rows = []
    for index, expected in enumerate(BENCHMARK):
        similarities = cosine_similarity(matrix[index], matrix).ravel()
        similarities[index] = -1
        nearest = int(similarities.argmax())
        predicted = BENCHMARK[nearest]
        expected_result = execute_readonly(expected.sql)
        predicted_result = execute_readonly(predicted.sql)
        rows.append(
            {
                "Question": expected.question,
                "Category": expected.category,
                "Correct": _same_result(expected_result, predicted_result),
                "Retrieved example": predicted.question,
            }
        )
    results = pd.DataFrame(rows)
    category_scores = (
        results.groupby("Category", as_index=False)["Correct"].mean()
        .rename(columns={"Correct": "Accuracy"})
        .sort_values("Category")
    )
    return {
        "accuracy": float(results["Correct"].mean()),
        "results": results,
        "category_scores": category_scores,
        "n_questions": len(results),
    }
