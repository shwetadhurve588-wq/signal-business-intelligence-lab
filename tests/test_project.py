from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from portfolio.churn import load_features
from portfolio.database import initialize_database
from portfolio.text_to_sql import (
    call_llm,
    execute_readonly,
    generate_local_sql,
    run_retrieval_benchmark,
    validate_sql,
)


def test_database_has_joined_churn_features_and_commerce_tables(tmp_path):
    database = tmp_path / "demo.db"
    initialize_database(database)
    features = load_features(sqlite3.connect(database))
    assert len(features) == 1200
    assert {"avg_data_gb", "late_payments", "ticket_count", "churned"} <= set(features)
    result = execute_readonly(
        "SELECT COUNT(*) AS order_count FROM orders", db_path=database
    )
    assert result.loc[0, "order_count"] == 1000


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "SELECT * FROM orders; DROP TABLE customers",
        "PRAGMA table_info(orders)",
        "SELECT * FROM sqlite_master",
    ],
)
def test_sql_validator_rejects_writes_multiple_statements_and_unknown_tables(sql):
    with pytest.raises(ValueError):
        validate_sql(sql, {"orders", "customers"})


def test_sql_executes_with_query_only(tmp_path):
    database = tmp_path / "demo.db"
    initialize_database(database)
    with pytest.raises(ValueError, match="Only read-only"):
        execute_readonly("DELETE FROM orders", db_path=database)
    result = execute_readonly(
        "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status",
        db_path=database,
    )
    assert result["n"].sum() == 1000


def test_benchmark_contains_45_pairs_and_reports_category_accuracy(tmp_path, monkeypatch):
    database = tmp_path / "demo.db"
    initialize_database(database)
    monkeypatch.setattr("portfolio.text_to_sql.connect", lambda db_path=None: __import__(
        "portfolio.database", fromlist=["connect"]
    ).connect(database))
    benchmark = run_retrieval_benchmark()
    assert benchmark["n_questions"] == 45
    assert len(benchmark["category_scores"]) == 9
    assert 0 <= benchmark["accuracy"] <= 1


def test_llm_call_uses_openrouter_endpoint_and_model(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, payload=json, timeout=timeout)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": "SELECT 1"}}]},
        )

    monkeypatch.setattr("portfolio.text_to_sql.requests.post", fake_post)
    result = call_llm(
        "Return a query",
        api_key=" test-key\n",
        api_base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
    )

    assert result == "SELECT 1"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "openai/gpt-4o-mini"


def test_llm_call_explains_rejected_openrouter_key(monkeypatch):
    class UnauthorizedResponse:
        status_code = 401

        def raise_for_status(self):
            import requests

            raise requests.HTTPError("401 Client Error")

    monkeypatch.setattr(
        "portfolio.text_to_sql.requests.post",
        lambda *args, **kwargs: UnauthorizedResponse(),
    )
    with pytest.raises(ValueError, match="OpenRouter rejected this API key"):
        call_llm("Return a query", api_key="invalid-key")


def test_local_rag_generates_and_runs_a_vetted_query_without_llm():
    generated = generate_local_sql(
        "Which states generate the most payment revenue?"
    )
    result = execute_readonly(generated["sql"])

    assert generated["category"] == "revenue_by_state"
    assert generated["similarity"] > 0.08
    assert not result.empty


def test_local_rag_rejects_questions_without_a_confident_match():
    with pytest.raises(ValueError, match="couldn't match"):
        generate_local_sql("xyzquux flarble")
