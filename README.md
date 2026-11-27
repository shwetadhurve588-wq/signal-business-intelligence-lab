# Signal — Business Intelligence Lab

Signal is a local Streamlit portfolio application that brings two practical data-science workflows together:

1. **Customer churn and retention economics** — build features from related telecom SQL tables, compare churn models, explain customer risk, and estimate the economics of retention offers.
2. **Business Text-to-SQL** — ask questions about an e-commerce database, retrieve relevant examples, and run safe, read-only SQL with either local retrieval or an optional OpenRouter LLM.

The app is designed as a learning and portfolio demonstration. Its telecom and e-commerce records are generated synthetic data; they are not real customer data. Churn metrics and projected savings must not be interpreted as production results or causal evidence.

## Contents

- [Project overview](#project-overview)
- [Technology](#technology)
- [Database](#database)
- [Run locally](#run-locally)
- [Use the app](#use-the-app)
- [Customer churn methodology](#customer-churn-methodology)
- [Text-to-SQL methodology](#text-to-sql-methodology)
- [Evaluation](#evaluation)
- [Optional OpenRouter setup](#optional-openrouter-setup)
- [Project structure](#project-structure)
- [Limitations and production next steps](#limitations-and-production-next-steps)
- [Troubleshooting](#troubleshooting)

## Project overview

The **Overview** page shows key demo-data counts and charts, then links to the two workspaces:

- **Churn studio** explores retention modelling and business impact.
- **SQL copilot** provides natural-language database exploration.

Both use the same local SQLite database. This keeps the project reproducible and makes the data relationships visible rather than hiding them in a single flat CSV.

## Technology

| Area | Tools |
|---|---|
| App | Python, Streamlit |
| Storage and feature engineering | SQLite, SQL, pandas |
| Churn modelling | scikit-learn, XGBoost, SHAP |
| Charts | Plotly |
| Text retrieval | scikit-learn TF-IDF |
| SQL validation | SQLGlot |
| Optional language model | OpenRouter chat-completions API |
| Tests | pytest |

Dependency ranges are listed in [`requirements.txt`](./requirements.txt).

## Database

On first launch, Signal creates `data\portfolio.db` with deterministic synthetic records. The database has nine related tables.

### Telecom tables

| Table | Contents | Relationship |
|---|---|---|
| `accounts` | Customer signup, contract, service, billing, monthly charge, churn label | One row per customer |
| `monthly_usage` | Monthly data use and call counts | Many rows per account |
| `payments` | Monthly amount and payment status | Many rows per account |
| `support_tickets` | Ticket category and resolution time | Many rows per account |

The generated demo contains 1,200 accounts. Churn features are assembled from all four tables; the label is not loaded from a flat training CSV.

### E-commerce tables

| Table | Contents | Relationship |
|---|---|---|
| `customers` | Customer ID, city, and state | One row per customer |
| `products` | Product name, category, and price | One row per product |
| `orders` | Customer, status, and purchase timestamp | Many orders per customer |
| `order_items` | Product, price, and freight for each item | Many items per order |
| `order_payments` | Payment method and value | Payment records per order |

The demo contains 250 commerce customers, 60 products, and 1,000 orders.

Database creation and connection helpers are in [`portfolio/database.py`](./portfolio/database.py). Churn feature SQL and its model workflow are in [`portfolio/churn.py`](./portfolio/churn.py); SQL retrieval, validation, and execution are in [`portfolio/text_to_sql.py`](./portfolio/text_to_sql.py).

## Run locally

### Requirements

- Python 3.10 or later
- PowerShell on Windows (or an equivalent terminal)
- Internet access to install the Python packages on first setup
- An OpenRouter account and API key only if you want to use hosted LLM features

### Windows PowerShell

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the **Local URL** printed by Streamlit, usually `http://localhost:8501`. If that port is already in use, choose another, for example:

```powershell
python -m streamlit run app.py --server.port 8502
```

The database is created automatically when the app starts. No external API key is required for the overview, churn analysis, local SQL retrieval, or benchmark.

### Run the tests

With the virtual environment active:

```powershell
python -m pytest -q tests
```

Tests cover database setup, feature joins, read-only SQL validation, benchmark structure, OpenRouter request handling, and local RAG matching.

## Use the app

### 1. Overview

Review the synthetic customer and order totals, inspect the churn-by-contract and revenue-by-state charts, and open a workspace using the sidebar or project buttons.

### 2. Churn studio

1. Set the assumed value of a lost customer, retention-offer cost, and offer success rate.
2. Run the cross-validated model comparison.
3. Review model ROC-AUC and PR-AUC, the selected model, the calibrated decision threshold, estimated campaign savings, and the calibration chart.
4. Choose a customer to inspect calibrated churn risk.
5. Request a SHAP explanation and a retention recommendation. The recommendation uses local template wording without a key; an OpenRouter key enables optional LLM wording.

### 3. SQL copilot

1. Enter a business question, such as **“Which states generate the most payment revenue?”**
2. Review retrieved schema examples.
3. Choose a query mode:
   - **Local RAG · no API key** retrieves the closest built-in example and runs its vetted SQL. It is useful for the included question types but does not generate arbitrary SQL.
   - **OpenRouter · LLM** asks the configured model to generate a query grounded in the database schema and retrieved examples.
4. Inspect the SQL and results. Results are limited to 200 rows.
5. Run the 45-question benchmark to review local retrieval accuracy overall and by category.

The local mode refuses questions without a sufficiently close example match rather than pretending it generated a suitable query.

## Customer churn methodology

### SQL feature engineering

The feature query in `portfolio/churn.py` combines:

- `accounts` for plan, service, billing, signup date, monthly charge, and churn label;
- `monthly_usage` for average and peak data, average calls, and recent usage;
- `payments` for payment history and late-payment counts;
- `support_tickets` for ticket volume, cancellation-ticket count, and resolution time.

Common table expressions aggregate histories before joining them to each account. SQL window functions (`ROW_NUMBER` and `LAG`) identify recent usage and month-to-month usage change. Missing history is handled with explicit SQL `COALESCE` values.

### Model comparison and imbalance

The app compares:

- Logistic Regression with balanced class weights;
- Random Forest with balanced subsampling weights;
- XGBoost with `scale_pos_weight`.

Model ranking uses three-fold stratified cross-validation and reports ROC-AUC and average precision (PR-AUC). The folds preserve the churn/non-churn proportions. The model with the highest mean cross-validated ROC-AUC is selected for calibration and explanation.

### Calibration and offer threshold

Calibrated probabilities are generated with sigmoid calibration. Out-of-fold calibrated probabilities are used to compare offer thresholds, which reduces the risk of selecting a threshold based on in-sample predictions.

For each threshold the app estimates costs using:

- the assumed value of a lost customer;
- the assumed offer cost for every customer contacted;
- the assumed success rate for contacted customers who would churn.

The chosen threshold minimizes the estimated campaign cost over the threshold grid. The displayed savings compare that cost with a no-intervention baseline. The assumptions are user inputs and should be replaced with validated business values before making real decisions.

The calibration chart is descriptive on the fitted demo population. It is not a substitute for a held-out, preferably time-based, validation set.

### SHAP and retention recommendations

SHAP contributions show which transformed feature values move a selected prediction toward or away from churn. The recommendation uses the highest positive SHAP contributions as context. Without a key, it uses deterministic local wording; with OpenRouter configured, it may ask the model to phrase a concise recommendation without inventing customer facts.

## Text-to-SQL methodology

### Retrieval and generation

TF-IDF retrieval finds relevant question examples from a curated set spanning nine business intents. When OpenRouter mode is selected, the app includes the available table/column descriptions and retrieved question/SQL pairs in the model prompt.

When Local RAG mode is selected, the closest vetted benchmark query is reused directly. The similarity score must clear a minimum threshold; otherwise the app asks for a more specific or supported question.

### SQL safety

Before execution, SQL is parsed and constrained to:

- one read-only `SELECT` statement (including supported read-only set operations);
- known tables in the demo database;
- no writes, multiple statements, or unsupported database commands.

SQLite is also placed in query-only mode for execution. Results are capped at 200 rows. These safeguards reduce accidental modification risk; they do not make an LLM-generated query automatically correct or appropriate for a production database.

## Evaluation

### Churn demo run

One deterministic synthetic-data run selected Random Forest with approximately **0.742 ROC-AUC**. The example business assumptions produced an estimated **$5,250** savings and a threshold near **0.17**. These figures are illustrative and can change if the demo data, model, or assumptions change. They do not prove that a real retention campaign would achieve the assumed success rate.

### Text retrieval benchmark

The benchmark has 45 questions across nine intents. It removes each evaluated question from retrieval, finds its nearest remaining paraphrase, executes that example’s SQL, and compares the resulting columns and rows with the expected query’s results.

The observed local retrieval baseline was **64.4% result-set accuracy**. This measures the local retrieval matcher on the curated benchmark; it is **not** a hosted-LLM SQL-generation accuracy score. Use the OpenRouter mode and a separately designed held-out question set to evaluate a particular model.

## Optional OpenRouter setup

The local workflows work without a key. To enable LLM-generated SQL and LLM retention wording:

1. Create an OpenRouter API key in your OpenRouter account.
2. In Signal’s sidebar, paste it into **OpenRouter API key**. The field is masked.
3. Choose an OpenRouter model ID. The default is `openai/gpt-4o-mini`.
4. Select **OpenRouter · LLM** in SQL copilot when you want hosted SQL generation.

The key entered in the sidebar is used for the current Streamlit session and is not written into the project files. Do not paste keys into chat, commit them to source control, or put them in screenshots.

For local environment configuration, copy `.env.example` to `.env` and set:

```dotenv
OPENROUTER_API_KEY=your-key
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
```

Keep `.env` private; it is ignored by Git. An **HTTP 401 Unauthorized** response means OpenRouter rejected the credential. Check that the key is active, copied fully from OpenRouter, and has not been revoked. A different model may address a model-availability error, but it does not repair an invalid key.

## Project structure

```text
.
├── app.py                     # Streamlit pages, navigation, charts, and controls
├── portfolio/
│   ├── database.py            # SQLite schema and reproducible demo records
│   ├── churn.py               # SQL features, CV, calibration, costs, and SHAP
│   └── text_to_sql.py         # Retrieval, OpenRouter, validation, and benchmark
├── tests/
│   └── test_project.py        # Focused data, safety, and LLM integration tests
├── data/
│   └── portfolio.db           # Generated locally on first app run; not committed
├── requirements.txt
└── .env.example
```

## Limitations and production next steps

- **Synthetic data:** replace it with an approved, representative dataset and document the label window and feature cutoff.
- **Model validation:** use a time-based holdout, compare against simple baselines, inspect subgroup performance, and monitor drift.
- **Causal impact:** validate retention-offer effectiveness with an experiment; the current savings are scenario estimates, not measured uplift.
- **LLM quality:** evaluate generated SQL against a separately held-out question set and inspect errors, not only the retrieval benchmark.
- **Security and privacy:** use least-privilege database access, keep credentials in a secret manager, review every query policy, and avoid sending sensitive customer data to an external model.
- **Presentation deliverable:** savings are shown as an in-app business-impact metric; this project does not currently generate a separate PowerPoint slide deck.
- **Deployment:** Streamlit currently runs locally. A public deployment needs hosting, secret management, access control, and production data/security review.

For the detailed implementation, see [`app.py`](./app.py), [`portfolio/churn.py`](./portfolio/churn.py), [`portfolio/text_to_sql.py`](./portfolio/text_to_sql.py), and [`tests/test_project.py`](./tests/test_project.py).
