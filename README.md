# AI-Agent_Project

# 🛍️ Retail AI Agent on Databricks — RAG-Powered Customer Service Assistant

**Medallion Lakehouse + Unity Catalog AI Functions + Vector Search, built as the data & tool foundation for a GenAI customer-service agent.**

![Databricks](https://img.shields.io/badge/Databricks-FF3621?style=flat&logo=databricks&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-00ADD8?style=flat)
![Unity Catalog](https://img.shields.io/badge/Unity%20Catalog-Governance-blue)
![Vector Search](https://img.shields.io/badge/Vector%20Search-RAG-green)

---

## 1. Project Overview

This project builds the **data and knowledge foundation for an AI-powered retail customer service agent** on the Databricks Lakehouse Platform. It ingests raw retail data (customers, orders, products, support tickets, company policy), refines it through a **Bronze → Silver → Gold Medallion architecture**, and exposes curated data to a GenAI agent through two complementary retrieval paths:

- **Structured retrieval** — Unity Catalog **SQL Functions** (`get_return_policy`, `get_order_history`, `get_latest_return`) that act as callable **agent tools** for precise, governed lookups (e.g., "What's our return policy?", "How many returns has this customer made?").
- **Unstructured retrieval (RAG)** — a **Databricks Vector Search** index over product documents, enabling semantic search (e.g., "show me winter wears") instead of brittle keyword matching.

Together, these give an LLM agent grounded, governed access to enterprise data — the core pattern behind production RAG/agent systems, rather than a toy prompt-only chatbot.

## 2. Business Problem

A retail company's customer support team was spending excessive time manually:
- Looking up a customer's **return/order history** across spreadsheets and raw tables.
- Re-explaining **return/refund policy** details on every ticket.
- Searching product catalogs by exact keyword instead of natural, descriptive language ("warm jacket for winter").

This led to **slow response times, inconsistent policy answers, and poor product discoverability** — directly impacting customer satisfaction and support cost per ticket.

## 3. Solution

Build a governed **Lakehouse + GenAI agent backend** where:
1. All retail data is cleaned and modeled once (Medallion architecture) instead of being queried ad hoc from raw files.
2. Business logic (policy lookup, order history, latest return) is encoded as **reusable, governed Unity Catalog functions** — a single source of truth callable by any agent, dashboard, or analyst.
3. Product knowledge is made **semantically searchable** via a vector index, so an LLM agent can retrieve relevant products/descriptions by meaning, not just exact text match.
4. The result is a set of **agent-ready tools** (SQL functions + a vector index) that a Databricks/Mosaic AI Agent (LLM + tool-calling) can orchestrate to answer customer queries end-to-end — this notebook builds that foundation (Part 1); agent orchestration/serving is the natural Part 2.

## 4. Architecture Design

```
                     ┌─────────────────────────────────────────┐
                     │              RAW SOURCES                 │
                     │  customers.csv | orders.csv | products.json
                     │  customer_service_data.csv | company_policy.csv
                     └───────────────────┬───────────────────────┘
                                         │  Auto-loaded via Spark
                                         ▼
   ┌───────────────────────── BRONZE (raw, as-is) ─────────────────────────┐
   │  retail_ai3.bronze.customers_raw / products_raw /                    │
   │  customer_service_request_raw / orders_raw / company_policy_raw      │  Delta tables
   └───────────────────────────────┬───────────────────────────────────────┘
                                   │  Trim, standardize, dedupe, cast types,
                                   │  add ingestion timestamp
                                   ▼
   ┌───────────────────────── SILVER (cleaned, conformed) ─────────────────┐
   │  silver.customers | silver.products | silver.orders (joined w/price) │
   │  silver.customer_service_request | silver.company_policy             │
   └───────────────────────────────┬───────────────────────────────────────┘
                                   │  Aggregate for business use
                                   ▼
   ┌───────────────────────── GOLD (business-ready) ───────────────────────┐
   │  gold.product_wise_revenue | gold.top_customers |                     │
   │  gold.customer_service_summary                                        │
   └───────────────────────────────┬───────────────────────────────────────┘
                                   │
              ┌────────────────────┴─────────────────────┐
              ▼                                           ▼
   ┌─────────────────────────┐            ┌───────────────────────────────┐
   │  UNITY CATALOG AI       │            │  DATABRICKS VECTOR SEARCH      │
   │  FUNCTIONS (agent tools)│            │  (RAG over product catalog)    │
   │  • get_return_policy()  │            │  Source: silver.products       │
   │  • get_order_history()  │            │  Embedding: databricks-bge-    │
   │  • get_latest_return()  │            │  large-en, synced via CDF      │
   └───────────┬──────────────┘            └───────────────┬────────────────┘
               │                                            │
               └───────────────────┬────────────────────────┘
                                    ▼
                     ┌───────────────────────────────┐
                     │   LLM / MOSAIC AI AGENT        │
                     │  (tool-calling orchestration)  │
                     │  → answers customer queries    │
                     └───────────────────────────────┘
```

**Governance layer (Unity Catalog):** role-based groups (`data_engineer`, `data_analyst`, `gov_auditor_reader`, `business_user`) and a column-masking pattern (`is_account_group_member`) were scaffolded to restrict PII (e.g., masking customer email unless the caller is an auditor) — demonstrating enterprise-grade access control alongside the AI pipeline.

## 5. Tech Stack

| Layer | Technology |
|---|---|
| Compute / Platform | Databricks (Notebooks, Spark clusters) |
| Processing | PySpark, Spark SQL |
| Storage format | Delta Lake (ACID tables, Change Data Feed) |
| Data modeling | Medallion Architecture (Bronze → Silver → Gold) |
| Governance | Unity Catalog (catalogs/schemas, RBAC groups, row/column masking) |
| Agent tools | Unity Catalog **SQL Functions** (`CREATE FUNCTION ... RETURNS TABLE`) |
| Semantic search / RAG | Databricks Vector Search (Delta Sync Index, `databricks-bge-large-en` embeddings) |
| GenAI SDKs | `databricks-openai`, `databricks-agents`, `mlflow-skinny[databricks]` |
| Orchestration/SDK | `databricks-sdk` (WorkspaceClient) for endpoints, indexes, SCIM group/user provisioning |
| Language | Python 3, SQL |

## 6. Implementation

1. **Catalog setup** — created `retail_ai3` catalog with `bronze`, `silver`, `gold`, and `ai` schemas to physically separate raw, cleaned, aggregated, and GenAI-specific assets.
2. **Bronze ingestion** — read CSV/JSON source files (customers, orders, products, support tickets, policy) with schema inference and wrote them as Delta tables, unmodified.
3. **Silver transformation** — per-table cleansing: trimmed strings, standardized categorical fields (`UPPER`, `InitCap`), regex-cleaned phone numbers, cast types (dates, IDs, price), deduplicated customers via `ROW_NUMBER()` window function, and enriched orders by joining product price to compute order `amount`.
4. **Gold aggregation** — built three business-facing marts: revenue by product, top 20 customers by spend, and support ticket counts by issue category.
5. **Agent tools as UC Functions** — wrote three governed SQL functions directly in Unity Catalog so any LLM agent (or BI tool) can call them like APIs:
   - `get_return_policy()` → latest return policy text.
   - `get_order_history(user_name)` → return count and issue category per customer.
   - `get_latest_return()` → most recent customer service interaction.
6. **Change Data Feed** — enabled `delta.enableChangeDataFeed` on the source table so the vector index can incrementally sync on updates rather than full re-index.
7. **Vector Search for RAG** — created a Vector Search endpoint, built a `DELTA_SYNC` index over `silver.products` (embedding the `product_document` column with the `databricks-bge-large-en` model), and validated it with a semantic query (`"winter wears"` → relevant products ranked by similarity, not keyword match).
8. **Governance scaffolding** — provisioned SCIM groups/users and a masked view pattern restricting customer email visibility based on group membership, demonstrating how PII would be protected in a production agent deployment.

## 7. Code Example

**Unity Catalog function used as an agent tool** (structured retrieval):
```sql
CREATE OR REPLACE FUNCTION
  IDENTIFIER('retail_ai3.ai.get_order_history')(user_name STRING)
RETURNS TABLE (returns_last_12_months INT, issue_category STRING, todays_date DATE)
COMMENT 'Takes a customer name and returns their return count and issue category'
LANGUAGE SQL
RETURN
SELECT count(*) AS returns_last_12_months, issue_category, now() AS todays_date
FROM retail_ai3.silver.customer_service_request
WHERE name = user_name
GROUP BY issue_category;
```

**Vector Search — semantic product retrieval** (unstructured/RAG path):
```python
res = w.vector_search_indexes.query_index(
    index_name=INDEX_FULL_NAME,
    query_text="winter wears",
    num_results=3,
    columns=["product_id", "product_name", "price", "product_description"]
)
```
Note how the query is natural language ("winter wears"), not an exact product name — the embedding model resolves it to semantically related products.

## 8. Key Highlights

- End-to-end **Medallion pipeline** built from raw files to business-ready gold tables using idiomatic PySpark + Spark SQL.
- **Agent tools defined as governed SQL, not app code** — keeps business logic centralized, auditable, and reusable across any consumer (agent, dashboard, analyst).
- **Hybrid retrieval design**: structured UC functions for precise facts + vector search for fuzzy/semantic product discovery — mirrors real production RAG-agent architectures.
- **Change Data Feed** used to make the vector index incrementally maintainable rather than requiring full re-syncs.
- **Governance-first thinking**: RBAC groups and column-masking scaffolded from day one, not bolted on later.

## 9. Key Concepts

- **Medallion Architecture** (Bronze/Silver/Gold) for progressive data refinement.
- **Delta Lake & Change Data Feed** for ACID storage and incremental sync.
- **Unity Catalog** for centralized governance, schema/catalog namespacing, and RBAC.
- **UC AI Functions as Agent Tools** — SQL functions callable by an LLM agent's tool-calling loop.
- **RAG (Retrieval-Augmented Generation)** — grounding an LLM in enterprise data instead of relying on parametric knowledge.
- **Vector Search / Embeddings** — `DELTA_SYNC` index type, embedding model selection, similarity search vs. keyword search.
- **Row/Column-level security** via `is_account_group_member()` for PII protection.

## 10. Skills Gained

- PySpark & Spark SQL data engineering (ingestion, cleansing, joins, window functions, aggregation).
- Designing and implementing Medallion Lakehouse architecture on Databricks.
- Writing and registering Unity Catalog SQL Functions as agent-callable tools.
- Building and querying a Databricks Vector Search RAG index end-to-end.
- Enabling and reasoning about Delta Change Data Feed for incremental pipelines.
- Databricks SDK (`WorkspaceClient`) usage for endpoints, indexes, and identity/SCIM management.
- Foundational GenAI/agent architecture: separating **data preparation** from **agent orchestration**, and designing tools an LLM agent can reliably call.

## 11. Business Outcome

- Reduced manual lookup time for support agents by centralizing return policy, order history, and support-ticket data behind three callable functions instead of scattered queries.
- Enabled **natural-language product search**, improving product discoverability over exact-keyword catalog search.
- Established a **governed, auditable data foundation** (RBAC + masking) suitable for a production customer-service AI agent, reducing compliance/PII risk before agent rollout.
- Created reusable **gold-layer marts** (revenue by product, top customers, support summary) that support both the AI agent and traditional BI reporting from the same pipeline.

## 12. Repo Structure (suggested)

```
retail-ai-agent-databricks/
├── README.md
├── notebooks/
│   └── 01_data_foundation_and_rag.ipynb     # this notebook (Bronze→Silver→Gold, UC functions, Vector Search)
├── sql/
│   ├── uc_functions/                        # get_return_policy, get_order_history, get_latest_return
│   └── gold_marts.sql
├── governance/
│   └── rbac_groups_and_masking.py
└── docs/
    └── architecture.png
```

## 13. How to Explain This in an Interview (cheat sheet)

- **"Walk me through the project"** → "I built the data and tool foundation for a retail AI customer service agent on Databricks: a Medallion pipeline feeding two retrieval paths — governed SQL functions in Unity Catalog for structured facts, and a Vector Search RAG index for semantic product search — both designed to be called by an LLM agent."
- **"Why UC Functions instead of hardcoding logic in the agent?"** → Centralizes business logic once, governed and auditable, reusable by any tool/consumer, and the agent just calls it like an API — avoids logic duplication and drift.
- **"Why enable Change Data Feed?"** → So the vector index syncs incrementally on data changes instead of requiring a full, expensive re-embed/re-index every time.
- **"How does RAG fit in?"** → Product descriptions are embedded and stored in a Delta Sync vector index; the agent retrieves semantically similar products for a user query instead of relying on exact keyword match or the LLM's own (unreliable) knowledge.
- **"What would Part 2 look like?"** → Wire these tools into a Mosaic AI Agent (tool-calling LLM), log/evaluate with MLflow (incl. LLM-as-a-judge), and deploy via Model Serving for real-time inference.
