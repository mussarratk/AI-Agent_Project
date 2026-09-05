# AI-Agent_Project

# 🛍️ Retail Agentic AI on Databricks — Automated Customer Refund Resolution (RAG + Governed Tool-Calling)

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

<details>
---
  
## 13. How to Explain This in an Interview (cheat sheet)

- **"Walk me through the project"** → "I built the data and tool foundation for a retail AI customer service agent on Databricks: a Medallion pipeline feeding two retrieval paths — governed SQL functions in Unity Catalog for structured facts, and a Vector Search RAG index for semantic product search — both designed to be called by an LLM agent."
- **"Why UC Functions instead of hardcoding logic in the agent?"** → Centralizes business logic once, governed and auditable, reusable by any tool/consumer, and the agent just calls it like an API — avoids logic duplication and drift.
- **"Why enable Change Data Feed?"** → So the vector index syncs incrementally on data changes instead of requiring a full, expensive re-embed/re-index every time.
- **"How does RAG fit in?"** → Product descriptions are embedded and stored in a Delta Sync vector index; the agent retrieves semantically similar products for a user query instead of relying on exact keyword match or the LLM's own (unreliable) knowledge.
- **"What would Part 2 look like?"** → Wire these tools into a Mosaic AI Agent (tool-calling LLM), log/evaluate with MLflow (incl. LLM-as-a-judge), and deploy via Model Serving for real-time inference.

---
# Interview Q&A — Retail AI Agent on Databricks

Strategic question bank an expert interviewer (Data Engineer / GenAI Engineer panel) would likely ask about this project, with conversational-style answers you can practice out loud. Grouped by theme, roughly in the order a real interview tends to flow: architecture → data engineering → governance → GenAI/RAG → trade-offs → wrap-up.

---

## A. Project framing (opening questions)

**Q1. Walk me through this project in 2 minutes.**
"I built the data and tool foundation for a retail customer service AI agent on Databricks. Raw customer, order, product, and support-ticket data flows through a Medallion pipeline — Bronze for raw ingestion, Silver for cleaned and conformed data, Gold for business-ready aggregates. On top of that, I exposed two retrieval paths an LLM agent can use: Unity Catalog SQL functions for precise structured lookups — like return policy or a customer's order history — and a Vector Search index over the product catalog for semantic search, so the agent can answer things like 'show me winter wear' without exact keyword matches. The goal was to give an agent governed, reliable access to enterprise data rather than letting it hallucinate answers."

**Q2. What business problem does this solve?**
"Support agents were manually cross-referencing spreadsheets to answer repetitive questions — return policy, a customer's history, product lookups. That's slow and inconsistent. Centralizing that logic as governed, callable functions and a semantic index means both a human agent and an AI agent can get the same accurate answer instantly, and it's auditable since it all lives in Unity Catalog."

**Q3. What's your role vs. what would a 'Part 2' look like?**
"This is the data/tool layer — the pipeline and the retrieval mechanisms an agent depends on. Part 2 would be wiring an LLM into a tool-calling loop that decides when to call `get_order_history` vs. when to query the vector index, then evaluating and serving that agent with MLflow and Model Serving. I scoped this project around the foundation because that's where most production RAG systems actually fail — bad or ungoverned data — not the LLM prompt itself."

---

## B. Architecture & design choices ("why this, not that")

**Q4. Why did you use a Medallion architecture instead of just querying the raw CSVs directly?**
"Raw CSVs are inconsistent — duplicate customers, untrimmed strings, inconsistent casing on categories, wrong types. If I let the agent or analysts query that directly, every consumer has to redo the same cleaning, and answers can silently differ. Medallion gives you one place where cleaning happens once — Silver — and one place for business aggregates — Gold — so everything downstream, including the agent's tools, reads from a single trusted version of the truth."

**Q5. Couldn't you have skipped Bronze and gone straight from raw files to Silver?**
"You could for a toy example, but keeping Bronze as an immutable, as-ingested copy matters in production — it's your reprocessing safety net. If a transformation bug corrupts Silver, you re-run from Bronze instead of re-pulling from source systems, which may not even have the same data anymore. It's cheap insurance."

**Q6. Why Delta Lake instead of plain Parquet?**
"Delta gives me ACID transactions, schema enforcement, and — critically for this project — Change Data Feed, which lets the Vector Search index sync incrementally instead of a full re-embed every time the product table changes. Plain Parquet doesn't give you transactional guarantees or change tracking out of the box."

**Q7. Why did you choose Unity Catalog SQL functions as 'agent tools' instead of just writing Python functions in the agent's code?**
"Because the logic should live with the data, not with any one agent implementation. If I hardcode `get_return_policy` in Python inside an agent script, only that agent can use it, and if the policy logic changes I have to redeploy code. As a UC function, it's governed, versioned, permissioned, and callable by any consumer — an LLM agent, a BI dashboard, another notebook — through the same governed interface. It also means access control and auditing come for free from Unity Catalog instead of me building it myself."

**Q8. When would you NOT use a UC function as a tool, and use something else instead?**
"UC functions are great for deterministic, structured lookups — anything expressible as SQL against governed tables. They're the wrong tool when the task needs external API calls, complex Python logic, or unstructured retrieval — that's where you'd use a Python-based agent tool, or in this case, Vector Search for the unstructured product knowledge."

---

## C. Data engineering depth

**Q9. How did you handle duplicate customers in Silver?**
"I used a window function — `ROW_NUMBER()` partitioned by `customer_id`, ordered deterministically — and kept only `rn = 1`. That's a standard dedup pattern in Spark when you don't have a reliable 'latest record wins' timestamp to sort by; here it's about picking one canonical row per customer id."

**Q10. Why cast and standardize fields like `issue_category` to uppercase and `status` to InitCap in Silver rather than leaving it as-is?**
"Source systems are inconsistent — 'return', 'Return', 'RETURN' would all be different values to a `GROUP BY` or a filter, which breaks both my Gold aggregates and the agent's lookups. Standardizing casing at the Silver layer means every downstream consumer, including the UC functions, gets consistent categorical values without having to normalize themselves."

**Q11. How did you compute order revenue, and why join at Silver rather than storing price directly on the orders table?**
"Orders only carry `product_id` and `quantity`; price lives on the product dimension. I joined Silver orders to Silver products on `product_id` and multiplied `quantity * price` to get `amount`. Keeping price on the product table — not duplicated onto every order row — avoids stale-price bugs if a price changes; the join always reflects the price as understood at query time in this design, so in a real production version I'd actually snapshot price-at-order-time to avoid retroactively changing historical revenue — that's a known limitation I'd improve next."

**Q12. What's the difference between what you built in Silver vs. Gold?**
"Silver is entity-grained and cleaned — one row per customer, one row per order — still fairly close to source grain. Gold is aggregated and business-question-shaped: revenue per product, top 20 customers by spend, ticket counts by issue category. Silver answers 'what happened,' Gold answers 'what does leadership/BI actually want to look at.'"

**Q13. Why enable Change Data Feed specifically on the products table?**
"Because that's the table feeding the Vector Search index. Without CDF, updating the index after a product catalog change means a full re-sync — expensive and slow as the catalog grows. With CDF, Vector Search can pick up just the inserted/updated/deleted rows, which is the difference between an index that scales and one that doesn't."

---

## D. Governance & security

**Q14. Why did you set up RBAC groups and a masking view instead of just giving everyone the same access?**
"Different consumers need different visibility — an auditor may need the real customer email for compliance, while a business user or an agent answering generic queries shouldn't see raw PII. I modeled that with SCIM groups (`data_engineer`, `data_analyst`, `gov_auditor_reader`, `business_user`) and a masked view using `is_account_group_member()`, so the same underlying table serves different consumers differently based on who's asking — governed centrally in Unity Catalog rather than trusting every application to enforce it correctly."

**Q15. What's the risk if you skip that kind of masking in an AI agent system specifically?**
"An LLM agent with unrestricted table access can be prompted into leaking PII in a response — 'what's this customer's email' — even if that wasn't the intended use case. Masking at the data layer means even if the agent's prompt guardrails fail, the underlying data access itself is still restricted. Defense in depth, not just relying on the LLM to behave."

---

## E. RAG / Vector Search (expect the deepest questions here)

**Q16. What is RAG, in your own words, and why does this project need it?**
"RAG means the model retrieves relevant facts from your own data at query time and grounds its answer in that, instead of relying purely on what it memorized during training. Here, product descriptions are business-specific and change over time — an LLM was never trained on this exact catalog — so RAG lets the agent answer 'do you have anything for winter' accurately instead of guessing or hallucinating a product that doesn't exist."

**Q17. Why Vector Search instead of just a SQL `LIKE '%winter%'` filter on the product table?**
"Keyword filters only match exact substrings — 'winter wears' wouldn't match a product described as 'insulated jacket for cold weather' even though it's exactly what the customer wants. Vector Search embeds text into a numeric space where semantically similar meanings sit close together, so it retrieves by meaning, not by exact words. That's the difference between lexical and semantic search."

**Q18. Why did you choose `databricks-bge-large-en` as the embedding model?**
"It's a strong general-purpose English embedding model natively available as a Databricks Foundation Model endpoint — no separate hosting needed, and it integrates directly with Vector Search's Delta Sync index. For a retail product catalog in English, that's a solid default; if this were multilingual or a specialized domain like legal or medical text, I'd evaluate a domain-specific or multilingual embedding model instead."

**Q19. What's a Delta Sync index, and why TRIGGERED instead of continuous sync?**
"A Delta Sync index keeps the vector index automatically in sync with a source Delta table, using CDF under the hood. I used TRIGGERED sync — you sync on demand or on a schedule — rather than CONTINUOUS, which streams updates constantly. For a product catalog that doesn't change every second, triggered sync is cheaper and simpler; continuous makes more sense for something like live inventory or pricing that needs near-real-time freshness."

**Q20. What column did you embed, and why not embed every column?**
"I embedded `product_document` — a composed text field meant to represent the product richly — rather than, say, `price`, which is numeric and not semantically meaningful for embedding. You embed the column(s) that carry the natural-language meaning you want to search on, and keep structured columns like price and product_id as metadata you retrieve alongside the match, not as part of the embedding itself."

**Q21. How would you evaluate whether your RAG retrieval is actually any good?**
"I'd track retrieval metrics like recall@k against a labeled set of query-to-relevant-product pairs, and for the end-to-end agent, I'd use MLflow's LLM-as-a-judge to evaluate whether the generated answer is faithful to what was retrieved — not just whether retrieval looks plausible by eye. That's part of what I'd build out in a Part 2 MLOps/evaluation phase."

**Q22. What's the difference between the UC functions and the vector index — why do you need both?**
"They answer different kinds of questions. UC functions are for precise, structured facts that live in a table and have one correct answer — 'what is our return policy,' 'how many returns has this customer made.' Vector Search is for fuzzy, descriptive, or exploratory queries where there's no exact-match field — 'find me something warm.' A production agent needs both: structured tools for facts, semantic search for discovery. That hybrid pattern is basically the standard architecture for enterprise RAG agents today."

---

## F. Trade-offs, failure modes, and 'what would you do differently'

**Q23. What's a weakness or shortcut in this current design, and how would you fix it in production?**
"Two things I'd call out honestly: first, order amount is computed by joining current product price rather than snapshotting price-at-time-of-order, which would misstate historical revenue if prices change — I'd add a price-effective-date design. Second, the RBAC/masking piece was scaffolded but not fully wired into every table — in production I'd apply masking consistently across all PII-bearing tables the agent can reach, not just customers."

**Q24. How would this scale if the product catalog went from thousands to millions of rows?**
"The Medallion pipeline itself scales with Spark natively. For Vector Search specifically, I'd move from TRIGGERED to a scheduled or CONTINUOUS sync depending on freshness needs, watch index endpoint sizing, and likely partition/optimize the underlying Delta table. I'd also reconsider embedding model latency and batch embedding cost at that volume."

**Q25. If the agent gives a wrong answer in production, how would you debug whether it's a data problem or a model problem?**
"I'd trace it end-to-end: first check what the UC function or vector search actually returned for that query — if the retrieved data itself is wrong or stale, it's a data/pipeline issue, fixable in Silver/Gold or the sync. If retrieval was correct but the final answer misrepresents it, that's a generation/prompting issue on the LLM side. Separating retrieval from generation in the architecture is exactly what makes that kind of debugging possible — it's why I didn't just dump everything into one black-box prompt."

**Q26. Why build this on Databricks specifically, instead of, say, a vector DB like Pinecone plus a separate warehouse?**
"Because the data, governance, transformation, and retrieval all live in one platform with one security model — Unity Catalog governs the tables and the vector index consistently, and CDF keeps them in sync without extra glue infrastructure. A separate vector DB works too, but then you're managing sync pipelines and a second permissions model yourself. For an enterprise setting where governance matters as much as retrieval quality, keeping it unified was the deciding factor."

---

## G. Rapid-fire concept checks (likely quick-fire round)

| Question | One-line answer |
|---|---|
| What's the Medallion architecture in one sentence? | Progressive data refinement — raw → cleaned → business-ready — through Bronze, Silver, Gold layers. |
| What does Unity Catalog give you that a plain Hive Metastore doesn't? | Centralized governance across catalogs/schemas, fine-grained RBAC, column masking, and audit logging in one place. |
| What is Change Data Feed? | A Delta Lake feature that exposes row-level inserts/updates/deletes so downstream systems can sync incrementally instead of re-reading everything. |
| Structured vs. unstructured retrieval — give one example of each from this project. | Structured: `get_order_history()` SQL function. Unstructured: Vector Search over product descriptions. |
| What does "grounding" mean in a RAG context? | Basing the LLM's answer on retrieved, verifiable data rather than the model's own memorized parameters. |
| Why does embedding model choice matter? | It determines retrieval quality — the wrong embedding model for your domain/language means semantically relevant results get missed. |

---

### How to use this doc
Read each section once, then close it and answer out loud from memory — the goal is to sound like you're explaining your own decisions, not reciting a script. The "why this, not that" and "what would you do differently" sections are where senior interviewers dig hardest, so those are worth rehearsing most.
  
</details>
---


