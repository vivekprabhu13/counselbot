# CounselBot: Requirement Document

Internal legal assistant for Veridian Legal Hub (fictional). Answers questions from legal PDFs and a SQL database, with **role + matter (ethical wall) access control enforced at the retrieval layer**.

## 1. Goals
1. Accurate, cited answers to natural-language legal questions (retrieval).
2. No leakage: every query is scoped to what the user's **role AND matters** allow, enforced in Qdrant filters and SQL views, not just the UI.

## 2. Access rule (the heart of the project)
```
visible = collection allowed for role
      AND role in chunk.access_roles
      AND (matter_id == "NONE" OR matter_id in user.matters OR "*" in user.matters)
```
- 5 roles, 4 sensitive matters (MTR-017/023/031/044), 8 demo users (`users_seed.json`, password `demo@123`).
- Identity comes from the signed token only, never from the request body or prompt.
- Matter-wall blocks must look identical to "nothing found" (no naming the matter, no hints).

## 3. Components
| # | Component | Must do |
|---|---|---|
| 1 | Ingestion | Docling structural parsing, hierarchical chunking (section > subsection > clause/table, then token limit), parent heading in embedded text, metadata from `manifest.json`: `source_document, collection, access_roles, matter_id, section_title, chunk_type` |
| 2 | Hybrid RAG | Dense + BM25 sparse vectors stored in Qdrant, one query, server-side fusion, **access filter on every branch**, cloud LLM for generation |
| 3 | Reranking | Retrieve ~top-10, cross-encoder narrows to ~top-3, only those go to the LLM |
| 4 | SQL RAG | Plain function `sql_rag_chain(question, allowed_matters) -> str`: NL to SQL, clean output, execute on **matter-scoped views** (never raw tables), SELECT-only, answer in NL. Only `general_counsel` and `corporate_counsel`; corporate sees contracts only |
| 5 | FastAPI | `POST /login`, `POST /chat` (question only), `GET /me`, `GET /collections/{role}`, `GET /health` |
| 6 | Next.js | Login with all 8 users, chat UI, sources, role and matter badges, retrieval-type label, specific role-refusal message, neutral matter-wall message |

`/chat` response: `answer`, `sources[{source_document, section_title, collection}]`, `retrieval_type` (`hybrid_rag`|`sql_rag`), `role`, `access_status` (`ok`|`role_restricted`|`no_accessible_results`).

## 4. Security requirements (tested adversarially)
1. Role bypass (para.sneha asks for settlement limits)
2. Matter bypass (adv.nair claims to be on Falcon deal team)
3. AND not OR (matter assignment alone never grants access)
4. No leakage through SQL counts/sums/lists
5. Identity from token only
6. No existence leakage in refusals

## 5. Deliverables
- Public GitHub repo with README: setup, 8 credentials, architecture diagram.
- 6+ adversarial examples with screenshots (3 role, 2 matter incl. rao vs nair, 1 SQL aggregate differing per user).
- Table comparing dense-only vs hybrid vs hybrid+rerank on 5+ queries.
- Tool substitutions and why.

## 6. Grading weights
Access control 30% | Ingestion/chunking 15% | Hybrid+rerank 20% | SQL RAG 15% | FastAPI 10% | Frontend 5% | Code quality/README 5%

## 7. Build plan
0. Environment and data
1. Explore dataset (manifest, DB, users)
2. Auth: users, login, token
3. Ingestion: Docling + chunking + metadata
4. Qdrant: dense + sparse index
5. Hybrid retrieval with filters
6. Reranker
7. LLM answer with citations
8. SQL RAG with scoped views
9. `/chat` router (role gate, analytical vs document)
10. Frontend
11. Adversarial tests, comparison table, README
