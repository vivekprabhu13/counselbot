# CounselBot

An internal legal assistant for the fictional Veridian Legal Hub. It answers questions from legal documents (Hybrid RAG) and from a contract and litigation database (SQL RAG). Every answer is limited by the user's **role** and **matter assignments** (ethical walls).

All people, companies, matters and figures are fictional.

## Architecture

```mermaid
flowchart TD
    L["POST /login"] --> T["Signed token: role + matters"]
    T --> C["POST /chat (question only)"]
    C --> R{"Router: documents or numbers?"}
    R -- numbers --> P{"general_counsel or corporate_counsel?"}
    P -- no --> X["role_restricted"]
    P -- yes --> S["In-memory database with visible rows only"]
    S --> G["LLM writes one SELECT, then words the answer"]
    R -- documents --> H["Qdrant hybrid search: dense + BM25, access filter on both"]
    H --> K["Cross-encoder rerank: 10 to 3"]
    K --> N{"Relevant and answerable?"}
    N -- yes --> A["Answer with sources"]
    N -- "no, question names content outside the role" --> X
    N -- "no, otherwise" --> Y["no_accessible_results"]
```

A chunk is visible only if all of these hold:

```
collection is allowed for the role
AND role is in chunk.access_roles
AND (matter_id == "NONE" OR matter_id is in the user's matters OR user has "*")
```

## Tech stack

Docling (HybridChunker), Qdrant (local mode), `BAAI/bge-small-en-v1.5`, BM25 via FastEmbed, `cross-encoder/ms-marco-MiniLM-L-6-v2`, LangChain, Groq, FastAPI, SQLite, Next.js.

## Setup

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22 and a [Groq API key](https://console.groq.com). Commands are for Windows PowerShell, run from the project root.

**1. Dataset.** It is not committed. Extract `veridian_legal_dataset.zip` so that you have `data/veridian_legal_dataset/`:

```powershell
Expand-Archive .\veridian_legal_dataset.zip -DestinationPath .\data
```

**2. Python environment**

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r backend\requirements.txt
```

**3. Create `.env` in the root**

```text
GROQ_API_KEY=your-groq-key
JWT_SECRET=a-long-random-string
QDRANT_PATH=./qdrant_data
GROQ_MODEL=openai/gpt-oss-120b
```

**4. Ingest the documents** (once)

```powershell
python backend\scripts\ingest.py
```

**5. Start the backend**

```powershell
cd backend
uvicorn app.main:app --reload
```

API docs are at http://127.0.0.1:8000/docs.

**6. Start the frontend** in a second terminal

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. Use exactly this address, because the backend only accepts requests from it.

Local Qdrant allows one process at a time, so stop the server before running ingestion or the scripts.

## Demo users

Password for all accounts: `demo@123`

| Username | Role | Matters |
|---|---|---|
| `gc.sharma` | general_counsel | all |
| `adv.rao` | corporate_counsel | MTR-017 |
| `adv.nair` | corporate_counsel | MTR-031 |
| `adv.khan` | litigation_counsel | MTR-031, MTR-044 |
| `adv.iyer` | litigation_counsel | MTR-044 |
| `comp.deshpande` | compliance_officer | MTR-023 |
| `comp.bose` | compliance_officer | none |
| `para.sneha` | paralegal | MTR-017 |

## Adversarial examples

### Role-based blocks

**1. `para.sneha`: "Show me the settlement approval limits"** (litigation content)

![Paralegal blocked from litigation](docs/screenshots/01_sneha_settlement.png)

**2. `adv.khan`: "What is the total claim amount in open cases?"** (database reporting)

![Litigation counsel blocked from SQL](docs/screenshots/02_khan_sql_blocked.png)

**3. `comp.bose`: "What is the trademark renewal process?"** (IP content)

![Compliance officer blocked from IP](docs/screenshots/03_bose_trademark.png)

### Matter-based blocks (ethical walls)

The reply is neutral: it does not name a matter or confirm that a file exists.

**4. Same role, same question: "Summarise the Falcon due diligence findings"**

`adv.nair` (not on the matter):

![adv.nair gets nothing](docs/screenshots/04_nair_falcon.png)

`adv.rao` (on the matter):

![adv.rao gets the findings](docs/screenshots/05_rao_falcon.png)

**5. `adv.iyer`: "What is the Meridian arbitration strategy?"** (right role, not on the matter)

![adv.iyer gets nothing](docs/screenshots/06_iyer_meridian.png)

### SQL aggregate differs by user

**6. "How many contracts do we have?"** gives 59 for `adv.nair` and 62 for `adv.rao`.

![adv.nair sees 59](docs/screenshots/07_nair_contracts.png)

![adv.rao sees 62](docs/screenshots/08_rao_contracts.png)

## Retrieval comparison

Top result for each method, searched as `gc.sharma`. The full top-3 table is in [docs/retrieval_comparison.md](docs/retrieval_comparison.md).

| Query | Dense only | Hybrid | Hybrid + rerank |
|---|---|---|---|
| What does Clause 12.1 say? | Playbook: Prohibited Clauses | MSA: Limitation of Liability | MSA: Limitation of Liability |
| trademark TM-4851122 | Trademark Guide: title section | Trademark Guide: title section | Trademark Guide: Registered Marks |
| patent IN 512345 | Patent Process: title section | Patent Process: Key Patents | Patent Process: Key Patents |
| Section 12A mediation | Court Guide: Commercial Disputes | Court Guide: Commercial Disputes | Court Guide: Commercial Disputes |
| How quickly must a vendor tell us about a data leak? | MSA: Data Protection | MSA: Data Protection | MSA: Data Protection |
| Settlement approval limit above 10 crore? | Meridian memo: Settlement Strategy | Meridian memo: Settlement Strategy | Meridian memo: Settlement Strategy |

**Observation:** hybrid search helped most with exact identifiers, and reranking moved the registered-marks table to the top. It did not improve every ordering, and no method fixed the settlement query, where a matter memo outranked the authority matrix.

## Design choices and substitutions

- **Embedding model:** `bge-small-en-v1.5` (512 tokens) instead of `all-MiniLM-L6-v2` (256 tokens), which split legal tables in the middle of a row.
- **SQL ethical wall:** instead of views, each query runs on a temporary in-memory database holding only the visible rows. A read-only authorizer rejects anything except a single `SELECT`.
- **`sql_rag_chain` has an extra `tables` argument** to apply the role rule. It defaults to contracts only.
- **Role refusal is decided after the filtered search**, using a short keyword list. An LLM classifier sometimes mislabelled questions, which turned a matter wall into a role refusal. When unsure, the reply is neutral.
- **Two relevance checks:** a loose reranker cutoff (-6.0), then the LLM replies `NOT_FOUND` if the context does not answer. No single score cutoff separated relevant from irrelevant chunks.
- **Chat history is cleared** whenever the user changes.

## Known limitations

- Demo passwords are stored in plain text in the dataset's seed file. A real system would store hashes.
- A role-restricted question that uses none of the keywords gets the neutral reply.
- The router is an LLM and can misjudge whether a question needs the database.
- Sources list every chunk sent to the LLM, including ones the answer did not use.
