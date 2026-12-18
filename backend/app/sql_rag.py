import os
import re
import sqlite3
from datetime import date
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DB_PATH = ROOT / "data" / "veridian_legal_dataset" / "veridian_legal.db"
#GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_ROWS = 100                       # most result rows we pass back to the LLM
NOT_AVAILABLE = "NOT_AVAILABLE"      # question needs a table this user can't query
FAILED_MESSAGE = "I couldn't work that out from the database. Please rephrase the question."


# ---------------------------------------------------------------------------
# The ethical wall: a throwaway in-memory database that contains ONLY the rows
# this user may see. Hidden rows don't exist here, so no query can count them.
# ---------------------------------------------------------------------------
def build_scoped_db(allowed_matters: list[str], tables=("contracts_register",)) -> sqlite3.Connection:
    source = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    scoped = sqlite3.connect(":memory:")

    for table in tables:              # table names come from our code, never from the user
        create_sql = source.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()[0]
        scoped.execute(create_sql)

        if "*" in allowed_matters:    # general counsel: all matters
            rows = source.execute(f"SELECT * FROM {table}").fetchall()
        else:                         # NONE rows plus the user's own matters
            visible = ["NONE", *allowed_matters]
            marks = ",".join("?" * len(visible))
            rows = source.execute(
                f"SELECT * FROM {table} WHERE matter_id IN ({marks})", visible
            ).fetchall()

        if rows:
            marks = ",".join("?" * len(rows[0]))
            scoped.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)

    scoped.commit()
    source.close()
    return scoped


# ---------------------------------------------------------------------------
# Describe the scoped tables to the LLM. The sample values are read from the
# scoped database, so they can't reveal anything hidden.
# ---------------------------------------------------------------------------
def describe_schema(db: sqlite3.Connection, tables) -> str:
    value_columns = {"status", "contract_type", "business_unit", "risk_tier",
                     "our_role", "case_type", "exposure_category"}
    parts = []
    for table in tables:
        create_sql = db.execute(
            "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
        ).fetchone()[0]
        lines = [create_sql]
        for column in db.execute(f"PRAGMA table_info({table})").fetchall():
            name = column[1]
            if name in value_columns:
                values = [r[0] for r in db.execute(f"SELECT DISTINCT {name} FROM {table}")]
                lines.append(f"-- {name} values: {values}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Prompt 1: question -> SQL
# ---------------------------------------------------------------------------
SQL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You write SQLite queries for a legal department.
Today's date is {today}. Dates are TEXT in YYYY-MM-DD format.
Money columns are in Indian rupees LAKH (1 crore = 100 lakh).
"Next quarter" means the next calendar quarter after today's.

You may use ONLY these tables:
{schema}

Reply with one SQLite SELECT statement and nothing else.
If the question needs data that is not in these tables, reply with exactly NOT_AVAILABLE."""),
    ("human", "{question}"),
])

# ---------------------------------------------------------------------------
# Prompt 2: result -> natural-language answer
# ---------------------------------------------------------------------------
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are CounselBot. Answer using ONLY the SQL result.
Money values are in rupees lakh (1 crore = 100 lakh); state the unit.
Always reply in complete English sentences; never reply with a bare number or raw rows.
When listing several records, use a bullet list with one record per line.
Be brief. Do not mention SQL, filters, matters or restrictions."""),
    ("human", "Question: {question}\nQuery used: {sql}\nResult columns: {columns}\n"
              "Result rows: {rows}\n{note}\nAnswer:"),
])


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    return ChatGroq(model=GROQ_MODEL, temperature=0, max_retries=2)


# ---------------------------------------------------------------------------
# Keep only the SQL from the LLM's reply (it may add fences or chat).
# ---------------------------------------------------------------------------
def clean_sql(raw: str) -> str:
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    text = fenced.group(1) if fenced else raw
    text = text.split("SQLQuery:")[-1]
    start = re.search(r"^\s*(select|with)\b", text, re.IGNORECASE | re.MULTILINE)
    if start:
        text = text[start.start():]
    return text.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------
# Read-only guard. SQLite itself asks this function about every action in the
# query, so anything other than reading is refused.
# ---------------------------------------------------------------------------
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def only_reads(action, *_):
    return sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY


def run_select(db: sqlite3.Connection, sql: str):
    """Run one SELECT. Raises ValueError or sqlite3.Error for anything else."""
    if not re.match(r"(select|with)\b", sql, re.IGNORECASE):
        raise ValueError("Only SELECT statements are allowed")
    db.set_authorizer(only_reads)
    cursor = db.execute(sql)          # execute() also refuses multiple statements
    columns = [c[0] for c in cursor.description]
    return columns, cursor.fetchmany(MAX_ROWS + 1)


# ---------------------------------------------------------------------------
# The chain. allowed_matters and tables are decided server-side from the token.
# The default is the smaller access: contracts only.
# ---------------------------------------------------------------------------
def sql_rag_chain(question: str, allowed_matters: list[str], tables=("contracts_register",)) -> str:
    db = build_scoped_db(allowed_matters, tables)
    try:
        # 1. question -> SQL
        raw = (SQL_PROMPT | get_llm()).invoke({
            "today": date.today().isoformat(),
            "schema": describe_schema(db, tables),
            "question": question,
        }).content
        if NOT_AVAILABLE in raw:
            return NOT_AVAILABLE

        # 2. clean, check, execute
        sql = clean_sql(raw)
        print(f"[debug] SQL: {sql}")
        try:
            columns, rows = run_select(db, sql)
        except (ValueError, sqlite3.Error) as error:
            print(f"[debug] rejected: {error}")
            return FAILED_MESSAGE

        # 3. result -> answer
        note = ""
        if len(rows) > MAX_ROWS:
            rows = rows[:MAX_ROWS]
            note = f"Only the first {MAX_ROWS} rows are shown; say the list is partial."
        return (ANSWER_PROMPT | get_llm()).invoke({
            "question": question, "sql": sql, "columns": columns,
            "rows": rows, "note": note,
        }).content.strip()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Manual test, run from the backend folder:  python -m app.sql_rag
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    BOTH = ("contracts_register", "litigation_cases")

    print("--- visible contract counts")
    for user, matters in [("adv.nair", ["MTR-031"]), ("adv.rao", ["MTR-017"]),
                          ("gc.sharma", ["*"]), ("no matters", [])]:
        db = build_scoped_db(matters)
        print(user, db.execute("SELECT COUNT(*) FROM contracts_register").fetchone()[0])

    cases = [
        ("adv.nair", ["MTR-031"], ("contracts_register",), "How many contracts do we have?"),
        ("adv.rao", ["MTR-017"], ("contracts_register",), "How many contracts do we have?"),
        ("gc.sharma", ["*"], BOTH, "What is the total claim amount in open cases where we are the defendant?"),
        ("gc.sharma", ["*"], BOTH, "Which contracts expire next quarter?"),
        ("adv.rao", ["MTR-017"], ("contracts_register",), "How many litigation cases are open?"),
    ]
    for user, matters, tables, question in cases:
        print(f"\n=== {user} | {question}")
        print(sql_rag_chain(question, matters, tables))