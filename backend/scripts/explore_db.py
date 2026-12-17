import sqlite3

DB_PATH = "data/veridian_legal_dataset/veridian_legal.db"

# mode=ro opens the database read-only, so it can't be changed by accident
conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

# sqlite_master is SQLite's built-in catalogue of tables
tables = conn.execute(
    "SELECT name, sql FROM sqlite_master WHERE type = 'table'"
).fetchall()

for name, create_sql in tables:
    print(f"\n===== {name} =====")
    print(create_sql)

    print("\nRows per matter_id:")
    query = f"SELECT matter_id, COUNT(*) FROM {name} GROUP BY matter_id"
    for matter_id, count in conn.execute(query):
        print(f"  {matter_id}: {count}")

    print("\nStatus values:")
    for (status,) in conn.execute(f"SELECT DISTINCT status FROM {name}"):
        print(f"  {status}")

    print("\nSample rows:")
    for row in conn.execute(f"SELECT * FROM {name} LIMIT 3"):
        print(f"  {row}")

conn.close()