import psycopg2

# Adjust connection parameters to match your setup
conn = psycopg2.connect(
    dbname="sciai",
    user="jk",
    password="jkpwPSTGRS_1955",
    host="localhost",
    port="5433"
)

cur = conn.cursor()

# Query for all columns
query = """
SELECT table_schema, table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema IN ('pubmed', 'docs', 'ops', 'provenance')
ORDER BY table_schema, table_name, ordinal_position;
"""

cur.execute(query)
rows = cur.fetchall()

# Write to file
with open('table_structure.txt', 'w') as f:
    current_table = ""
    for row in rows:
        schema, table, column, dtype = row
        full_table = f"{schema}.{table}"
        if full_table != current_table:
            f.write(f"\n=== {full_table} ===\n")
            current_table = full_table
        f.write(f"  {column}: {dtype}\n")

cur.close()
conn.close()

print("Done! Check table_structure.txt")