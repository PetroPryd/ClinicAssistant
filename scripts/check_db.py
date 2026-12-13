"""Step 1 check: can Python reach Postgres, and is pgvector installed?"""
import os

import psycopg
from dotenv import load_dotenv

load_dotenv()

conninfo = (
    f"host=localhost port={os.environ['POSTGRES_PORT']} "
    f"dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)

with psycopg.connect(conninfo) as conn:
    pg_version = conn.execute("SHOW server_version").fetchone()[0]
    print(f"Connected. PostgreSQL {pg_version}")

    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if row is None:
        raise SystemExit(
            "pgvector is NOT installed. The init script only runs on an empty "
            "volume: try 'docker compose down -v' then 'docker compose up -d'."
        )
    print(f"pgvector {row[0]} installed")

    # Cosine distance (<=>) on toy 2-D vectors. 0 = same direction, 1 = unrelated.
    pairs = [
        ("[1,0]", "[1,0]", "same direction"),
        ("[1,0]", "[1,1]", "45 degrees apart"),
        ("[1,0]", "[0,1]", "perpendicular"),
    ]
    for a, b, label in pairs:
        dist = conn.execute(
            "SELECT %s::vector <=> %s::vector", (a, b)
        ).fetchone()[0]
        print(f"{a} <=> {b}  distance = {dist:.4f}  ({label})")
