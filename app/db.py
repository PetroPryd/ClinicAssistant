import psycopg
from pgvector.psycopg import register_vector

from app.config import DB_CONNINFO


def get_connection() -> psycopg.Connection:
    """Open a connection that understands the `vector` type (numpy arrays in and out)."""
    conn = psycopg.connect(DB_CONNINFO)
    register_vector(conn)
    return conn
