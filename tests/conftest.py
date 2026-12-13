"""Shared test setup. pytest loads this before importing any test module."""
import os

# Unit tests never touch the database or Claude, but app.config expects these variables.
# setdefault keeps real values if they exist (e.g. from .env), and fills them in on CI.
for key, value in {
    "POSTGRES_PORT": "5436",
    "POSTGRES_DB": "test",
    "POSTGRES_USER": "test",
    "POSTGRES_PASSWORD": "test",
}.items():
    os.environ.setdefault(key, value)
