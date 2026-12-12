# Clinic Assistant

A RAG + agent chatbot that answers patient questions about a dental clinic
from the clinic's own documents. Companion to [DentistClinic](https://github.com/PetroPryd/DentistClinic).

**Status:** work in progress. Currently: environment and PostgreSQL + pgvector setup.

## Run the database

    cp .env.example .env      # then set a real password
    docker compose up -d