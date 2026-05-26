"""Ingest structured CSV portfolio data into ChromaDB using the project's VectorStore.

Run this after creating and activating your virtual environment and installing requirements.
"""
import sys
from pathlib import Path

import pandas as pd
from langchain.schema import Document

from src.vector_store import VectorStore


def ingest_csv(csv_path: str, persist_dir: str = "./chroma_db"):
    csv = Path(csv_path)
    if not csv.exists():
        print(f"CSV not found: {csv}")
        sys.exit(1)

    df = pd.read_csv(csv)
    docs = []

    for _, row in df.iterrows():
        content = (
            f"Client_Name: {row.get('Client_Name', '')}\n"
            f"Ticker: {row.get('Ticker', '')}\n"
            f"Shares: {row.get('Shares', '')}\n"
            f"Performance_YTD: {row.get('Performance_YTD', '')}\n"
            f"Risk_Profile: {row.get('Risk_Profile', '')}\n"
        )

        metadata = {k: row.get(k) for k in df.columns}
        docs.append(Document(page_content=content, metadata=metadata))

    vs = VectorStore(persist_directory=persist_dir)
    vs.create_vector_store(docs)
    print("Ingestion complete.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/ingest.py path/to/mock_portfolio.csv [persist_dir]")
        sys.exit(1)

    csv_path = sys.argv[1]
    persist_dir = sys.argv[2] if len(sys.argv) > 2 else "./chroma_db"
    ingest_csv(csv_path, persist_dir)
