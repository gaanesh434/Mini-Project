import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from data_ingestion import DataIngestion
from vector_store import VectorStore

def main():
    print("Ingesting data...")
    ingestion = DataIngestion(chunk_size=1000, chunk_overlap=200)
    docs = ingestion.ingest_all_data(
        structured_dir=str(config.structured_data_dir),
        unstructured_dir=str(config.unstructured_data_dir)
    )
    print(f"Loaded {len(docs)} documents.")

    print("Creating vector store...")
    vs = VectorStore(
        persist_directory=str(config.chroma_db_dir)
    )
    vs.create_vector_store(docs)
    print("Done! ChromaDB is ready.")

if __name__ == "__main__":
    main()
