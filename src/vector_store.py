"""
Vector Store Module
Handles ChromaDB initialization and embedding storage using FREE local HuggingFace Embeddings
No OpenAI API key required. Uses all-MiniLM-L6-v2 model.
"""

import os
from pathlib import Path
from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma


class VectorStore:
    """Manages ChromaDB vector database for RAG system using free local HuggingFace embeddings"""
    
    def __init__(self, persist_directory: str = "./chroma_db", embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize VectorStore with ChromaDB and free HuggingFace Embeddings
        
        Args:
            persist_directory: Directory to persist the ChromaDB database
            embedding_model: HuggingFace model name for embeddings (default: all-MiniLM-L6-v2)
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize free local HuggingFace Embeddings (no API key needed)
        print(f"Loading local embedding model: {embedding_model}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        print("Embedding model loaded successfully.")
        
        # Chroma vector store instance (initialized on demand)
        self.vector_store = None
    
    def create_vector_store(self, documents: list[Document]) -> Chroma:
        """
        Create a new ChromaDB vector store from documents
        
        Args:
            documents: List of LangChain Document objects (chunked)
            
        Returns:
            Chroma vector store instance
        """
        print(f"Creating vector store with {len(documents)} documents...")
        
        # Create ChromaDB from documents with OpenAI embeddings
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory)
        )
        
        # Persist the database to disk
        self.vector_store.persist()
        print(f"Vector store created and persisted at: {self.persist_directory}")
        
        return self.vector_store
    
    def load_existing_store(self) -> Chroma:
        """
        Load an existing ChromaDB vector store from disk
        
        Returns:
            Chroma vector store instance
        """
        print(f"Loading existing vector store from: {self.persist_directory}")
        
        self.vector_store = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self.embeddings
        )
        
        return self.vector_store
    
    def add_documents(self, documents: list[Document]):
        """
        Add new documents to an existing vector store
        
        Args:
            documents: List of LangChain Document objects to add
        """
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call create_vector_store() or load_existing_store() first.")
        
        print(f"Adding {len(documents)} new documents to vector store...")
        self.vector_store.add_documents(documents)
        self.vector_store.persist()
        print("Documents added and vector store persisted.")
    
    def similarity_search(self, query: str, k: int = 5, filter_dict: dict = None) -> list[Document]:
        """
        Perform similarity search on the vector store
        
        Args:
            query: Search query string
            k: Number of results to return (default: 5)
            filter_dict: Optional metadata filter (e.g., {"doc_type": "structured"})
            
        Returns:
            List of similar Document objects with metadata
        """
        if not self.vector_store:
            # Try to load existing store if available
            if any(self.persist_directory.iterdir()):
                self.load_existing_store()
            else:
                raise ValueError("Vector store not initialized and no existing store found.")
        
        # Perform similarity search with optional metadata filtering
        results = self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=filter_dict
        )
        
        return results
    
    def as_retriever(self, search_kwargs: dict = None):
        """
        Return the vector store as a LangChain retriever for use in RAG chains
        
        Args:
            search_kwargs: Optional search configuration (e.g., {"k": 5})
            
        Returns:
            BaseRetriever instance
        """
        if not self.vector_store:
            if any(self.persist_directory.iterdir()):
                self.load_existing_store()
            else:
                raise ValueError("Vector store not initialized.")
        
        return self.vector_store.as_retriever(search_kwargs=search_kwargs or {"k": 5})
