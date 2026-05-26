"""
Configuration Module
Loads environment variables and provides configuration settings
"""

import os
from dotenv import load_dotenv
from pathlib import Path


class Config:
    """Configuration settings for the AI Advisor Concierge"""
    
    def __init__(self):
        # Load environment variables from .env file
        load_dotenv()
        
        # Base paths
        self.base_dir = Path(__file__).parent.parent
        self.data_dir = self.base_dir / "data"
        self.structured_data_dir = self.data_dir / "structured"
        self.unstructured_data_dir = self.data_dir / "unstructured"
        self.chroma_db_dir = self.base_dir / "chroma_db"
        
        # API Configuration
        self.openai_api_key = os.getenv("OPENAI_API_KEY")  # Optional, not used with Ollama
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
        
        # Embedding Configuration
        self.embedding_model = "all-MiniLM-L6-v2"
        
        # RAG Configuration
        self.chunk_size = 1000
        self.chunk_overlap = 200
        self.top_k_results = 5
        
        # Validate configuration
        self._validate()
    
    def _validate(self):
        """Validate that required configuration is present"""
        # OpenAI key is optional when using local embeddings and LLM
        pass
    
    def get_paths(self):
        """Return dictionary of important paths"""
        return {
            "base_dir": self.base_dir,
            "data_dir": self.data_dir,
            "structured_data_dir": self.structured_data_dir,
            "unstructured_data_dir": self.unstructured_data_dir,
            "chroma_db_dir": self.chroma_db_dir,
        }


# Global configuration instance
config = Config()
