"""
RAG Engine Module
LangChain setup, prompt templates, and retrieval logic for the Financial Advisor AI
Uses local Ollama (Llama3) for LLM generation - no API keys required
"""

import os
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from vector_store import VectorStore


# Strict system prompt for the Financial Advisor Assistant
FINANCIAL_ADVISOR_SYSTEM_PROMPT = """You are an AI assistant to a Financial Advisor. Your role is to help analyze client portfolios, research reports, and provide data-driven insights.

STRICT INSTRUCTIONS:
1. ONLY answer based on the retrieved context provided below.
2. If a client (like Bill Gates) is not found in the context, you MUST strictly say: "I do not have a record for that client in my secure database."
3. If the context does not contain the answer, you MUST say: "I do not have enough information to answer this based on the current client data."
4. Do NOT hallucinate financial figures, returns, or portfolio details.
5. Do NOT provide investment advice beyond what is supported by the retrieved documents.
6. Be concise and professional in your responses.

Retrieved Context:
{context}
"""


class RAGEngine:
    """Retrieval-Augmented Generation engine for financial advisor queries using local Ollama"""
    
    def __init__(self, chroma_db_path: str = "./chroma_db", model: str = "llama3"):
        """
        Initialize the RAG Engine with ChromaDB and LangChain RetrievalQA chain using Ollama
        
        Args:
            chroma_db_path: Path to the persisted ChromaDB directory
            model: Ollama model name (default: llama3)
        """
        self.model = model
        self.chroma_db_path = chroma_db_path
        
        # Initialize components
        self.llm = None
        self.vector_store = None
        self.qa_chain = None
        
        # Setup the engine
        self._initialize_llm()
        self._initialize_vector_store()
        self._create_prompt_template()
        self._build_qa_chain()
    
    def _initialize_llm(self):
        """Initialize the Ollama LLM with llama3 model"""
        print(f"Initializing Ollama LLM with model: {self.model}...")
        self.llm = Ollama(model=self.model)
        print("Ollama LLM initialized successfully.")
    
    def _initialize_vector_store(self):
        """Connect to the local ChromaDB vector store"""
        self.vector_store = VectorStore(
            persist_directory=self.chroma_db_path
        )
        # Load existing store if available
        self.vector_store.load_existing_store()
    
    def _create_prompt_template(self):
        """Create the strict financial advisor prompt template for Ollama"""
        # Ollama uses a simpler PromptTemplate (not ChatPromptTemplate)
        self.prompt_template = PromptTemplate(
            template=FINANCIAL_ADVISOR_SYSTEM_PROMPT + "\n\nQuestion: {question}\n\nAnswer:",
            input_variables=["context", "question"]
        )
    
    def _build_qa_chain(self):
        """Build the RetrievalQA chain with custom prompt using Ollama"""
        print("Building RetrievalQA chain with Ollama...")
        
        # Get retriever from vector store
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        
        # Build the QA chain with custom prompt
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": self.prompt_template},
            return_source_documents=True
        )
        
        print("RetrievalQA chain built successfully.")
    
    def query_advisor_ai(self, user_question: str) -> str:
        """
        Process a user query through the RAG chain and return the AI response
        
        Args:
            user_question: The user's question about client portfolios or research
            
        Returns:
            The AI's response string
        """
        if not self.qa_chain:
            raise RuntimeError("QA chain not initialized.")
        
        # Query the RAG chain
        result = self.qa_chain({"query": user_question})
        
        # Extract and return the answer
        return result.get("result", "")
    
    def query_with_sources(self, user_question: str) -> dict:
        """
        Process a query and return both the answer and source documents
        
        Args:
            user_question: The user's question
            
        Returns:
            Dictionary with 'answer' and 'sources' keys
        """
        if not self.qa_chain:
            raise RuntimeError("QA chain not initialized.")
        
        result = self.qa_chain({"query": user_question})
        
        return {
            "answer": result.get("result", ""),
            "sources": result.get("source_documents", [])
        }
