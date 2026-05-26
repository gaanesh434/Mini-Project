"""
RAG Engine Module
LangChain setup, prompt templates, and retrieval logic for the Financial Advisor AI
"""

import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from vector_store import VectorStore


# Strict system prompt for the Financial Advisor Assistant
FINANCIAL_ADVISOR_SYSTEM_PROMPT = """You are an AI assistant to a Financial Advisor. Your role is to help analyze client portfolios, research reports, and provide data-driven insights.

STRICT INSTRUCTIONS:
1. ONLY answer based on the retrieved context provided below.
2. If the context does not contain the answer, you MUST say: "I do not have enough information to answer this based on the current client data."
3. Do NOT hallucinate financial figures, returns, or portfolio details.
4. Do NOT provide investment advice beyond what is supported by the retrieved documents.
5. Be concise and professional in your responses.

Retrieved Context:
{context}
"""


class RAGEngine:
    """Retrieval-Augmented Generation engine for financial advisor queries"""
    
    def __init__(self, chroma_db_path: str = "./chroma_db", openai_api_key: str = None, model: str = "gpt-3.5-turbo"):
        """
        Initialize the RAG Engine with ChromaDB and LangChain RetrievalQA chain
        
        Args:
            chroma_db_path: Path to the persisted ChromaDB directory
            openai_api_key: OpenAI API key (falls back to env var if not provided)
            model: OpenAI model name (default: gpt-3.5-turbo)
        """
        # Get API key from parameter or environment (optional for UI test)
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        # TEMPORARY: Allow initialization without API key for UI plumbing test
        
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
        """Initialize the ChatOpenAI LLM (skipped for UI test)"""
        # TEMPORARY: Skip OpenAI LLM initialization for UI plumbing test
        self.llm = None
    
    def _initialize_vector_store(self):
        """Connect to the local ChromaDB vector store"""
        self.vector_store = VectorStore(
            persist_directory=self.chroma_db_path
        )
        # Load existing store if available
        self.vector_store.load_existing_store()
    
    def _create_prompt_template(self):
        """Create the strict financial advisor prompt template"""
        system_message_prompt = SystemMessagePromptTemplate.from_template(
            FINANCIAL_ADVISOR_SYSTEM_PROMPT
        )
        
        human_message_prompt = HumanMessagePromptTemplate.from_template(
            "{question}"
        )
        
        self.prompt_template = ChatPromptTemplate.from_messages([
            system_message_prompt,
            human_message_prompt
        ])
    
    def _build_qa_chain(self):
        """Build the RetrievalQA chain with custom prompt (skipped for UI test)"""
        # TEMPORARY: Skip chain build for UI plumbing test
        self.qa_chain = True  # Dummy value so query method doesn't raise
    
    def query_advisor_ai(self, user_question: str) -> str:
        """
        Process a user query through the RAG chain and return the AI response
        
        Args:
            user_question: The user's question about client portfolios or research
            
        Returns:
            The AI's response string
        """
        # TEMPORARY: Fake response for UI plumbing test (no OpenAI call)
        return (
            f"UI CONNECTION SUCCESSFUL. You asked: {user_question}. "
            "I am ready for the API key tomorrow."
        )
    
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
