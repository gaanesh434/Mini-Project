"""
Frontend Module
Streamlit conversational interface for the AI Advisor Concierge
"""

import streamlit as st
from config import config
from rag_engine import RAGEngine


def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None


def get_rag_engine():
    """
    Initialize or retrieve the RAG engine from session state.
    Returns the RAGEngine instance.
    """
    if st.session_state.rag_engine is None:
        try:
            st.session_state.rag_engine = RAGEngine(
                chroma_db_path=str(config.chroma_db_dir),
                model=config.ollama_model
            )
        except Exception as e:
            st.error(f"Failed to initialize RAG Engine: {e}")
            st.session_state.rag_engine = None
    return st.session_state.rag_engine


def display_chat_messages():
    """Display chat messages from session state"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def handle_user_input(user_input: str):
    """
    Process user input and generate AI response
    
    Args:
        user_input: User's message
    """
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Generate AI response using RAG engine
    with st.chat_message("assistant"):
        with st.spinner("Analyzing client data..."):
            rag_engine = get_rag_engine()
            if rag_engine:
                try:
                    response = rag_engine.query_advisor_ai(user_input)
                except Exception as e:
                    response = (
                        "⚠️ **Error processing query**\n\n"
                        f"I encountered an issue while retrieving the answer: {e}\n\n"
                        "Please ensure the knowledge base has been built."
                    )
            else:
                # Fallback if RAG engine failed to initialize
                response = (
                    "🤖 **AI Advisor Concierge**\n\n"
                    "The RAG engine could not be initialized. "
                    "Please check:\n"
                    "1. Ollama is running: `ollama run llama3`\n"
                    "2. The ChromaDB vector store exists at `./chroma_db`\n"
                    "3. Data has been ingested and embedded\n\n"
                    f"You asked: *{user_input}*"
                )
        
        st.markdown(response)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})


def display_sidebar():
    """Display sidebar with configuration and status information"""
    with st.sidebar:
        st.title("⚙️ Settings")
        st.header("Configuration")
        
        # Display Ollama model
        st.metric("LLM Model", config.ollama_model)
        st.caption("Using local Ollama (Llama3)")
        
        # Display embedding model
        st.metric("Embedding Model", config.embedding_model)
        st.caption("Using local HuggingFace Embeddings")
        
        st.divider()
        
        st.header("Data Status")
        paths = config.get_paths()
        
        # Check if data directories exist and have files
        structured_exists = paths["structured_data_dir"].exists()
        unstructured_exists = paths["unstructured_data_dir"].exists()
        
        st.metric("Structured Data", "✅ Ready" if structured_exists else "❌ Missing")
        st.metric("Unstructured Data", "✅ Ready" if unstructured_exists else "❌ Missing")
        
        st.divider()
        
        st.header("RAG Engine Status")
        rag_status = "✅ Active" if st.session_state.rag_engine else "⚠️ Not Connected"
        st.metric("RAG Engine", rag_status)
        
        st.divider()
        
        st.header("🎛️ Advisor Controls")
        if st.button("🗑️ Clear Conversation", type="secondary", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        
        st.header("Instructions")
        st.markdown("""
        1. Ensure Ollama is running: `ollama run llama3`
        2. Add mock data to `data/` folders
        3. Run the data ingestion script to build ChromaDB
        4. Start asking questions!
        """)


def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="AI Advisor Concierge",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🤖 AI-Powered Advisor Concierge")
    st.markdown("### RAG System for Financial Advisors")
    
    # Initialize session state
    initialize_session_state()
    
    # Display sidebar
    display_sidebar()
    
    # Display chat messages
    display_chat_messages()
    
    # Chat input
    if user_input := st.chat_input("Ask about portfolios, market research, or client data..."):
        handle_user_input(user_input)


if __name__ == "__main__":
    main()
