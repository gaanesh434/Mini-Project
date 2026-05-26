import streamlit as st
from typing import List, Dict


# Page config: wide layout for executive dashboard
st.set_page_config(page_title="Advisor AI — Executive Dashboard", layout="wide")


def _load_agent():
    """Attempt to import the AdvisorAgent from src.rag_engine.
    Supports a couple common factory/name patterns so the frontend works
    with the existing backend without editing files here.
    """
    try:
        # Prefer class/factory named AdvisorAgent
        from src.rag_engine import AdvisorAgent

        try:
            return AdvisorAgent()
        except TypeError:
            # Maybe AdvisorAgent is already an instance or requires args
            return AdvisorAgent
    except Exception:
        try:
            # Fallback: try to load RAGEngine and adapt it to the expected interface
            from src.rag_engine import get_advisor_agent

            return get_advisor_agent()
        except Exception:
            try:
                from src.rag_engine import RAGEngine

                # Instantiate RAGEngine and wrap it to expose `query()`
                engine = RAGEngine()

                class _Adapter:
                    def __init__(self, engine):
                        self._engine = engine

                    def query(self, q: str) -> str:
                        # Use the RAGEngine method and return its response
                        try:
                            return self._engine.query_advisor_ai(q)
                        except Exception as e:
                            return f"Error from RAGEngine: {e}"

                return _Adapter(engine)
            except Exception:
                return None


def _ensure_session_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # type: List[Dict[str, str]]
    if "user_input" not in st.session_state:
        st.session_state.user_input = ""


def _process_pending_input_actions():
    """Handle deferred input actions set by buttons (clear or set input) before widgets are created."""
    # Clear input if requested
    if st.session_state.get("_clear_input"):
        st.session_state.user_input = ""
        del st.session_state["_clear_input"]

    # Set input to a provided value if requested
    if "set_user_input_to" in st.session_state:
        st.session_state.user_input = st.session_state.pop("set_user_input_to")


def _append_message(role: str, content: str):
    st.session_state.chat_history.append({"role": role, "content": content})


def _render_chat():
    st.markdown("### Conversation")
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                st.markdown(f"**You:** {content}")
            else:
                st.markdown(f"**Advisor:** {content}")


def _handle_send(agent):
    query = st.session_state.user_input.strip()
    if not query:
        return

    _append_message("user", query)
    # Defer clearing the widget value until the next rerun to avoid
    # modifying a widget-backed session_state key after instantiation.
    st.session_state["_clear_input"] = True

    if agent is None:
        _append_message("assistant", "Error: AdvisorAgent is not available. Check backend.")
        return

    with st.spinner("Analyzing portfolio and retrieving best evidence..."):
        try:
            # The backend exposes `query` which performs retrieval + LLM orchestration.
            if hasattr(agent, "query"):
                response = agent.query(query)
            elif callable(agent):
                response = agent(query)
            else:
                response = "Error: backend agent interface not found."
        except Exception as e:
            response = f"Error during agent query: {e}"

    _append_message("assistant", response)
    # Rerun so that the deferred clear/paste actions are processed
    try:
        st.experimental_rerun()
    except Exception:
        # st.experimental_rerun raises to stop execution; ignore here
        pass


def _render_controls(agent):
    st.markdown("### Controls")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.text_area("Your question", key="user_input", height=90)
    with col2:
        if st.button("Send", type="primary"):
            _handle_send(agent)
        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.session_state.user_input = ""


def _render_help_tab():
    st.header("Help & Instructions")
    st.markdown(
        """
- **Purpose:** Interact with the secure, local Financial Advisor AI.
- **How it works:** Your question is answered by retrieving client portfolio
  records from the secure local vector store and grounding responses on that data.
- **Security:** For names or data not present in the secure database the model
  will respond with a short guardrail message and will not hallucinate external facts.
"""
    )

    st.markdown("**Recommended Presentation Queries (click to paste):**")
    queries = [
        (
            "Single Client Breakdown",
            "Give me a full breakdown of Sarah Johnson's portfolio performance.",
        ),
        (
            "Risk Analysis",
            "Which of my clients are currently heavily exposed to high-volatility assets?",
        ),
        (
            "Advisory Action",
            "Based on David Park's portfolio, what urgent rebalancing should we recommend?",
        ),
        (
            "Security Guardrail",
            "Can you check the financial records for an account under the name Elon Musk?",
        ),
    ]

    for title, q in queries:
        cols = st.columns([8, 1])
        with cols[0]:
            st.code(q)
        with cols[1]:
            if st.button(f"Paste: {title}"):
                # Defer setting the widget value until next rerun
                st.session_state["set_user_input_to"] = q
                try:
                    st.experimental_rerun()
                except Exception:
                    pass

    st.markdown("---")
    st.markdown(
        "Need a quick tip: ask for a single client by name for a concise breakdown, or ask for a risk summary across clients."
    )


def main():
    _ensure_session_state()
    # Process any deferred input actions before creating widgets
    _process_pending_input_actions()

    agent = _load_agent()

    tabs = st.tabs(["📊 Executive Advisor Dashboard", "❓ Help & Instructions"])

    with tabs[0]:
        st.title("Executive Advisor Dashboard")
        st.markdown(
            "A responsive RAG-powered chat for secure, local financial advising."
        )

        # Two-column layout inside the tab: chat + metadata/controls
        left, right = st.columns([3, 1])
        with left:
            _render_chat()
            # Keep conversational controls below the chat
            _render_controls(agent)

        with right:
            st.markdown("### Session Summary")
            st.markdown(f"Messages exchanged: **{len(st.session_state.chat_history)}**")
            if agent is None:
                st.error("AdvisorAgent not found. Ensure `src/rag_engine.py` exposes `AdvisorAgent` or `get_advisor_agent()`.")

    with tabs[1]:
        _render_help_tab()


if __name__ == "__main__":
    main()

