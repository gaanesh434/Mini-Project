# Advisor AI MVP — Local Setup

Quick steps to get the project running locally on Windows (PowerShell).

1) Create & activate virtual environment
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
.\.venv\Scripts\Activate.ps1
```

2) Upgrade pip and install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
# Install torch (CPU) on Windows with PyTorch index:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

3) Ingest the CSV portfolio into ChromaDB
```powershell
# Replace path with your CSV file path
python src/ingest.py data/mock_portfolio.csv
```

4) Start Ollama (if you use it) — install Ollama from https://ollama.com and run the model
```powershell
# Example; adjust model name if different
ollama run llama3
```

5) Run the Streamlit frontend
```powershell
python -m streamlit run src/frontend.py
```

Notes:
- If you do not use Ollama, adjust `src/rag_engine.py` to use a different local LLM supported by LangChain.
- If ChromaDB isn't created, ensure `src/ingest.py` runs successfully and `./chroma_db` contains files.
- On Windows, installing `torch` may require choosing the correct wheel for your Python version.
# AI-Powered Advisor Concierge MVP

A Retrieval-Augmented Generation (RAG) system for financial advisors, built with LangChain, ChromaDB, and Streamlit.

## 🎯 Purpose

This MVP provides an AI-powered conversational interface that helps financial advisors:
- Query structured portfolio data
- Retrieve insights from unstructured research reports
- Get contextual answers using RAG (Retrieval-Augmented Generation)

## 📁 Project Structure

```
advisor_ai_mvp/
├── .env                  # Store OPENAI_API_KEY here
├── requirements.txt      # Python dependencies
├── data/                 
│   ├── structured/       # Add mock_portfolios.csv here
│   └── unstructured/     # Add sample_research.pdf here
├── src/                  
│   ├── __init__.py
│   ├── config.py         # Environment variable configuration
│   ├── data_ingestion.py # CSV reading and PDF chunking
│   ├── vector_store.py   # ChromaDB/FAISS initialization
│   ├── rag_engine.py     # LangChain setup and retrieval logic
│   └── frontend.py       # Streamlit conversational UI
└── README.md
```

## 🚀 Setup Instructions

### 1. Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**Windows (CMD):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

Edit the `.env` file and add your OpenAI API key:
```
OPENAI_API_KEY=your_actual_api_key_here
OPENAI_MODEL=gpt-3.5-turbo
```

### 4. Add Mock Data

- Place your mock portfolio CSV in `data/structured/mock_portfolios.csv`
- Place sample research PDFs in `data/unstructured/sample_research.pdf`

### 5. Run the Application

```bash
streamlit run src/frontend.py
```

The application will open in your browser at `http://localhost:8501`

## 🔧 Next Steps (Implementation Required)

The following modules have placeholder code that needs to be implemented:

1. **`src/data_ingestion.py`**
   - Implement `read_portfolio_csv()` to read portfolio data
   - Implement `chunk_pdf()` to process PDF reports

2. **`src/vector_store.py`**
   - Initialize sentence-transformers embedding model
   - Set up ChromaDB client and collection
   - Implement document addition and similarity search

3. **`src/rag_engine.py`**
   - Initialize OpenAI LLM with API key
   - Create prompt templates for financial advisor context
   - Implement retrieval and generation logic

4. **`src/frontend.py`**
   - Connect the RAG engine to the Streamlit UI (placeholder already exists)

## 🛠 Tech Stack

- **LangChain**: AI orchestration and LLM connection
- **ChromaDB**: Local vector knowledge base
- **sentence-transformers**: Local embeddings generation
- **Streamlit**: Conversational frontend UI
- **pandas**: Structured data handling
- **pypdf**: PDF document processing
- **python-dotenv**: Environment variable management

## 📝 Usage

Once fully implemented:
1. Start the application with `streamlit run src/frontend.py`
2. Ask questions about portfolios, market research, or client data
3. The system retrieves relevant context and generates contextual responses

## 🔒 Security Notes

- Never commit `.env` file with real API keys
- Use environment variables for sensitive configuration
- The vector database persists locally in `chroma_db/` directory

## 📄 License

This is an MVP project for demonstration purposes.
