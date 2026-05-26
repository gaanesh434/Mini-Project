"""
Data Ingestion Module
Handles reading CSV portfolios and chunking PDF research reports
"""

import pandas as pd
from pathlib import Path
from langchain.schema import Document
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DataIngestion:
    """Handles ingestion of structured and unstructured financial data"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize DataIngestion with chunking parameters
        
        Args:
            chunk_size: Size of each text chunk in characters
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_portfolio_csv(self, file_path: str) -> list[Document]:
        """
        Load structured portfolio data from CSV and convert each row
        into a LangChain Document
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            List of LangChain Document objects containing portfolio data
        """
        df = pd.read_csv(file_path)
        documents = []
        
        for _, row in df.iterrows():
            # Convert each row to a descriptive text document
            text = (
                f"Client Name: {row['Client_Name']}. "
                f"Ticker: {row['Ticker']}. "
                f"Shares: {row['Shares']}. "
                f"Performance YTD: {row['Performance_YTD']}%. "
                f"Risk Profile: {row['Risk_Profile']}."
            )
            
            # Create LangChain Document with metadata for filtering
            doc = Document(
                page_content=text,
                metadata={
                    "source": "portfolio",
                    "client_name": str(row['Client_Name']),
                    "ticker": str(row['Ticker']),
                    "risk_profile": str(row['Risk_Profile']),
                    "doc_type": "structured"
                }
            )
            documents.append(doc)
        
        return documents
    
    def load_research_pdfs(self, directory_path: str) -> list[Document]:
        """
        Load all PDF research reports from a directory using PyPDFLoader
        
        Args:
            directory_path: Path to directory containing PDF files
            
        Returns:
            List of LangChain Document objects from PDFs
        """
        documents = []
        pdf_dir = Path(directory_path)
        
        # Find all PDF files in the directory
        pdf_files = list(pdf_dir.glob("*.pdf"))
        
        for pdf_file in pdf_files:
            # Use LangChain PyPDFLoader to extract text
            loader = PyPDFLoader(str(pdf_file))
            pdf_docs = loader.load()
            
            # Add source metadata to each page
            for doc in pdf_docs:
                doc.metadata.update({
                    "source": str(pdf_file.name),
                    "doc_type": "unstructured"
                })
            
            documents.extend(pdf_docs)
        
        return documents
    
    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split documents into smaller chunks using RecursiveCharacterTextSplitter
        
        Args:
            documents: List of LangChain Document objects
            
        Returns:
            List of chunked Document objects
        """
        chunked_docs = self.text_splitter.split_documents(documents)
        return chunked_docs
    
    def ingest_all_data(self, structured_dir: str, unstructured_dir: str) -> list[Document]:
        """
        Ingest all structured and unstructured data and return chunked documents
        
        Args:
            structured_dir: Path to directory with CSV files
            unstructured_dir: Path to directory with PDF files
            
        Returns:
            List of chunked LangChain Document objects ready for vector storage
        """
        all_documents = []
        
        # Load structured data (CSV)
        structured_path = Path(structured_dir)
        csv_files = list(structured_path.glob("*.csv"))
        for csv_file in csv_files:
            docs = self.load_portfolio_csv(str(csv_file))
            all_documents.extend(docs)
        
        # Load unstructured data (PDFs)
        pdf_docs = self.load_research_pdfs(unstructured_dir)
        all_documents.extend(pdf_docs)
        
        # Chunk all documents
        chunked_documents = self.chunk_documents(all_documents)
        
        return chunked_documents