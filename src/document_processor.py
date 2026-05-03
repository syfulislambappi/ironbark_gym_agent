import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_pdfs(directory_path="data/raw_pdfs"):
    """
    Loads all PDFs from the specified directory and splits them into manageable chunks.
    """
    print(f"Loading PDFs from {directory_path}...")
    
    # 1. Load all PDFs from the folder
    # PyPDFDirectoryLoader automatically finds all .pdf files in the folder
    loader = PyPDFDirectoryLoader(directory_path)
    documents = loader.load()
    
    if not documents:
        print("Error: No PDFs found. Please check your data/raw_pdfs folder.")
        return []
        
    print(f"Successfully loaded {len(documents)} pages in total.")
    
    # 2. Set up the text splitter
    # We use a chunk size of 500 characters, which is a sweet spot for gym rules/pricing.
    # The overlap of 50 ensures we don't accidentally cut a sentence in half between chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""] # Tries to split at paragraphs first, then lines, then words
    )
    
    # 3. Chop the documents into chunks
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} individual chunks ready for the database.")
    
    return chunks