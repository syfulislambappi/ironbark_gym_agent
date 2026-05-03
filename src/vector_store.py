import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# Import the chunking function we just built
from src.document_processor import load_and_chunk_pdfs

# Load your secret keys from the .env file
load_dotenv()

def get_vector_store():
    """
    Initializes embeddings, connects to Pinecone, and returns the vector store.
    If the database is empty, it populates it with the PDF chunks.
    """
    # 1. Setup the Embedding Model
    print("Loading HuggingFace embedding model (this runs locally)...")
    # all-MiniLM-L6-v2 creates vectors with exactly 384 dimensions
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Connect to Pinecone
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    if not api_key:
        raise ValueError("PINECONE_API_KEY is missing from your .env file!")
        
    print(f"Connecting to Pinecone index: '{index_name}'...")
    pc = Pinecone(api_key=api_key)
    
    # 3. Create the index if it doesn't exist yet
    existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating it now (this takes a moment)...")
        pc.create_index(
            name=index_name,
            dimension=384, # Must match the MiniLM-L6-v2 output dimension
            metric="cosine", # Cosine similarity is best for text search
            spec=ServerlessSpec(cloud="aws", region="us-east-1") # Standard free tier spec
        )
        # Wait a moment for Pinecone to finish spinning up the index
        time.sleep(10)
        
        # Since it's a new index, we need to load and embed our chunks
        print("Fetching chunks from PDFs to populate the new database...")
        chunks = load_and_chunk_pdfs("data/raw_pdfs")
        
        if not chunks:
            print("No chunks found. Cannot populate database.")
            return None
            
        print(f"Uploading {len(chunks)} chunks to Pinecone...")
        vectorstore = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=index_name
        )
        print("Upload complete!")
        
    else:
        print(f"Index '{index_name}' already exists. Connecting to existing database...")
        # Just connect to the existing data
        vectorstore = PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embeddings
        )
        
    return vectorstore