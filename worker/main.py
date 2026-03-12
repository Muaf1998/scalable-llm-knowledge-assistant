import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import time

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "knowledge-index")
DOCS_DIR = os.getenv("DOCS_DIR", "/app/docs")

def load_documents(docs_dir):
    docs = []
    if not os.path.exists(docs_dir):
        print(f"Directory {docs_dir} does not exist.")
        return docs
    
    print(f"Loading documents from {docs_dir}...")
    pdf_files = glob.glob(os.path.join(docs_dir, "**/*.pdf"), recursive=True)
    txt_files = glob.glob(os.path.join(docs_dir, "**/*.txt"), recursive=True)
    
    for file in pdf_files:
        loader = PyPDFLoader(file)
        docs.extend(loader.load())
    
    for file in txt_files:
        loader = TextLoader(file)
        docs.extend(loader.load())
        
    print(f"Loaded {len(docs)} documents.")
    return docs

def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Split documents into {len(chunks)} chunks.")
    return chunks

def ingest_to_pinecone(chunks):
    if not chunks:
        print("No chunks to ingest.")
        return
        
    print("Generating HuggingFace embeddings and upserting to Pinecone...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    PineconeVectorStore.from_documents(
        chunks,
        embeddings,
        index_name=PINECONE_INDEX_NAME
    )
    print("Ingestion complete.")

def run_worker():
    while True:
        try:
            print("Checking for documents to ingest...")
            docs = load_documents(DOCS_DIR)
            if docs:
                chunks = split_documents(docs)
                ingest_to_pinecone(chunks)
                # optionally clean up processed files here
            else:
                print("No documents found. Waiting...")
        except Exception as e:
            print(f"Error during ingestion: {e}")
            
        # Sleep for an hour before checking again or use a queue/cron approach
        print("Sleeping for 3600 seconds...")
        time.sleep(3600)

if __name__ == "__main__":
    if not PINECONE_API_KEY:
        print("PINECONE_API_KEY is missing. Exiting.")
        exit(1)
    run_worker()
