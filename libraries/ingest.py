# ingest.py
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import faiss

from pathlib import Path
import argparse
import logging

logging.basicConfig(level=logging.INFO)

def load_pdf(path: str):
    loader = PyPDFLoader(path)
    docs = loader.load()
    logging.info(f"Loaded {len(docs)} pages from {path}")
    return docs

def chunk_docs(docs, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    logging.info(f"Split into {len(chunks)} chunks")
    return chunks

def build_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    emb = HuggingFaceEmbeddings(model_name=model_name)
    return emb

def create_or_update_vectorstore(chunks, embeddings, persist_path="vectorstore.faiss"):
    # Create FAISS vectorstore
    if Path(persist_path).exists():
        logging.info("Loading existing FAISS vectorstore and adding new documents")
        store = FAISS.load_local(persist_path, embeddings)
        store.add_documents(chunks)
    else:
        logging.info("Creating new FAISS vectorstore")
        store = FAISS.from_documents(chunks, embeddings)
        store.save_local(persist_path)
    logging.info("Vectorstore persisted to %s", persist_path)
    return store

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--persist_path", default="vectorstore.faiss")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    parser.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    docs = load_pdf(args.pdf)
    chunks = chunk_docs(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    emb = build_embeddings(args.embedding_model)
    store = create_or_update_vectorstore(chunks, emb, persist_path=args.persist_path)
