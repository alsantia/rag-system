from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import os

from app.config import settings
from app.services.rag_service import RAGService
from app.services.llm_service import LLMService
from app.models import SearchRequest, SearchResponse, RAGRequest, RAGResponse

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Instâncias globais
rag_service = RAGService(
    index_path=settings.faiss_index_path,
    model_name=settings.embedding_model
)

llm_service = LLMService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia startup e shutdown"""
    try:
        # Baixar arquivos do GCS (se configurado)
        gcs_bucket = os.getenv("GCS_BUCKET_NAME")
        if gcs_bucket:
            logger.info(f"Downloading FAISS files from GCS bucket: {gcs_bucket}")
            from app.startup import download_faiss_files_from_gcs
            download_faiss_files_from_gcs()
        else:
            logger.info("GCS_BUCKET_NAME not set, using local files")
        
        # Carregar serviço RAG
        logger.info("Loading RAG service...")
        rag_service.load()
        logger.info("RAG service ready")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    
    yield
    
    logger.info("Shutting down RAG service")

# Criar aplicação FastAPI
app = FastAPI(
    title="RAG Search API",
    version="1.0.0",
    description="API para busca semântica e geração de respostas com RAG",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== ENDPOINTS =====

@app.get("/")
async def root():
    """Endpoint raiz"""
    return {
        "message": "RAG Search API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "index_loaded": rag_service.index is not None,
        "total_vectors": rag_service.index.ntotal if rag_service.index else 0
    }

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Endpoint de busca semântica (só retorna documentos)"""
    try:
        results = rag_service.search(
            query=request.query,
            top_k=request.top_k
        )
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_found=len(results)
        )
    
    except Exception as e:
        logger.error(f"Search failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask", response_model=RAGResponse)
async def ask(request: RAGRequest):
    """Endpoint RAG completo (busca + LLM)"""
    try:
        # 1. Buscar documentos relevantes
        docs = rag_service.search(
            query=request.query,
            top_k=request.top_k
        )
        
        # Filtrar por score threshold
        docs = [d for d in docs if d['score'] < settings.score_threshold]
        
        if not docs:
            return RAGResponse(
                query=request.query,
                answer="Não encontrei documentos relevantes para responder sua pergunta.",
                sources=[],
                model_info={}
            )
        
        # 2. Gerar resposta com LLM
        llm_response = llm_service.generate_response(
            query=request.query,
            context_docs=docs,
            system_prompt=request.system_prompt
        )
        
        return RAGResponse(
            query=request.query,
            answer=llm_response['answer'],
            sources=docs,
            model_info=llm_response.get('usage', {})
        )
    
    except Exception as e:
        logger.error(f"RAG query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# Log de inicialização
logger.info("FastAPI application created successfully")