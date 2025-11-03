from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Texto da busca")
    top_k: int = Field(5, ge=1, le=50, description="Número de resultados")

class SearchResult(BaseModel):
    rank: int
    score: float
    index: int
    text: Optional[str] = None
    source: Optional[str] = None
    page: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_found: int

class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Pergunta do usuário")
    top_k: int = Field(5, ge=1, le=20, description="Documentos a recuperar")
    system_prompt: Optional[str] = Field(None, description="Prompt customizado para o LLM")

class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: List[SearchResult]
    model_info: Dict[str, Any]