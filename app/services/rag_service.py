import faiss
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class RAGService:
    def __init__(self, index_path: Path, model_name: str):
        self.index_path = index_path
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.docstore = None
        self.index_to_docstore_id = None
        
    def load(self):
        """Carrega índice FAISS e metadados no startup"""
        try:
            # Carregar índice FAISS
            index_file = self.index_path / "index.faiss"
            self.index = faiss.read_index(str(index_file))
            logger.info(f"FAISS index loaded: {self.index.ntotal} vectors")
            
            # Carregar docstore e mapeamento
            metadata_file = self.index_path / "index.pkl"
            if metadata_file.exists():
                with open(metadata_file, "rb") as f:
                    metadata = pickle.load(f)
                    
                self.docstore = metadata[0]
                self.index_to_docstore_id = metadata[1]
                logger.info(f"Docstore loaded: {len(self.index_to_docstore_id)} documents")
            else:
                logger.warning("No metadata file found")
            
        except Exception as e:
            logger.error(f"Failed to load RAG resources: {e}")
            raise
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Busca documentos similares"""
        if self.index is None:
            raise RuntimeError("Index not loaded. Call load() first.")
        
        # Gerar embedding da query
        query_vector = self.model.encode([query], convert_to_numpy=True)
        
        # Buscar no FAISS
        distances, indices = self.index.search(query_vector, top_k)
        
        # Montar resultados
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            result = {
                "rank": i + 1,
                "score": float(dist),
                "index": int(idx),
            }
            
            # Recuperar documento do docstore
            if self.docstore and self.index_to_docstore_id:
                if idx in self.index_to_docstore_id:
                    doc_id = self.index_to_docstore_id[idx]
                    doc = self.docstore.search(doc_id)
                    
                    # Extrair conteúdo e metadados
                    if hasattr(doc, 'page_content'):
                        result['text'] = doc.page_content
                    
                    if hasattr(doc, 'metadata'):
                        result['source'] = doc.metadata.get('source', 'unknown')
                        result['page'] = doc.metadata.get('page', None)
                        # Adicionar outros metadados que existirem
                        result['metadata'] = doc.metadata
            
            results.append(result)
        
        return results