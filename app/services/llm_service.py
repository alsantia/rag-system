from anthropic import Anthropic
from app.config import settings
import logging

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self):
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model
    
    def generate_response(
        self,
        query: str,
        context_docs: list,
        system_prompt: str = None
    ) -> dict:
        """
        Gera resposta usando Claude com contexto do RAG
        """
        
        # Prompt padrão (você pode customizar)
        if system_prompt is None:
            system_prompt = """Você é um assistente especializado que responde perguntas com base em documentos fornecidos.

Regras:
- Use APENAS as informações dos documentos fornecidos
- Se a informação não estiver nos documentos, diga claramente "Não encontrei essa informação nos documentos"
- Cite as fontes quando possível (ex: "Segundo o documento X...")
- Seja preciso e objetivo
- Responda em português"""
        
        # Montar contexto a partir dos documentos recuperados
        context = self._build_context(context_docs)
        
        # Montar mensagem do usuário
        user_message = f"""Documentos relevantes:

{context}

---

Pergunta: {query}

Responda com base nos documentos acima."""
        
        try:
            # Chamar Claude
            response = self.client.messages.create(
                model=self.model,
                max_tokens=settings.max_tokens,
                temperature=settings.temperature,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message}
                ]
            )
            
            answer = response.content[0].text
            
            return {
                "answer": answer,
                "model": self.model,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                }
            }
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise
    
    def _build_context(self, docs: list) -> str:
        """Formata documentos para o prompt"""
        context_parts = []
        
        for i, doc in enumerate(docs, 1):
            text = doc.get('text', '')
            source = doc.get('source', 'Desconhecido')
            page = doc.get('page', 'N/A')
            score = doc.get('score', 0)
            
            context_parts.append(
                f"[Documento {i} - Relevância: {score:.3f}]\n"
                f"Fonte: {source} (página {page})\n"
                f"{text}\n"
            )
        
        return "\n---\n".join(context_parts)