"""
ACL — Agente de Contextualização com Literatura

Responsabilidade epistêmica:
    Avaliar a adequação e profundidade do referencial teórico, identificar
    lacunas bibliográficas relevantes e verificar se o artigo dialoga
    adequadamente com o estado da arte de seu campo.

Estratégia:
    Este agente opera em dois modos:
    1. MODO BÁSICO: analisa apenas o texto do artigo (referencial e introdução)
    2. MODO RAG: recupera chunks relevantes do banco vetorial de literatura
       conhecida para enriquecer a avaliação de cobertura

    O modo é selecionado automaticamente com base na disponibilidade
    do vector_collection_id no estado.

Dependências no grafo:
    structural_analysis (obrigatória)
    vector_store (opcional, para modo RAG)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, List

from ..schemas.analysis import LiteratureAnalysis
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent


# ─────────────────────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────────────────────

LITERATURE_CONTEXTUALIZER_PROMPT = """
Você é um especialista em revisão de literatura científica na área de
Sistemas de Informação e Ciência da Computação.

CONTEXTO DO ARTIGO:
- Tipo: {article_type}
- Problema de pesquisa: {research_problem}
- Contribuição declarada: {contribution_statement}
- Lacunas endereçadas: {gaps_addressed}

REFERENCIAL TEÓRICO E SEÇÕES RELACIONADAS:
{literature_text}

{rag_context}

INSTRUÇÕES DE AVALIAÇÃO:

1. FUNDAÇÃO TEÓRICA (0.0–1.0)
   Avalie a qualidade e profundidade do embasamento teórico.
   O artigo constrói sobre teorias e modelos adequados para o problema?

2. COBERTURA DO ESTADO DA ARTE (0.0–1.0)
   O artigo demonstra conhecimento atualizado e abrangente da área?
   Identifique os principais pesquisadores/grupos da área que deveriam ser citados.

3. OBRAS SEMINAIS NÃO CITADAS
   Liste obras, autores ou pesquisas fundamentais da área que deveriam
   estar presentes mas estão ausentes. Seja específico.

4. OBRAS SEMINAIS CORRETAMENTE CITADAS
   Liste os trabalhos seminais que foram adequadamente referenciados.

5. ATUALIDADE DAS REFERÊNCIAS
   A maioria das referências é recente (últimos 5 anos)?
   Há equilíbrio entre clássicos e publicações recentes?

6. PADRÃO DE AUTOCITAÇÃO
   Analise o padrão de autocitação: normal | excessivo | ausente.
   Autocitação excessiva pode indicar viés; ausência pode indicar descontinuidade.

7. INTERDISCIPLINARIDADE
   O referencial é restrito a uma única área ou dialoga com campos correlatos?
   Avalie se a interdisciplinaridade é adequada ao tema proposto.

8. POSICIONAMENTO NO CAMPO
   Como o artigo se posiciona em relação às principais correntes do campo?
   Alinha-se? Contraria? Complementa? Ignore correntes relevantes?

9. QUALIDADE GERAL
   Síntese qualitativa da revisão de literatura: excelente | boa | adequada |
   insuficiente | problemática.

10. CADEIA DE RACIOCÍNIO
    Justifique cada score com argumentos baseados no texto.
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class LiteratureContextualizerAgent(BaseReviewAgent):
    """Agente de Contextualização com Literatura (ACL)."""

    agent_id = "literature_contextualizer"
    agent_version = "0.1.0"

    def __init__(self, llm, vector_store=None, **kwargs):
        """
        Parameters
        ----------
        vector_store : optional
            Instância do vector store para modo RAG.
            Se None, opera em modo básico (análise apenas do texto).
        """
        super().__init__(
            llm=llm,
            output_schema=LiteratureAnalysis,
            prompt_template=LITERATURE_CONTEXTUALIZER_PROMPT,
            **kwargs,
        )
        self.vector_store = vector_store

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        sa = state.structural_analysis
        ca = state.contribution_analysis

        article_type = str(getattr(sa, "article_type", "unknown"))
        research_problem = getattr(sa, "research_problem", "Não disponível")
        contribution_statement = getattr(ca, "contribution_statement", "Não disponível")
        gaps_addressed = ", ".join(getattr(ca, "gaps_addressed", ["Não disponível"]))

        # Seções de literatura e trabalhos relacionados
        literature_text = self._get_section_text(
            state,
            section_keys=[
                "related work", "trabalhos relacionados", "literature review",
                "revisão", "theoretical", "teórico", "background",
                "fundamentação", "referencial", "state of the art",
                "estado da arte", "introduction", "introdução",
            ],
            max_chars=8000,
        )

        # Modo RAG: enriquece com recuperação semântica
        rag_context = self._build_rag_context(state, research_problem)

        return {
            "article_type": article_type,
            "research_problem": research_problem,
            "contribution_statement": contribution_statement,
            "gaps_addressed": gaps_addressed,
            "literature_text": literature_text,
            "rag_context": rag_context,
        }

    def _build_rag_context(
        self, state: ReviewState, query: str
    ) -> str:
        """
        Recupera contexto adicional do banco vetorial se disponível.
        Em modo básico, retorna string vazia.
        """
        if not self.vector_store or not state.vector_collection_id:
            return ""

        try:
            results = self.vector_store.similarity_search(
                query=query,
                k=5,
                filter={"collection_id": state.vector_collection_id},
            )
            if not results:
                return ""

            chunks = "\n\n".join(
                f"[Chunk {i+1}]: {r.page_content[:500]}"
                for i, r in enumerate(results)
            )
            return f"\nCONTEXTO ADICIONAL (recuperado do banco vetorial):\n{chunks}"
        except Exception as e:
            return f"\n[Aviso: recuperação RAG falhou — {e}]"

    def _update_state(
        self, state: ReviewState, output: LiteratureAnalysis
    ) -> Dict[str, Any]:
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"literature_analysis": enriched}


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def create_literature_contextualizer(
    llm, vector_store=None
) -> LiteratureContextualizerAgent:
    return LiteratureContextualizerAgent(llm=llm, vector_store=vector_store)


def literature_contextualizer_node(llm, vector_store=None):
    agent = create_literature_contextualizer(llm, vector_store)
    return agent.run
