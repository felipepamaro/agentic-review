"""
AEE — Agente de Extração Estrutural

Responsabilidade epistêmica:
    Identificar e mapear os componentes estruturais do artigo científico,
    produzindo um esqueleto semântico que orienta todos os demais agentes.
    Este é o primeiro nó do grafo e sua saída é pré-requisito para os demais.

Fundamentação:
    A explicitação da estrutura argumentativa é pré-requisito para avaliações
    dimensionais coerentes (Toulmin, 1958). A ausência de estrutura clara é,
    ela mesma, um indicador de qualidade a ser reportado.
"""

from __future__ import annotations

from typing import Any, Dict

from ..schemas.analysis import StructuralAnalysis, ArticleType
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent


# ─────────────────────────────────────────────────────────────
# Prompt Template
# ─────────────────────────────────────────────────────────────

STRUCTURAL_EXTRACTOR_PROMPT = """
Você é um especialista em análise estrutural de artigos científicos.
Sua tarefa é analisar o artigo fornecido e extrair seus componentes estruturais
de forma precisa e objetiva.

ARTIGO PARA ANÁLISE:
{article_text}

METADADOS:
Título: {title}
Seções identificadas: {sections_list}

INSTRUÇÕES:
1. Identifique o TIPO do artigo (empírico, revisão, teórico, design science, estudo de caso, misto)
2. Extraia o PROBLEMA DE PESQUISA central — se não declarado explicitamente, infira do contexto
3. Liste as QUESTÕES ou HIPÓTESES de pesquisa declaradas
4. Identifique os OBJETIVOS (geral e específicos, se presentes)
5. Descreva a METODOLOGIA declarada pelo autor
6. Resuma os RESULTADOS principais reportados
7. Resuma as CONCLUSÕES principais
8. Liste as SEÇÕES encontradas e as AUSENTES (baseie-se nas seções esperadas para o tipo do artigo)
9. Calcule um SCORE DE COMPLETUDE (0.0–1.0) com base na presença dos elementos esperados
10. Verifique presença de abstract e keywords
11. Produza uma CADEIA DE RACIOCÍNIO explícita justificando cada decisão

ATENÇÃO: Seja objetivo e baseie-se EXCLUSIVAMENTE no texto fornecido.
Não invente informações ausentes — registre ausências como tais.
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class StructuralExtractorAgent(BaseReviewAgent):
    """Agente de Extração Estrutural (AEE)."""

    agent_id = "structural_extractor"
    agent_version = "0.1.0"

    def __init__(self, llm, **kwargs):
        super().__init__(
            llm=llm,
            output_schema=StructuralAnalysis,
            prompt_template=STRUCTURAL_EXTRACTOR_PROMPT,
            **kwargs,
        )

    # ── Interface obrigatória ──────────────────────────────

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        # O AEE recebe o texto completo pois precisa mapear toda a estrutura
        article_text = (state.raw_text or "")[:12000]  # ~3k tokens

        title = ""
        if state.document_metadata:
            title = state.document_metadata.get("title", "Não informado")

        sections_list = ", ".join(
            list(state.parsed_sections.keys()) if state.parsed_sections else ["N/A"]
        )

        return {
            "article_text": article_text,
            "title": title,
            "sections_list": sections_list,
        }

    def _update_state(
        self, state: ReviewState, output: StructuralAnalysis
    ) -> Dict[str, Any]:
        # Enriquecer o output com metadados do agente
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"structural_analysis": enriched}


# ─────────────────────────────────────────────────────────────
# Factory function para uso no grafo LangGraph
# ─────────────────────────────────────────────────────────────

def create_structural_extractor(llm) -> StructuralExtractorAgent:
    """Instancia o agente com o LLM fornecido."""
    return StructuralExtractorAgent(llm=llm)


def structural_extractor_node(llm):
    """
    Retorna a função nó para o LangGraph.

    Uso no grafo:
        agent = create_structural_extractor(llm)
        graph.add_node("structural", agent.run)
    """
    agent = create_structural_extractor(llm)
    return agent.run
