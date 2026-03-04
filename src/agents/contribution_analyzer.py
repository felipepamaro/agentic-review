"""
AIC — Agente de Identificação e Análise de Contribuição

Responsabilidade epistêmica:
    Avaliar a novidade, relevância e delimitação da contribuição científica
    declarada. Responde às questões centrais de publicabilidade:
    - O artigo apresenta contribuição original ao campo?
    - A contribuição é claramente delimitada?
    - A relevância para a comunidade científica é fundamentada?
    - As afirmações são proporcionais às evidências?

Fundamentação:
    A contribuição é o critério primário de publicabilidade. Sua avaliação
    exige contextualização com o estado da arte, tornando este agente
    fortemente dependente da análise estrutural anterior e da
    contextualização com literatura.

Dependências no grafo:
    structural_analysis (obrigatória) — para entender problema e objetivos
    literature_analysis (recomendada) — para avaliar novidade em contexto
"""

from __future__ import annotations

from typing import Any, Dict

from ..schemas.analysis import ContributionAnalysis, NoveltyLevel
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent


# ─────────────────────────────────────────────────────────────
# Prompt Template
# ─────────────────────────────────────────────────────────────

CONTRIBUTION_ANALYZER_PROMPT = """
Você é um revisor científico sênior especializado em avaliar a originalidade
e relevância de contribuições em pesquisa em Sistemas de Informação.

CONTEXTO DO ARTIGO (extraído pelo agente estrutural):
- Problema de pesquisa: {research_problem}
- Objetivos: {objectives}
- Tipo do artigo: {article_type}
- Metodologia declarada: {declared_methodology}
- Resultados sumariados: {results_summary}
- Conclusões sumariadas: {conclusions_summary}

TEXTO COMPLETO PARA ANÁLISE APROFUNDADA:
{article_text}

INSTRUÇÕES DE AVALIAÇÃO:

1. CONTRIBUIÇÃO DECLARADA
   Identifique o que o autor afirma ser sua contribuição.
   Se não declarada explicitamente, infira com base nos objetivos e resultados.

2. TIPO DE CONTRIBUIÇÃO
   Classifique como: teórica | metodológica | técnica | empírica | artefatual | mista

3. NÍVEL DE NOVIDADE
   Avalie como: high | moderate | low | incremental | none | undetermined
   Justifique com referência ao que é apresentado no artigo.

4. LACUNAS ENDEREÇADAS
   Liste as lacunas do conhecimento que o artigo pretende preencher.
   Se não declaradas, aponte isso como limitação.

5. LACUNAS NÃO ENDEREÇADAS
   Identifique lacunas relevantes para a área que o artigo ignora
   e que poderiam ser esperadas.

6. PROPORÇÃO AFIRMAÇÕES x EVIDÊNCIAS
   Avalie se as conclusões são proporcionais às evidências apresentadas.
   Aponte overpromising ou underpromising.

7. SCORES (0.0 a 1.0)
   - originality_score: originalidade da contribuição
   - delimitation_clarity: clareza na delimitação do escopo

8. PUBLICABILIDADE
   Com base exclusivamente na dimensão de contribuição, emita avaliação
   de publicabilidade: forte | adequada | marginal | insuficiente

9. CADEIA DE RACIOCÍNIO
   Apresente seu raciocínio passo a passo antes de cada conclusão.

IMPORTANTE: Baseie-se estritamente no que está no artigo.
Não penalize o artigo por não fazer o que não propõe fazer.
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class ContributionAnalyzerAgent(BaseReviewAgent):
    """Agente de Identificação de Contribuição (AIC)."""

    agent_id = "contribution_analyzer"
    agent_version = "0.1.0"

    def __init__(self, llm, **kwargs):
        super().__init__(
            llm=llm,
            output_schema=ContributionAnalysis,
            prompt_template=CONTRIBUTION_ANALYZER_PROMPT,
            **kwargs,
        )

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        sa = state.structural_analysis

        # Fallbacks se AEE ainda não executou
        research_problem = getattr(sa, "research_problem", "Não disponível")
        objectives = ", ".join(getattr(sa, "objectives", ["Não disponível"]))
        article_type = getattr(sa, "article_type", "unknown")
        declared_methodology = getattr(sa, "declared_methodology", "Não disponível")
        results_summary = getattr(sa, "results_summary", "Não disponível")
        conclusions_summary = getattr(sa, "conclusions_summary", "Não disponível")

        # Foco nas seções de introdução, trabalhos relacionados e conclusão
        article_text = self._get_section_text(
            state,
            section_keys=["introduction", "introdução", "related", "relacionados",
                          "conclusion", "conclus", "contribution", "contribui"],
            max_chars=8000,
        )

        return {
            "research_problem": research_problem,
            "objectives": objectives,
            "article_type": str(article_type),
            "declared_methodology": declared_methodology,
            "results_summary": results_summary,
            "conclusions_summary": conclusions_summary,
            "article_text": article_text,
        }

    def _update_state(
        self, state: ReviewState, output: ContributionAnalysis
    ) -> Dict[str, Any]:
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"contribution_analysis": enriched}


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def create_contribution_analyzer(llm) -> ContributionAnalyzerAgent:
    return ContributionAnalyzerAgent(llm=llm)


def contribution_analyzer_node(llm):
    agent = create_contribution_analyzer(llm)
    return agent.run
