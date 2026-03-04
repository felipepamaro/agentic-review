"""
AACT — Agente de Análise de Clareza Textual

Responsabilidade epistêmica:
    Avaliar a qualidade comunicativa do artigo científico como dimensão
    autônoma de qualidade, frequentemente subavaliada em revisões técnicas.

    A clareza textual abrange:
    - Qualidade e completude do abstract
    - Adequação e especificidade do título
    - Coerência da estrutura argumentativa
    - Consistência terminológica ao longo do texto
    - Qualidade da introdução (contextualização → problema → objetivo)
    - Qualidade das conclusões (síntese → implicações → trabalhos futuros)
    - Identificação de problemas textuais específicos

Perspectiva epistemológica:
    A comunicação científica eficaz é condição necessária (não suficiente)
    para o avanço do conhecimento. Um artigo com boa metodologia e
    contribuição original pode ter impacto limitado por clareza insuficiente.
    Este agente avalia a dimensão comunicativa independentemente das demais.

Dependências no grafo:
    structural_analysis (recomendada) — para orientar avaliação de coerência
"""

from __future__ import annotations

from typing import Any, Dict

from ..schemas.analysis import ClarityAnalysis, TextualIssue
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent


# ─────────────────────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────────────────────

CLARITY_ANALYZER_PROMPT = """
Você é um especialista em comunicação científica e redação acadêmica,
com experiência em avaliação de artigos para periódicos e conferências
de Sistemas de Informação.

CONTEXTO ESTRUTURAL (da análise estrutural anterior):
- Tipo do artigo: {article_type}
- Objetivos declarados: {objectives}
- Metodologia declarada: {declared_methodology}
- Completude estrutural: {completeness_score}

ABSTRACT/RESUMO:
{abstract_text}

TÍTULO:
{title}

INTRODUÇÃO:
{introduction_text}

CONCLUSÃO:
{conclusion_text}

AMOSTRA DO TEXTO COMPLETO (seções intermediárias):
{body_sample}

INSTRUÇÕES DE AVALIAÇÃO:

1. QUALIDADE DO ABSTRACT (0.0–1.0)
   Um abstract científico bem estruturado deve cobrir:
   - Contexto e motivação
   - Problema ou lacuna endereçada
   - Método/abordagem utilizada
   - Principais resultados
   - Conclusão e implicações
   
   Avalie a cobertura desses elementos e a clareza da escrita.
   Em "abstract_completeness", descreva quais elementos estão presentes ou ausentes.

2. ADEQUAÇÃO DO TÍTULO (0.0–1.0)
   O título deve ser:
   - Específico (não vago ou genérico)
   - Informativo sobre o conteúdo
   - Adequado ao público-alvo
   - Livre de jargão desnecessário
   - Consistente com o conteúdo real do artigo

3. CLAREZA DA ESCRITA (0.0–1.0)
   Avalie a legibilidade geral:
   - Sentenças excessivamente longas ou complexas
   - Ambiguidade de expressões
   - Uso excessivo de voz passiva
   - Parágrafos sem tópico frasal claro

4. CONSISTÊNCIA TERMINOLÓGICA (0.0–1.0)
   - O artigo usa os mesmos termos para os mesmos conceitos?
   - Conceitos centrais são definidos antes de serem usados?
   - Há mistura de terminologias de diferentes tradições?

5. QUALIDADE DA ESTRUTURA ARGUMENTATIVA (0.0–1.0)
   Avalie o fluxo lógico: contexto → problema → solução → evidência → conclusão.
   A narrativa conduz o leitor com clareza?

6. COERÊNCIA ESTRUTURAL (0.0–1.0)
   Os objetivos declarados na introdução são respondidos nas conclusões?
   Há alinhamento entre: objetivos ↔ método ↔ resultados ↔ conclusões?

7. QUALIDADE DA INTRODUÇÃO (0.0–1.0)
   A introdução: contextualiza o problema, justifica a relevância,
   declara os objetivos e apresenta a estrutura do artigo?

8. QUALIDADE DA CONCLUSÃO (0.0–1.0)
   A conclusão: sintetiza os resultados, responde às questões de pesquisa,
   discute implicações e aponta trabalhos futuros?

9. PROBLEMAS TEXTUAIS ESPECÍFICOS
   Para cada problema encontrado, informe:
   - section: em qual seção ocorre
   - issue_type: ambiguity | inconsistency | jargon | passive_overuse | structure | other
   - description: descrição clara do problema
   - excerpt: trecho problemático (máx. 150 chars)
   - suggestion: sugestão de melhoria

10. ADEQUAÇÃO DA LINGUAGEM
    A linguagem é adequada ao público acadêmico do campo?
    Avalie: muito técnica | adequada | muito coloquial | inconsistente

11. CADEIA DE RACIOCÍNIO
    Justifique os scores mais baixos com exemplos concretos do texto.
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class ClarityAnalyzerAgent(BaseReviewAgent):
    """Agente de Análise de Clareza Textual (AACT)."""

    agent_id = "clarity_analyzer"
    agent_version = "0.1.0"

    def __init__(self, llm, **kwargs):
        super().__init__(
            llm=llm,
            output_schema=ClarityAnalysis,
            prompt_template=CLARITY_ANALYZER_PROMPT,
            **kwargs,
        )

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        sa = state.structural_analysis

        article_type = str(getattr(sa, "article_type", "unknown"))
        objectives = ", ".join(getattr(sa, "objectives", ["Não disponível"]))
        declared_methodology = getattr(sa, "declared_methodology", "Não disponível")
        completeness_score = getattr(sa, "completeness_score", "N/A")

        # Extrai título
        title = "Não informado"
        if state.document_metadata:
            title = state.document_metadata.get("title", "Não informado")

        # Extrai abstract
        abstract_text = self._get_section_text(
            state,
            section_keys=["abstract", "resumo"],
            max_chars=2000,
        )

        # Extrai introdução
        introduction_text = self._get_section_text(
            state,
            section_keys=["introduction", "introdução", "1."],
            max_chars=3000,
        )

        # Extrai conclusão
        conclusion_text = self._get_section_text(
            state,
            section_keys=["conclusion", "conclus", "final consideration",
                          "considerações finais"],
            max_chars=2500,
        )

        # Amostra das seções intermediárias
        body_sample = self._get_section_text(
            state,
            section_keys=["result", "resultado", "discussion", "discussão",
                          "analysis", "análise"],
            max_chars=3000,
        )

        return {
            "article_type": article_type,
            "objectives": objectives,
            "declared_methodology": declared_methodology,
            "completeness_score": str(completeness_score),
            "title": title,
            "abstract_text": abstract_text or "Abstract não identificado.",
            "introduction_text": introduction_text or "Introdução não identificada.",
            "conclusion_text": conclusion_text or "Conclusão não identificada.",
            "body_sample": body_sample or "Sem amostra disponível.",
        }

    def _update_state(
        self, state: ReviewState, output: ClarityAnalysis
    ) -> Dict[str, Any]:
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"clarity_analysis": enriched}


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def create_clarity_analyzer(llm) -> ClarityAnalyzerAgent:
    return ClarityAnalyzerAgent(llm=llm)


def clarity_analyzer_node(llm):
    agent = create_clarity_analyzer(llm)
    return agent.run
