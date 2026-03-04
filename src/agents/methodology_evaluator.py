"""
AAM — Agente de Avaliação Metodológica

Responsabilidade epistêmica:
    Avaliar a adequação, rigor e consistência do design metodológico
    em relação aos objetivos declarados pelo artigo. Este agente opera
    como um metodologista especializado, verificando coerência interna
    e identificando ameaças à validade não tratadas.

Critérios de avaliação (baseados em Wieringa, 2014; Runeson & Höst, 2009):
    - Alinhamento entre epistemologia, método e técnicas
    - Ameaças à validade (interna, externa, de construto, estatística)
    - Suficiência e adequação das evidências apresentadas
    - Viabilidade de replicação
    - Considerações éticas e disponibilidade de dados

Dependências no grafo:
    structural_analysis (obrigatória) — tipo e metodologia declarada
"""

from __future__ import annotations

from typing import Any, Dict

from ..schemas.analysis import MethodologyAnalysis, ValidityThreat
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent


# ─────────────────────────────────────────────────────────────
# Critérios por tipo de artigo (injetados no prompt)
# ─────────────────────────────────────────────────────────────

METHODOLOGY_CRITERIA_BY_TYPE: Dict[str, str] = {
    "empirical": """
    Para artigos EMPÍRICOS, avalie especialmente:
    - Descrição do protocolo de coleta de dados
    - Tamanho e critérios de seleção da amostra/participantes
    - Instrumentos de medição e validade dos construtos
    - Procedimentos de análise de dados
    - Ameaças à validade interna e externa
    - Aprovação ética (quando aplicável)
    """,
    "design_science": """
    Para artigos de DESIGN SCIENCE RESEARCH (DSR), avalie:
    - Identificação clara do problema e motivação
    - Definição dos objetivos da solução
    - Design e desenvolvimento do artefato
    - Demonstração (como o artefato foi instanciado)
    - Avaliação (critérios e método de avaliação do artefato)
    - Comunicação (contribuição para a teoria)
    - Alinhamento com Hevner et al. (2004) ou Peffers et al. (2007)
    """,
    "review": """
    Para REVISÕES SISTEMÁTICAS ou mapeamentos, avalie:
    - Protocolo de busca (bases, termos, período)
    - Critérios de inclusão e exclusão
    - Processo de seleção (número de estudos por fase)
    - Extração e síntese dos dados
    - Avaliação da qualidade dos estudos primários
    - Ameaças à validade da revisão
    """,
    "case_study": """
    Para ESTUDOS DE CASO, avalie (Yin, 2018):
    - Proposições teóricas ou questões orientadoras
    - Seleção e justificativa do(s) caso(s)
    - Fontes de evidência e triangulação
    - Protocolo do estudo de caso
    - Validade do construto, interna, externa e confiabilidade
    """,
    "theoretical": """
    Para artigos TEÓRICOS, avalie:
    - Coerência e completude do arcabouço teórico
    - Fundamentação nas teorias existentes
    - Testabilidade das proposições (se aplicável)
    - Clareza das definições conceituais
    - Comparação com frameworks existentes
    """,
    "default": """
    Avalie os aspectos metodológicos gerais:
    - Adequação do método aos objetivos
    - Clareza e replicabilidade do procedimento
    - Suficiência das evidências
    - Ameaças à validade relevantes
    """,
}


METHODOLOGY_EVALUATOR_PROMPT = """
Você é um especialista em metodologia de pesquisa em Sistemas de Informação,
com profundo conhecimento em avaliação de rigor e adequação metodológica.

CONTEXTO DO ARTIGO:
- Tipo: {article_type}
- Metodologia declarada: {declared_methodology}
- Problema de pesquisa: {research_problem}
- Objetivos: {objectives}
- Questões de pesquisa: {research_questions}

{specific_criteria}

SEÇÕES METODOLÓGICAS DO ARTIGO:
{methodology_text}

INSTRUÇÕES DE AVALIAÇÃO:

1. TIPO E POSTURA EPISTEMOLÓGICA
   Identifique o tipo metodológico real (pode diferir do declarado).
   Identifique a postura epistemológica: positivista | interpretivista | pragmática | crítica.

2. ALINHAMENTO MÉTODO-OBJETIVOS (0.0–1.0)
   O método escolhido é adequado para responder às questões de pesquisa?
   Justifique com argumentos metodológicos específicos.

3. AMEAÇAS À VALIDADE
   Para cada ameaça identificada, especifique:
   - Tipo (interna | externa | construto | estatística)
   - Descrição concreta
   - Severidade (low | medium | high | critical)
   - Se o artigo apresenta mitigação

4. REPLICABILIDADE (0.0–1.0)
   A descrição é suficiente para que outro pesquisador replique o estudo?

5. SUFICIÊNCIA DE EVIDÊNCIAS (0.0–1.0)
   As evidências apresentadas são suficientes para suportar as conclusões?

6. ELEMENTOS METODOLÓGICOS FALTANTES
   Liste elementos que deveriam estar presentes mas estão ausentes.

7. CONSIDERAÇÕES ÉTICAS
   O artigo menciona considerações éticas (consentimento, anonimização, etc.)?

8. DISPONIBILIDADE DE DADOS/ARTEFATOS
   Os dados, código ou artefatos estão disponíveis ou referenciados?

9. RECOMENDAÇÕES
   Liste recomendações específicas e acionáveis para melhoria metodológica.

10. CADEIA DE RACIOCÍNIO
    Apresente raciocínio explícito para os scores atribuídos.
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class MethodologyEvaluatorAgent(BaseReviewAgent):
    """Agente de Avaliação Metodológica (AAM)."""

    agent_id = "methodology_evaluator"
    agent_version = "0.1.0"

    def __init__(self, llm, **kwargs):
        super().__init__(
            llm=llm,
            output_schema=MethodologyAnalysis,
            prompt_template=METHODOLOGY_EVALUATOR_PROMPT,
            **kwargs,
        )

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        sa = state.structural_analysis

        article_type = str(getattr(sa, "article_type", "unknown"))
        declared_methodology = getattr(sa, "declared_methodology", "Não disponível")
        research_problem = getattr(sa, "research_problem", "Não disponível")
        objectives = ", ".join(getattr(sa, "objectives", ["Não disponível"]))
        research_questions = ", ".join(
            getattr(sa, "research_questions", ["Não declaradas"])
        )

        # Critérios específicos por tipo de artigo
        specific_criteria = METHODOLOGY_CRITERIA_BY_TYPE.get(
            article_type, METHODOLOGY_CRITERIA_BY_TYPE["default"]
        )

        # Foca nas seções metodológicas
        methodology_text = self._get_section_text(
            state,
            section_keys=[
                "method", "metodolog", "research design", "design",
                "procedure", "procedimento", "protocol", "protocolo",
                "experiment", "experimento", "study", "estudo",
                "evaluation", "avaliação", "data collection", "coleta",
            ],
            max_chars=8000,
        )

        return {
            "article_type": article_type,
            "declared_methodology": declared_methodology,
            "research_problem": research_problem,
            "objectives": objectives,
            "research_questions": research_questions,
            "specific_criteria": specific_criteria,
            "methodology_text": methodology_text,
        }

    def _update_state(
        self, state: ReviewState, output: MethodologyAnalysis
    ) -> Dict[str, Any]:
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"methodology_analysis": enriched}


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def create_methodology_evaluator(llm) -> MethodologyEvaluatorAgent:
    return MethodologyEvaluatorAgent(llm=llm)


def methodology_evaluator_node(llm):
    agent = create_methodology_evaluator(llm)
    return agent.run
