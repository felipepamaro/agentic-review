"""
Camada de Agentes — Scientific Review MAS

Este módulo expõe uma API limpa para instanciação dos agentes
e fornece a factory centralizada AgentFactory, que gerencia
a criação e configuração de todos os agentes com base em um
LLM e configurações opcionais.

Uso rápido:
    from src.agents import AgentFactory
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    factory = AgentFactory(llm=llm)

    # Nós prontos para o LangGraph
    nodes = factory.build_all_nodes()
    graph.add_node("structural", nodes["structural"])
    graph.add_node("contribution", nodes["contribution"])
    ...
"""

from .base_agent import BaseReviewAgent
from .structural_extractor import (
    StructuralExtractorAgent,
    create_structural_extractor,
)
from .contribution_analyzer import (
    ContributionAnalyzerAgent,
    create_contribution_analyzer,
)
from .methodology_evaluator import (
    MethodologyEvaluatorAgent,
    create_methodology_evaluator,
)
from .literature_contextualizer import (
    LiteratureContextualizerAgent,
    create_literature_contextualizer,
)
from .reference_verifier import (
    ReferenceVerifierAgent,
    create_reference_verifier,
)
from .clarity_analyzer import (
    ClarityAnalyzerAgent,
    create_clarity_analyzer,
)
from .integrator import (
    IntegratorAgent,
    ReportGeneratorAgent,
    create_integrator,
    create_report_generator,
    DEFAULT_DIMENSION_WEIGHTS,
)

from typing import Any, Callable, Dict, Optional


class AgentFactory:
    """
    Factory centralizada para criação e configuração de todos os agentes.

    Centraliza a lógica de instanciação e permite configurar
    modelos diferentes por agente via models_config.

    Parameters
    ----------
    llm : BaseChatModel
        LLM padrão — usado quando não há config específica por agente.
    models_config : dict, optional
        Dicionário de override por agente: {"structural": llm_leve, ...}
    vector_store : optional
        Instância do vector store para o agente de literatura (modo RAG).
    enable_crossref : bool
        Habilita verificação de DOIs via CrossRef API no AVR.
    dimension_weights : dict, optional
        Pesos por dimensão para o integrador.
    """

    def __init__(
        self,
        llm,
        models_config: Optional[Dict[str, Any]] = None,
        vector_store=None,
        enable_crossref: bool = False,
        dimension_weights: Optional[Dict[str, float]] = None,
    ):
        self.llm = llm
        self.models_config = models_config or {}
        self.vector_store = vector_store
        self.enable_crossref = enable_crossref
        self.dimension_weights = dimension_weights

    def _get_llm(self, agent_key: str):
        """Retorna LLM específico do agente ou o padrão."""
        return self.models_config.get(agent_key, self.llm)

    def build_structural_extractor(self) -> StructuralExtractorAgent:
        return create_structural_extractor(self._get_llm("structural"))

    def build_contribution_analyzer(self) -> ContributionAnalyzerAgent:
        return create_contribution_analyzer(self._get_llm("contribution"))

    def build_methodology_evaluator(self) -> MethodologyEvaluatorAgent:
        return create_methodology_evaluator(self._get_llm("methodology"))

    def build_literature_contextualizer(self) -> LiteratureContextualizerAgent:
        return create_literature_contextualizer(
            self._get_llm("literature"), self.vector_store
        )

    def build_reference_verifier(self) -> ReferenceVerifierAgent:
        return create_reference_verifier(
            self._get_llm("references"), self.enable_crossref
        )

    def build_clarity_analyzer(self) -> ClarityAnalyzerAgent:
        return create_clarity_analyzer(self._get_llm("clarity"))

    def build_integrator(self) -> IntegratorAgent:
        return create_integrator(
            self._get_llm("integrator"), self.dimension_weights
        )

    def build_report_generator(self) -> ReportGeneratorAgent:
        return create_report_generator()

    def build_all_nodes(self) -> Dict[str, Callable]:
        """
        Constrói e retorna todos os nós prontos para registro no LangGraph.

        Returns
        -------
        dict
            Mapeamento {nome_do_nó: função_run} para uso direto em
            graph.add_node(nome, função).
        """
        return {
            "structural":    self.build_structural_extractor().run,
            "contribution":  self.build_contribution_analyzer().run,
            "methodology":   self.build_methodology_evaluator().run,
            "literature":    self.build_literature_contextualizer().run,
            "references":    self.build_reference_verifier().run,
            "clarity":       self.build_clarity_analyzer().run,
            "integrate":     self.build_integrator().run,
            "generate_report": self.build_report_generator().run,
        }


__all__ = [
    # Classes
    "BaseReviewAgent",
    "StructuralExtractorAgent",
    "ContributionAnalyzerAgent",
    "MethodologyEvaluatorAgent",
    "LiteratureContextualizerAgent",
    "ReferenceVerifierAgent",
    "ClarityAnalyzerAgent",
    "IntegratorAgent",
    "ReportGeneratorAgent",
    # Factory
    "AgentFactory",
    # Factories individuais
    "create_structural_extractor",
    "create_contribution_analyzer",
    "create_methodology_evaluator",
    "create_literature_contextualizer",
    "create_reference_verifier",
    "create_clarity_analyzer",
    "create_integrator",
    "create_report_generator",
    # Constantes
    "DEFAULT_DIMENSION_WEIGHTS",
]
