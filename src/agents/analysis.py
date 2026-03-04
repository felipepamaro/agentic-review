"""
Schemas de saída tipados para cada agente especializado.
Todos os outputs estendem AgentOutput, garantindo rastreabilidade
uniforme de proveniência, modelo utilizado e cadeia de raciocínio.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


# ─────────────────────────────────────────────
# Base
# ─────────────────────────────────────────────

class AgentOutput(BaseModel):
    """Contrato base de saída para todos os agentes."""

    agent_id: str = Field(description="Identificador único do agente")
    agent_version: str = Field(description="Versão semântica do agente")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    model_used: str = Field(description="Nome do modelo LLM utilizado")
    reasoning_trace: str = Field(
        description="Cadeia de raciocínio completa (chain-of-thought)"
    )
    evidence_chunks: List[str] = Field(
        default_factory=list,
        description="IDs dos chunks do artigo que fundamentam a análise",
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confiança estimada do agente (0-1)"
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Alertas emitidos durante a análise",
    )
    tokens_used: Dict[str, int] = Field(
        default_factory=dict,
        description="{'input': N, 'output': N, 'total': N}",
    )


# ─────────────────────────────────────────────
# AEE — Extração Estrutural
# ─────────────────────────────────────────────

class ArticleType(str, Enum):
    EMPIRICAL = "empirical"
    REVIEW = "review"
    THEORETICAL = "theoretical"
    DSR = "design_science"
    CASE_STUDY = "case_study"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class StructuralAnalysis(AgentOutput):
    """Saída do Agente de Extração Estrutural (AEE)."""

    article_type: ArticleType
    research_problem: str = Field(
        description="Problema de pesquisa identificado"
    )
    research_questions: List[str] = Field(
        description="Questões ou hipóteses de pesquisa declaradas"
    )
    objectives: List[str] = Field(description="Objetivos declarados pelo autor")
    declared_methodology: str = Field(
        description="Metodologia declarada na seção correspondente"
    )
    results_summary: str = Field(description="Sumário dos resultados reportados")
    conclusions_summary: str = Field(description="Sumário das conclusões")
    sections_found: List[str] = Field(
        description="Seções identificadas no artigo (ex: Abstract, Introduction…)"
    )
    missing_sections: List[str] = Field(
        default_factory=list,
        description="Seções esperadas não encontradas",
    )
    completeness_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Score de completude estrutural (0=incompleto, 1=completo)",
    )
    has_abstract: bool
    has_keywords: bool
    estimated_pages: Optional[int] = None
    language: str = Field(default="pt-BR")


# ─────────────────────────────────────────────
# AIC — Análise de Contribuição
# ─────────────────────────────────────────────

class NoveltyLevel(str, Enum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    INCREMENTAL = "incremental"
    NONE = "none"
    UNDETERMINED = "undetermined"


class ContributionAnalysis(AgentOutput):
    """Saída do Agente de Identificação de Contribuição (AIC)."""

    contribution_statement: str = Field(
        description="Enunciado da contribuição conforme declarado ou inferido"
    )
    contribution_type: str = Field(
        description="Tipo: teórica, metodológica, técnica, empírica, artefatual"
    )
    novelty_level: NoveltyLevel
    novelty_justification: str = Field(
        description="Justificativa para o nível de novidade atribuído"
    )
    relevance_to_field: str = Field(
        description="Avaliação da relevância para a área de conhecimento"
    )
    delimitation_clarity: float = Field(
        ge=0.0,
        le=1.0,
        description="Clareza na delimitação do escopo da contribuição",
    )
    originality_score: float = Field(ge=0.0, le=1.0)
    gaps_addressed: List[str] = Field(
        description="Lacunas identificadas que o artigo pretende endereçar"
    )
    gaps_not_addressed: List[str] = Field(
        default_factory=list,
        description="Lacunas relevantes não endereçadas pelo artigo",
    )
    claims_vs_evidence: str = Field(
        description="Avaliação da proporção entre afirmações feitas e evidências apresentadas"
    )
    publishability_assessment: str = Field(
        description="Avaliação geral de publicabilidade com base na contribuição"
    )


# ─────────────────────────────────────────────
# AAM — Avaliação Metodológica
# ─────────────────────────────────────────────

class ValidityThreat(BaseModel):
    type: str = Field(
        description="Tipo: interna, externa, de construto, estatística"
    )
    description: str
    severity: str = Field(description="low | medium | high | critical")
    mitigation_found: bool = Field(
        description="O artigo apresenta alguma mitigação para esta ameaça?"
    )


class MethodologyAnalysis(AgentOutput):
    """Saída do Agente de Avaliação Metodológica (AAM)."""

    methodology_type: str = Field(
        description="Ex: survey, experimento controlado, estudo de caso, DSR, GQM…"
    )
    epistemological_stance: str = Field(
        description="Postura epistemológica: positivista, interpretivista, pragmática…"
    )
    methodology_objective_alignment: float = Field(
        ge=0.0,
        le=1.0,
        description="Alinhamento entre método declarado e objetivos de pesquisa",
    )
    validity_threats: List[ValidityThreat] = Field(default_factory=list)
    replication_feasibility: float = Field(
        ge=0.0,
        le=1.0,
        description="Viabilidade de replicação com base na descrição metodológica",
    )
    evidence_sufficiency: float = Field(
        ge=0.0,
        le=1.0,
        description="Suficiência das evidências para suportar as conclusões",
    )
    rigor_score: float = Field(
        ge=0.0, le=1.0, description="Score geral de rigor metodológico"
    )
    missing_methodological_elements: List[str] = Field(default_factory=list)
    ethical_considerations_present: bool = Field(
        description="O artigo menciona considerações éticas relevantes?"
    )
    data_availability_mentioned: bool = Field(
        description="Os dados ou artefatos estão disponíveis ou referenciados?"
    )
    methodological_recommendations: List[str] = Field(
        default_factory=list,
        description="Recomendações de melhoria metodológica",
    )


# ─────────────────────────────────────────────
# ACL — Contextualização com Literatura
# ─────────────────────────────────────────────

class LiteratureAnalysis(AgentOutput):
    """Saída do Agente de Contextualização com Literatura (ACL)."""

    theoretical_foundation_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Qualidade e profundidade do referencial teórico",
    )
    state_of_art_coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Cobertura do estado da arte na área",
    )
    key_missing_works: List[str] = Field(
        description="Obras ou autores relevantes não referenciados"
    )
    seminal_works_cited: List[str] = Field(
        description="Obras seminais da área que foram devidamente citadas"
    )
    recency_assessment: str = Field(
        description="Avaliação da atualidade das referências utilizadas"
    )
    self_citation_pattern: str = Field(
        description="Análise do padrão de autocitação (normal, excessivo, ausente)"
    )
    interdisciplinarity_assessment: str = Field(
        description="Avaliação da interdisciplinaridade do referencial"
    )
    literature_review_quality: str = Field(
        description="Avaliação qualitativa geral da revisão de literatura"
    )
    positioning_in_field: str = Field(
        description="Como o artigo se posiciona em relação às correntes do campo"
    )


# ─────────────────────────────────────────────
# AVR — Verificação de Referências
# ─────────────────────────────────────────────

class ReferenceIssue(BaseModel):
    reference_index: int = Field(description="Posição na lista de referências")
    reference_text: str
    issue_type: str = Field(
        description="format_error | missing_field | potentially_hallucinated | citation_mismatch | broken_url"
    )
    description: str
    severity: str = Field(description="low | medium | high")


class ReferenceVerification(AgentOutput):
    """Saída do Agente de Verificação de Referências (AVR)."""

    total_references: int
    well_formed_count: int
    issues_found: List[ReferenceIssue] = Field(default_factory=list)
    potentially_hallucinated: List[str] = Field(
        default_factory=list,
        description="Referências que não puderam ser verificadas e apresentam padrões suspeitos",
    )
    citation_consistency_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Consistência entre citações no texto e lista de referências",
    )
    format_standard_used: str = Field(
        description="Padrão de formatação identificado: ABNT, APA, IEEE, outro"
    )
    format_consistency_score: float = Field(
        ge=0.0, le=1.0, description="Consistência na aplicação do padrão"
    )
    uncited_references: List[int] = Field(
        default_factory=list,
        description="Índices de referências na lista que não aparecem no texto",
    )
    undefined_citations: List[str] = Field(
        default_factory=list,
        description="Citações no texto sem correspondência na lista de referências",
    )
    overall_reference_quality: float = Field(ge=0.0, le=1.0)


# ─────────────────────────────────────────────
# AACT — Análise de Clareza Textual
# ─────────────────────────────────────────────

class TextualIssue(BaseModel):
    section: str
    issue_type: str = Field(
        description="ambiguity | inconsistency | jargon | passive_overuse | structure | other"
    )
    description: str
    excerpt: Optional[str] = Field(
        default=None, description="Trecho problemático (máximo 150 caracteres)"
    )
    suggestion: Optional[str] = None


class ClarityAnalysis(AgentOutput):
    """Saída do Agente de Análise de Clareza Textual (AACT)."""

    abstract_quality: float = Field(ge=0.0, le=1.0)
    abstract_completeness: str = Field(
        description="Avalia se o abstract cobre: contexto, problema, método, resultados, conclusão"
    )
    title_adequacy: float = Field(
        ge=0.0,
        le=1.0,
        description="Adequação do título ao conteúdo do artigo",
    )
    writing_clarity: float = Field(ge=0.0, le=1.0)
    terminological_consistency: float = Field(
        ge=0.0,
        le=1.0,
        description="Uso consistente de termos técnicos ao longo do texto",
    )
    argumentation_quality: float = Field(
        ge=0.0,
        le=1.0,
        description="Qualidade da estrutura argumentativa (introdução → desenvolvimento → conclusão)",
    )
    structural_coherence: float = Field(
        ge=0.0,
        le=1.0,
        description="Coerência entre seções: objetivos, metodologia, resultados e conclusões",
    )
    introduction_quality: float = Field(ge=0.0, le=1.0)
    conclusion_quality: float = Field(ge=0.0, le=1.0)
    textual_issues: List[TextualIssue] = Field(default_factory=list)
    language_adequacy: str = Field(
        description="Avaliação da adequação da linguagem ao público-alvo acadêmico"
    )
    overall_readability: float = Field(ge=0.0, le=1.0)


# ─────────────────────────────────────────────
# Integrador — Síntese Final
# ─────────────────────────────────────────────

class EvaluationScore(str, Enum):
    STRONG_ACCEPT = "strong_accept"
    ACCEPT = "accept"
    WEAK_ACCEPT = "weak_accept"
    BORDERLINE = "borderline"
    WEAK_REJECT = "weak_reject"
    REJECT = "reject"
    STRONG_REJECT = "strong_reject"


class DimensionScore(BaseModel):
    dimension: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0, description="Peso na composição final")
    justification: str


class IntegratedReview(BaseModel):
    """Saída do Agente Integrador — síntese de todas as análises."""

    review_id: str
    overall_recommendation: EvaluationScore
    recommendation_justification: str = Field(
        description="Justificativa detalhada para a recomendação final"
    )
    dimension_scores: List[DimensionScore]
    weighted_final_score: float = Field(ge=0.0, le=1.0)
    critical_issues: List[str] = Field(
        description="Problemas críticos que impedem publicação no estado atual"
    )
    major_revisions: List[str] = Field(
        description="Revisões maiores necessárias antes da reaceitação"
    )
    minor_revisions: List[str] = Field(
        description="Ajustes menores recomendados"
    )
    strengths: List[str] = Field(description="Pontos fortes identificados")
    conflicting_signals: List[str] = Field(
        default_factory=list,
        description="Sinais contraditórios entre dimensões (ex: metodologia forte + contribuição fraca)",
    )
    confidence_level: float = Field(
        ge=0.0,
        le=1.0,
        description="Confiança geral do sistema na avaliação integrada",
    )
    requires_human_review: bool = Field(
        description="Flag para indicar que revisão humana é especialmente recomendada"
    )
    human_review_reason: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Validação Humana (HITL)
# ─────────────────────────────────────────────

class HumanValidation(BaseModel):
    validator_id: str
    validator_role: str = Field(description="editor | reviewer | area_chair")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    approved: bool
    modifications_applied: Optional[str] = None
    override_recommendation: Optional[EvaluationScore] = None
    override_justification: Optional[str] = None
    additional_notes: Optional[str] = None
