"""
ReviewState — Estado global e imutável do pipeline LangGraph.
Cada agente recebe este estado, aplica sua transformação
e retorna apenas as chaves que modificou (padrão reducer).
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from .analysis import (
    StructuralAnalysis,
    ContributionAnalysis,
    MethodologyAnalysis,
    LiteratureAnalysis,
    ReferenceVerification,
    ClarityAnalysis,
    IntegratedReview,
    HumanValidation,
    EvaluationScore,
)


class ExecutionStep(BaseModel):
    agent_id: str
    status: str  # started | completed | failed | skipped
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    elapsed_seconds: Optional[float] = None
    model_used: Optional[str] = None
    tokens_input: int = 0
    tokens_output: int = 0
    cost_usd: float = 0.0
    error_message: Optional[str] = None


class ReviewState(BaseModel):
    """
    Estado completo e rastreável de uma execução de revisão.
    Campos são None até que o agente responsável os preencha.
    """

    # ── Identificação ──────────────────────────────────────
    review_id: str
    article_id: str
    journal_id: str = "default"
    submission_date: datetime = Field(default_factory=datetime.utcnow)

    # ── Documento processado ───────────────────────────────
    raw_text: Optional[str] = None          # Texto extraído do PDF
    parsed_sections: Optional[Dict[str, str]] = None  # {secao: texto}
    document_metadata: Optional[Dict[str, Any]] = None
    vector_collection_id: Optional[str] = None
    chunks_count: int = 0
    is_anonymized: bool = False

    # ── Saídas dos agentes ─────────────────────────────────
    structural_analysis: Optional[StructuralAnalysis] = None
    contribution_analysis: Optional[ContributionAnalysis] = None
    methodology_analysis: Optional[MethodologyAnalysis] = None
    literature_analysis: Optional[LiteratureAnalysis] = None
    reference_verification: Optional[ReferenceVerification] = None
    clarity_analysis: Optional[ClarityAnalysis] = None
    integrated_review: Optional[IntegratedReview] = None

    # ── Validação Humana ───────────────────────────────────
    human_validation: Optional[HumanValidation] = None
    hitl_requested: bool = False
    hitl_completed: bool = False

    # ── Relatório Final ────────────────────────────────────
    final_report_markdown: Optional[str] = None
    final_report_pdf_path: Optional[str] = None
    report_generated_at: Optional[datetime] = None

    # ── Rastreabilidade de execução ────────────────────────
    execution_steps: List[ExecutionStep] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)

    # ── Métricas agregadas ─────────────────────────────────
    total_tokens_input: int = 0
    total_tokens_output: int = 0
    total_cost_usd: float = 0.0
    total_elapsed_seconds: float = 0.0
    pipeline_version: str = "0.1.0"

    class Config:
        use_enum_values = True

    # ── Helpers ───────────────────────────────────────────

    def add_step(self, step: ExecutionStep) -> "ReviewState":
        """Retorna novo estado com step adicionado."""
        return self.copy(
            update={
                "execution_steps": self.execution_steps + [step],
                "total_tokens_input": self.total_tokens_input + step.tokens_input,
                "total_tokens_output": self.total_tokens_output + step.tokens_output,
                "total_cost_usd": self.total_cost_usd + step.cost_usd,
                "total_elapsed_seconds": self.total_elapsed_seconds
                + (step.elapsed_seconds or 0.0),
            }
        )

    def add_error(self, error: str) -> "ReviewState":
        return self.copy(update={"errors": self.errors + [error]})

    def all_analyses_complete(self) -> bool:
        return all(
            [
                self.structural_analysis is not None,
                self.contribution_analysis is not None,
                self.methodology_analysis is not None,
                self.literature_analysis is not None,
                self.reference_verification is not None,
                self.clarity_analysis is not None,
            ]
        )

    def get_available_scores(self) -> Dict[str, float]:
        scores = {}
        if self.structural_analysis:
            scores["structural"] = self.structural_analysis.completeness_score
        if self.contribution_analysis:
            scores["contribution"] = self.contribution_analysis.originality_score
        if self.methodology_analysis:
            scores["methodology"] = self.methodology_analysis.rigor_score
        if self.literature_analysis:
            scores["literature"] = self.literature_analysis.theoretical_foundation_score
        if self.reference_verification:
            scores["references"] = self.reference_verification.overall_reference_quality
        if self.clarity_analysis:
            scores["clarity"] = self.clarity_analysis.overall_readability
        return scores
