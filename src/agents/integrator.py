"""
Agente Integrador (AI) + Gerador de Relatório

Responsabilidade epistêmica:
    Consolidar as avaliações parciais produzidas pelos seis agentes
    especializados, identificar convergências e divergências entre dimensões,
    construir uma avaliação holística coerente e gerar o relatório final
    formatado segundo o template do periódico.

    O integrador NÃO simplesmente agrega scores por média — ele raciocina
    sobre os padrões emergentes das análises, identifica sinais conflitantes
    e constrói uma narrativa de avaliação coerente.

Princípio de ponderação:
    Os pesos por dimensão são configuráveis e devem refletir os critérios
    editoriais do periódico. Os valores padrão abaixo são baseados nas
    diretrizes de conferências da área de SI (ex: SBSI, WCAMA).

Dependências no grafo:
    TODAS as seis análises especializadas (obrigatórias para execução completa)
    O integrador opera com degradação graciosa: se alguma análise está ausente,
    registra a ausência e ajusta os pesos proporcionalmente.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..schemas.analysis import (
    IntegratedReview,
    EvaluationScore,
    DimensionScore,
    StructuralAnalysis,
    ContributionAnalysis,
    MethodologyAnalysis,
    LiteratureAnalysis,
    ReferenceVerification,
    ClarityAnalysis,
)
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent
from ..observability import StructuredLogger

logger = StructuredLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Pesos por dimensão (configuráveis por periódico)
# ─────────────────────────────────────────────────────────────

DEFAULT_DIMENSION_WEIGHTS: Dict[str, float] = {
    "contribution":  0.30,   # Dimensão mais crítica para publicabilidade
    "methodology":   0.25,   # Rigor metodológico
    "literature":    0.20,   # Contextualização
    "clarity":       0.12,   # Comunicação científica
    "references":    0.08,   # Consistência bibliográfica
    "structural":    0.05,   # Completude formal
}


def map_score_to_recommendation(score: float) -> EvaluationScore:
    """
    Mapeia score contínuo (0.0–1.0) para recomendação categórica.
    Thresholds calibrados empiricamente — devem ser ajustados com dados reais.
    """
    if score >= 0.85:
        return EvaluationScore.STRONG_ACCEPT
    elif score >= 0.75:
        return EvaluationScore.ACCEPT
    elif score >= 0.65:
        return EvaluationScore.WEAK_ACCEPT
    elif score >= 0.55:
        return EvaluationScore.BORDERLINE
    elif score >= 0.40:
        return EvaluationScore.WEAK_REJECT
    elif score >= 0.25:
        return EvaluationScore.REJECT
    else:
        return EvaluationScore.STRONG_REJECT


# ─────────────────────────────────────────────────────────────
# Prompt do Integrador
# ─────────────────────────────────────────────────────────────

INTEGRATOR_PROMPT = """
Você é um editor científico sênior responsável por sintetizar avaliações
especializadas de um artigo científico em um parecer final coerente e fundamentado.

ANÁLISES ESPECIALIZADAS DISPONÍVEIS:

=== ANÁLISE ESTRUTURAL ===
{structural_summary}

=== ANÁLISE DE CONTRIBUIÇÃO ===
{contribution_summary}

=== ANÁLISE METODOLÓGICA ===
{methodology_summary}

=== ANÁLISE DE LITERATURA ===
{literature_summary}

=== VERIFICAÇÃO DE REFERÊNCIAS ===
{references_summary}

=== ANÁLISE DE CLAREZA TEXTUAL ===
{clarity_summary}

=== SCORES PRÉ-CALCULADOS ===
{scores_json}

=== AVISOS E CONFLITOS DETECTADOS ===
{warnings_and_conflicts}

INSTRUÇÕES DE INTEGRAÇÃO:

1. ANÁLISE HOLÍSTICA
   Considere o artigo como um todo. Sinais fortes em uma dimensão podem
   compensar limitações em outras, mas alguns critérios são eliminatórios
   (ex: contribuição nula ou metodologia fundamentalmente inadequada).

2. IDENTIFICAÇÃO DE CONFLITOS
   Liste explicitamente quaisquer sinais contraditórios entre dimensões.
   Ex: "metodologia rigorosa mas contribuição marginal" ou
   "boa contribuição mas evidências insuficientes".

3. RECOMENDAÇÃO FINAL
   Com base na análise integrada E nos scores ponderados, emita uma
   recomendação: strong_accept | accept | weak_accept | borderline |
   weak_reject | reject | strong_reject
   
   IMPORTANTE: A recomendação deve ser CONSISTENTE com a justificativa.

4. PROBLEMAS CRÍTICOS
   Liste apenas os problemas que efetivamente impedem a publicação.
   Seja específico — evite generalidades como "metodologia fraca".

5. REVISÕES MAIORES
   Liste revisões substanciais necessárias (caso a recomendação seja
   borderline, weak_accept ou weak_reject revisável).

6. REVISÕES MENORES
   Liste ajustes pontuais recomendados.

7. PONTOS FORTES
   Liste os aspectos mais relevantes e positivos do artigo.

8. CONFIANÇA DO SISTEMA
   Avalie de 0.0 a 1.0 a confiança na avaliação integrada.
   Reduza se: análises faltantes, sinais muito contraditórios,
   artigo de domínio muito especializado.

9. FLAG HUMAN REVIEW
   Indique se revisão humana é especialmente recomendada e por quê.

10. CADEIA DE RACIOCÍNIO
    Apresente o raciocínio integrativo explicitamente antes das conclusões.
"""


# ─────────────────────────────────────────────────────────────
# Agente Integrador
# ─────────────────────────────────────────────────────────────

class IntegratorAgent(BaseReviewAgent):
    """Agente Integrador: sintetiza todas as análises em parecer final."""

    agent_id = "integrator"
    agent_version = "0.1.0"

    def __init__(
        self,
        llm,
        dimension_weights: Optional[Dict[str, float]] = None,
        **kwargs,
    ):
        super().__init__(
            llm=llm,
            output_schema=IntegratedReview,
            prompt_template=INTEGRATOR_PROMPT,
            **kwargs,
        )
        self.weights = dimension_weights or DEFAULT_DIMENSION_WEIGHTS

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        # Formata resumo de cada análise
        structural_summary   = self._fmt_structural(state.structural_analysis)
        contribution_summary = self._fmt_contribution(state.contribution_analysis)
        methodology_summary  = self._fmt_methodology(state.methodology_analysis)
        literature_summary   = self._fmt_literature(state.literature_analysis)
        references_summary   = self._fmt_references(state.reference_verification)
        clarity_summary      = self._fmt_clarity(state.clarity_analysis)

        # Scores pré-calculados
        scores = state.get_available_scores()
        weighted_score = self._calculate_weighted_score(scores)
        scores["weighted_average"] = round(weighted_score, 3)
        scores_json = json.dumps(scores, indent=2, ensure_ascii=False)

        # Conflitos e avisos
        warnings_and_conflicts = self._detect_conflicts(state)

        return {
            "structural_summary": structural_summary,
            "contribution_summary": contribution_summary,
            "methodology_summary": methodology_summary,
            "literature_summary": literature_summary,
            "references_summary": references_summary,
            "clarity_summary": clarity_summary,
            "scores_json": scores_json,
            "warnings_and_conflicts": warnings_and_conflicts,
        }

    def _update_state(
        self, state: ReviewState, output: IntegratedReview
    ) -> Dict[str, Any]:
        # Garante que o review_id está preenchido
        enriched = output.copy(update={"review_id": state.review_id})
        return {"integrated_review": enriched}

    # ── Formatadores de sumário por agente ─────────────────

    def _fmt_structural(self, sa: Optional[StructuralAnalysis]) -> str:
        if not sa:
            return "⚠️ Análise estrutural não disponível."
        return (
            f"Tipo: {sa.article_type} | Completude: {sa.completeness_score:.2f}\n"
            f"Problema: {sa.research_problem[:200]}\n"
            f"Objetivos: {', '.join(sa.objectives[:3])}\n"
            f"Seções ausentes: {', '.join(sa.missing_sections) or 'nenhuma'}\n"
            f"Warnings: {', '.join(sa.warnings[:3]) or 'nenhum'}"
        )

    def _fmt_contribution(self, ca: Optional[ContributionAnalysis]) -> str:
        if not ca:
            return "⚠️ Análise de contribuição não disponível."
        return (
            f"Tipo: {ca.contribution_type} | Novidade: {ca.novelty_level}\n"
            f"Originalidade: {ca.originality_score:.2f} | "
            f"Delimitação: {ca.delimitation_clarity:.2f}\n"
            f"Contribuição: {ca.contribution_statement[:200]}\n"
            f"Publicabilidade: {ca.publishability_assessment}\n"
            f"Afirmações vs evidências: {ca.claims_vs_evidence[:200]}"
        )

    def _fmt_methodology(self, ma: Optional[MethodologyAnalysis]) -> str:
        if not ma:
            return "⚠️ Análise metodológica não disponível."
        threats_critical = [
            t for t in ma.validity_threats if t.severity in ("high", "critical")
        ]
        return (
            f"Método: {ma.methodology_type} | Rigor: {ma.rigor_score:.2f}\n"
            f"Alinhamento método-objetivos: {ma.methodology_objective_alignment:.2f}\n"
            f"Replicabilidade: {ma.replication_feasibility:.2f} | "
            f"Suficiência evidências: {ma.evidence_sufficiency:.2f}\n"
            f"Ameaças críticas/altas: {len(threats_critical)}\n"
            f"Elementos faltantes: {', '.join(ma.missing_methodological_elements[:3]) or 'nenhum'}\n"
            f"Ética presente: {ma.ethical_considerations_present}"
        )

    def _fmt_literature(self, la: Optional[LiteratureAnalysis]) -> str:
        if not la:
            return "⚠️ Análise de literatura não disponível."
        return (
            f"Fundação teórica: {la.theoretical_foundation_score:.2f} | "
            f"Cobertura estado da arte: {la.state_of_art_coverage:.2f}\n"
            f"Obras seminais ausentes: {', '.join(la.key_missing_works[:3]) or 'nenhuma'}\n"
            f"Atualidade: {la.recency_assessment}\n"
            f"Qualidade geral: {la.literature_review_quality}"
        )

    def _fmt_references(self, rv: Optional[ReferenceVerification]) -> str:
        if not rv:
            return "⚠️ Verificação de referências não disponível."
        return (
            f"Total: {rv.total_references} | Bem formadas: {rv.well_formed_count}\n"
            f"Potencialmente alucinadas: {len(rv.potentially_hallucinated)}\n"
            f"Consistência texto↔lista: {rv.citation_consistency_score:.2f}\n"
            f"Consistência formato: {rv.format_consistency_score:.2f}\n"
            f"Padrão: {rv.format_standard_used}"
        )

    def _fmt_clarity(self, cla: Optional[ClarityAnalysis]) -> str:
        if not cla:
            return "⚠️ Análise de clareza não disponível."
        return (
            f"Abstract: {cla.abstract_quality:.2f} | Título: {cla.title_adequacy:.2f}\n"
            f"Clareza escrita: {cla.writing_clarity:.2f} | "
            f"Consistência terminológica: {cla.terminological_consistency:.2f}\n"
            f"Coerência estrutural: {cla.structural_coherence:.2f} | "
            f"Leiturabilidade: {cla.overall_readability:.2f}\n"
            f"Problemas encontrados: {len(cla.textual_issues)}"
        )

    def _calculate_weighted_score(self, scores: Dict[str, float]) -> float:
        """Calcula score ponderado considerando apenas dimensões disponíveis."""
        total_weight = 0.0
        weighted_sum = 0.0

        mapping = {
            "contribution": "contribution",
            "methodology":  "methodology",
            "literature":   "literature",
            "clarity":      "clarity",
            "references":   "references",
            "structural":   "structural",
        }

        for dim, score_key in mapping.items():
            if score_key in scores:
                w = self.weights.get(dim, 0.0)
                weighted_sum += scores[score_key] * w
                total_weight += w

        if total_weight == 0:
            return 0.5  # score neutro se nenhuma análise disponível

        return weighted_sum / total_weight

    def _detect_conflicts(self, state: ReviewState) -> str:
        """Detecta sinais contraditórios entre dimensões."""
        conflicts = []
        warnings = []

        ca = state.contribution_analysis
        ma = state.methodology_analysis
        la = state.literature_analysis

        # Conflito clássico: metodologia forte + contribuição fraca
        if ca and ma:
            if ma.rigor_score > 0.7 and ca.originality_score < 0.3:
                conflicts.append(
                    "⚠️ CONFLITO: Metodologia rigorosa mas contribuição marginal. "
                    "Considerar se o problema endereçado é suficientemente relevante."
                )
            if ca.originality_score > 0.7 and ma.rigor_score < 0.3:
                conflicts.append(
                    "⚠️ CONFLITO: Contribuição potencialmente relevante mas metodologia "
                    "insuficiente. O artigo promete mais do que demonstra."
                )

        # Evidências insuficientes para conclusões fortes
        if ma and ca:
            if ma.evidence_sufficiency < 0.4 and ca.novelty_level in ("high", "moderate"):
                conflicts.append(
                    "⚠️ ALERTA: Afirmações de alta novidade mas evidências insuficientes. "
                    "Risco de overpromising."
                )

        # Literatura fraca mas contribuição declarada como inovadora
        if la and ca:
            if la.state_of_art_coverage < 0.4 and ca.novelty_level == "high":
                conflicts.append(
                    "⚠️ CONFLITO: Cobertura da literatura insuficiente para afirmar "
                    "alta novidade com segurança."
                )

        # Análises ausentes
        missing = []
        if not state.structural_analysis:   missing.append("estrutural")
        if not state.contribution_analysis: missing.append("contribuição")
        if not state.methodology_analysis:  missing.append("metodologia")
        if not state.literature_analysis:   missing.append("literatura")
        if not state.reference_verification: missing.append("referências")
        if not state.clarity_analysis:      missing.append("clareza")

        if missing:
            warnings.append(f"⚠️ Análises ausentes: {', '.join(missing)}. "
                          f"Scores calculados com dados parciais.")

        all_issues = conflicts + warnings
        return "\n".join(all_issues) if all_issues else "Nenhum conflito detectado."


# ─────────────────────────────────────────────────────────────
# Gerador de Relatório Final (separado do Integrador)
# ─────────────────────────────────────────────────────────────

REPORT_TEMPLATE = """
# PARECER DE REVISÃO CIENTÍFICA
**Sistema**: Scientific Review MAS v{pipeline_version}  
**Revisão ID**: `{review_id}`  
**Gerado em**: {generated_at}  
**Modelo principal**: {model_info}

---

> ⚠️ **AVISO IMPORTANTE**: Este parecer foi gerado por sistema de IA experimental
> e constitui **apoio** à decisão editorial. Deve ser revisado por editor ou
> revisor humano antes de qualquer comunicação ao autor.
> Hash de auditoria: `{audit_hash}`

---

## 📋 SUMÁRIO EXECUTIVO

| Dimensão | Score | Peso |
|----------|-------|------|
{dimension_table}
| **Score Ponderado Final** | **{weighted_score:.2f}** | — |

**Recomendação**: {recommendation_badge}

{recommendation_justification}

---

## ✅ PONTOS FORTES

{strengths}

---

## 🚨 PROBLEMAS CRÍTICOS

{critical_issues}

---

## 🔴 REVISÕES MAIORES NECESSÁRIAS

{major_revisions}

---

## 🟡 REVISÕES MENORES RECOMENDADAS

{minor_revisions}

---

## 📊 ANÁLISE DETALHADA POR DIMENSÃO

### 1. Contribuição Científica
{contribution_detail}

### 2. Avaliação Metodológica
{methodology_detail}

### 3. Contextualização com Literatura
{literature_detail}

### 4. Verificação de Referências
{references_detail}

### 5. Clareza Textual
{clarity_detail}

### 6. Completude Estrutural
{structural_detail}

---

## ⚠️ SINAIS CONFLITANTES IDENTIFICADOS

{conflicting_signals}

---

## 🔍 RASTREABILIDADE

- **Confiança do sistema**: {confidence:.0%}
- **Revisão humana recomendada**: {requires_human_review}
- **Motivo**: {human_review_reason}
- **Tokens utilizados**: entrada={tokens_input:,} | saída={tokens_output:,}
- **Custo estimado**: US$ {cost_usd:.4f}
- **Tempo total**: {elapsed:.1f}s

---
*Versão do pipeline: {pipeline_version} | Este documento não substitui a revisão por pares humana.*
"""

RECOMMENDATION_BADGES = {
    "strong_accept": "🟢 **ACEITAR COM DESTAQUE**",
    "accept":        "🟢 **ACEITAR**",
    "weak_accept":   "🟡 **ACEITAR COM REVISÕES MENORES**",
    "borderline":    "🟠 **BORDERLINE — REVISÃO HUMANA RECOMENDADA**",
    "weak_reject":   "🔴 **REJEITAR COM POSSIBILIDADE DE RESUBMISSÃO**",
    "reject":        "🔴 **REJEITAR**",
    "strong_reject": "⛔ **REJEITAR — NÃO RESUBMETER**",
}


class ReportGeneratorAgent(BaseReviewAgent):
    """
    Gera o relatório final em Markdown a partir da revisão integrada.
    Não faz chamada adicional ao LLM — apenas formata os dados estruturados.
    """

    agent_id = "report_generator"
    agent_version = "0.1.0"

    def __init__(self, llm=None, **kwargs):
        # Este agente não usa LLM para geração — apenas formatação
        # O llm é mantido por compatibilidade com a interface
        self.llm = llm
        self.max_retries = 0
        self.agent_id = self.__class__.agent_id
        self.agent_version = self.__class__.agent_version

    def run(self, state: ReviewState) -> Dict[str, Any]:
        """Override: não usa LLM, apenas formata dados estruturados."""
        import time
        import hashlib

        start = time.time()
        logger.info("report_generation_started", review_id=state.review_id)

        try:
            ir = state.integrated_review
            if not ir:
                raise ValueError("Revisão integrada não disponível para geração do relatório.")

            report = self._build_report(state, ir)
            elapsed = time.time() - start

            logger.info("report_generation_completed",
                       review_id=state.review_id, elapsed=elapsed)

            return {
                "final_report_markdown": report,
                "report_generated_at": datetime.utcnow(),
            }

        except Exception as exc:
            error_msg = f"[{self.agent_id}] {exc}"
            logger.error("report_generation_failed",
                        review_id=state.review_id, error=error_msg)
            return {"errors": state.errors + [error_msg]}

    def _prepare_input(self, state): pass   # não usado
    def _update_state(self, state, output): pass  # não usado

    def _build_report(self, state: ReviewState, ir: IntegratedReview) -> str:
        import hashlib

        # Tabela de dimensões
        dimension_rows = "\n".join(
            f"| {ds.dimension.title()} | {ds.score:.2f} | {ds.weight:.0%} |"
            for ds in ir.dimension_scores
        )

        # Listas formatadas
        def fmt_list(items: List[str], empty_msg: str = "Nenhum identificado.") -> str:
            if not items:
                return empty_msg
            return "\n".join(f"- {item}" for item in items)

        # Hash de auditoria simplificado
        audit_hash = hashlib.md5(
            f"{state.review_id}-{datetime.utcnow().date()}".encode()
        ).hexdigest()[:12]

        # Modelo info
        steps = state.execution_steps
        models_used = list({s.model_used for s in steps if s.model_used})
        model_info = ", ".join(models_used) or "N/A"

        # Detalhes por dimensão
        def _detail(analysis, fields: Dict[str, str]) -> str:
            if not analysis:
                return "_Análise não disponível._"
            lines = []
            for label, attr in fields.items():
                val = getattr(analysis, attr, None)
                if val is not None:
                    if isinstance(val, float):
                        lines.append(f"- **{label}**: {val:.2f}")
                    elif isinstance(val, list):
                        lines.append(f"- **{label}**: {', '.join(str(v) for v in val[:5]) or 'Nenhum'}")
                    else:
                        lines.append(f"- **{label}**: {str(val)[:300]}")
            return "\n".join(lines)

        contribution_detail = _detail(state.contribution_analysis, {
            "Tipo": "contribution_type", "Novidade": "novelty_level",
            "Score originalidade": "originality_score",
            "Score delimitação": "delimitation_clarity",
            "Publicabilidade": "publishability_assessment",
        })
        methodology_detail = _detail(state.methodology_analysis, {
            "Método": "methodology_type", "Score rigor": "rigor_score",
            "Alinhamento método-objetivos": "methodology_objective_alignment",
            "Replicabilidade": "replication_feasibility",
            "Suficiência evidências": "evidence_sufficiency",
        })
        literature_detail = _detail(state.literature_analysis, {
            "Score fundação teórica": "theoretical_foundation_score",
            "Cobertura estado da arte": "state_of_art_coverage",
            "Atualidade": "recency_assessment",
            "Qualidade geral": "literature_review_quality",
        })
        references_detail = _detail(state.reference_verification, {
            "Total referências": "total_references",
            "Bem formadas": "well_formed_count",
            "Padrão": "format_standard_used",
            "Score consistência": "citation_consistency_score",
        })
        clarity_detail = _detail(state.clarity_analysis, {
            "Score abstract": "abstract_quality",
            "Score clareza": "writing_clarity",
            "Consistência terminológica": "terminological_consistency",
            "Coerência estrutural": "structural_coherence",
            "Leiturabilidade": "overall_readability",
        })
        structural_detail = _detail(state.structural_analysis, {
            "Tipo": "article_type",
            "Score completude": "completeness_score",
            "Seções ausentes": "missing_sections",
        })

        return REPORT_TEMPLATE.format(
            pipeline_version=state.pipeline_version,
            review_id=state.review_id,
            generated_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            model_info=model_info,
            audit_hash=audit_hash,
            dimension_table=dimension_rows,
            weighted_score=ir.weighted_final_score,
            recommendation_badge=RECOMMENDATION_BADGES.get(
                str(ir.overall_recommendation),
                str(ir.overall_recommendation)
            ),
            recommendation_justification=ir.recommendation_justification,
            strengths=fmt_list(ir.strengths),
            critical_issues=fmt_list(ir.critical_issues, "Nenhum problema crítico identificado."),
            major_revisions=fmt_list(ir.major_revisions, "Nenhuma revisão maior necessária."),
            minor_revisions=fmt_list(ir.minor_revisions, "Nenhuma revisão menor necessária."),
            contribution_detail=contribution_detail,
            methodology_detail=methodology_detail,
            literature_detail=literature_detail,
            references_detail=references_detail,
            clarity_detail=clarity_detail,
            structural_detail=structural_detail,
            conflicting_signals=fmt_list(
                ir.conflicting_signals, "Nenhum sinal conflitante identificado."
            ),
            confidence=ir.confidence_level,
            requires_human_review="Sim" if ir.requires_human_review else "Não",
            human_review_reason=ir.human_review_reason or "N/A",
            tokens_input=state.total_tokens_input,
            tokens_output=state.total_tokens_output,
            cost_usd=state.total_cost_usd,
            elapsed=state.total_elapsed_seconds,
        )


# ─────────────────────────────────────────────────────────────
# Factories
# ─────────────────────────────────────────────────────────────

def create_integrator(
    llm, dimension_weights: Optional[Dict[str, float]] = None
) -> IntegratorAgent:
    return IntegratorAgent(llm=llm, dimension_weights=dimension_weights)


def create_report_generator() -> ReportGeneratorAgent:
    return ReportGeneratorAgent()


def integrator_node(llm, dimension_weights=None):
    agent = create_integrator(llm, dimension_weights)
    return agent.run


def report_generator_node():
    agent = create_report_generator()
    return agent.run
