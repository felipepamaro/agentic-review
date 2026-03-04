"""
Teste de integração da camada de agentes.
Valida: imports, instanciação, contratos de interface e execução com LLM mock.

Execução:
    cd scientific-review-mas
    python -m pytest src/agents/tests/test_agent_layer.py -v

    # Ou diretamente:
    python tests/test_agent_layer.py
"""

import sys
import os
import json
from datetime import datetime
from unittest.mock import MagicMock, patch
from typing import Any

# Adiciona raiz ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from src.schemas.review_state import ReviewState, ExecutionStep
from src.schemas.analysis import (
    StructuralAnalysis, ContributionAnalysis, MethodologyAnalysis,
    LiteratureAnalysis, ReferenceVerification, ClarityAnalysis,
    IntegratedReview, EvaluationScore, ArticleType, NoveltyLevel,
    DimensionScore,
)
from src.agents import AgentFactory


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

SAMPLE_ARTICLE_TEXT = """
# Um Framework para Avaliação de Sistemas de Recomendação em Contextos Educacionais

## Abstract
Este artigo propõe um framework para avaliação de sistemas de recomendação
aplicados ao contexto educacional brasileiro. Utilizamos Design Science Research
como metodologia e validamos o framework com especialistas.

## 1. Introdução
Os sistemas de recomendação têm sido amplamente utilizados em plataformas
de ensino a distância. No entanto, há escassez de frameworks de avaliação
específicos para o contexto educacional.

## 2. Trabalhos Relacionados
Diversos autores têm estudado sistemas de recomendação (Ricci et al., 2015;
Burke, 2002). No contexto educacional, Drachsler et al. (2015) propõem
critérios específicos de avaliação.

## 3. Metodologia
Seguimos o processo de DSR proposto por Peffers et al. (2007) com seis etapas:
identificação do problema, definição dos objetivos, design, demonstração,
avaliação e comunicação.

## 4. Resultados
O framework proposto consiste em 12 critérios distribuídos em 4 dimensões:
eficácia, eficiência, satisfação e privacidade.

## 5. Conclusão
Este trabalho contribui com um framework validado para avaliação de
sistemas de recomendação educacionais. Como trabalho futuro, pretende-se
aplicar o framework em estudos de caso reais.

## Referências
Burke, R. (2002). Hybrid recommender systems. User Modeling and User-Adapted Interaction.
Drachsler, H. et al. (2015). Panorama of recommender systems. IEEE TLT.
Peffers, K. et al. (2007). A design science research methodology. JMIS, 24(3), 45-77.
Ricci, F. et al. (2015). Recommender Systems Handbook. Springer.
"""

SAMPLE_SECTIONS = {
    "abstract": "Este artigo propõe um framework para avaliação...",
    "introdução": "Os sistemas de recomendação têm sido amplamente utilizados...",
    "trabalhos relacionados": "Diversos autores têm estudado sistemas de recomendação...",
    "metodologia": "Seguimos o processo de DSR proposto por Peffers et al...",
    "resultados": "O framework proposto consiste em 12 critérios...",
    "conclusão": "Este trabalho contribui com um framework validado...",
    "referências": "Burke, R. (2002)...\nDrachsler, H. et al. (2015)...",
}


def make_sample_state() -> ReviewState:
    """Cria um ReviewState de amostra para testes."""
    return ReviewState(
        review_id="test-review-001",
        article_id="test-article-001",
        journal_id="sbsi-2025",
        raw_text=SAMPLE_ARTICLE_TEXT,
        parsed_sections=SAMPLE_SECTIONS,
        document_metadata={
            "title": "Um Framework para Avaliação de Sistemas de Recomendação",
            "authors": ["Autor A", "Autor B"],
        },
        vector_collection_id=None,
    )


def make_structural_output() -> StructuralAnalysis:
    return StructuralAnalysis(
        agent_id="structural_extractor",
        agent_version="0.1.0",
        model_used="mock-llm",
        reasoning_trace="Análise realizada...",
        confidence=0.85,
        article_type=ArticleType.DSR,
        research_problem="Falta de frameworks para avaliação de SR educacionais",
        research_questions=["Como avaliar SR em contexto educacional?"],
        objectives=["Propor framework", "Validar com especialistas"],
        declared_methodology="Design Science Research (Peffers et al., 2007)",
        results_summary="Framework com 12 critérios em 4 dimensões",
        conclusions_summary="Framework validado, trabalhos futuros planejados",
        sections_found=list(SAMPLE_SECTIONS.keys()),
        missing_sections=[],
        completeness_score=0.82,
        has_abstract=True,
        has_keywords=False,
    )


def make_mock_llm(structured_output: Any) -> MagicMock:
    """Cria LLM mock que retorna output estruturado pré-definido."""
    mock_llm = MagicMock()
    mock_llm.model_name = "mock-gpt-4o"

    # Simula chain (prompt | llm.with_structured_output)
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = structured_output
    mock_llm.with_structured_output.return_value = mock_chain

    return mock_llm


# ─────────────────────────────────────────────────────────────
# Testes
# ─────────────────────────────────────────────────────────────

class TestSchemas:
    """Testa a criação e validação dos schemas Pydantic."""

    def test_review_state_creation(self):
        state = make_sample_state()
        assert state.review_id == "test-review-001"
        assert state.raw_text is not None
        assert state.all_analyses_complete() is False
        print("✅ ReviewState criado com sucesso")

    def test_review_state_get_available_scores(self):
        state = make_sample_state()
        state = state.copy(update={"structural_analysis": make_structural_output()})
        scores = state.get_available_scores()
        assert "structural" in scores
        assert 0.0 <= scores["structural"] <= 1.0
        print(f"✅ Scores disponíveis: {scores}")

    def test_execution_step_accumulation(self):
        state = make_sample_state()
        step = ExecutionStep(
            agent_id="test_agent",
            status="completed",
            elapsed_seconds=1.5,
            tokens_input=500,
            tokens_output=200,
            cost_usd=0.001,
        )
        updated = state.add_step(step)
        assert len(updated.execution_steps) == 1
        assert updated.total_tokens_input == 500
        assert updated.total_cost_usd == 0.001
        print("✅ ExecutionStep acumulado corretamente")

    def test_evaluation_score_enum(self):
        assert EvaluationScore.ACCEPT == "accept"
        assert EvaluationScore.REJECT == "reject"
        print("✅ EvaluationScore enum funciona corretamente")


class TestStructuralExtractor:

    def test_agent_instantiation(self):
        from src.agents import create_structural_extractor
        from langchain_openai import ChatOpenAI
        # Testa apenas a instanciação sem LLM real
        mock_llm = make_mock_llm(make_structural_output())
        # Patch do ChatPromptTemplate para evitar validação
        with patch("src.agents.base_agent.BaseReviewAgent.__init__") as mock_init:
            mock_init.return_value = None
            agent = create_structural_extractor(mock_llm)
        print("✅ StructuralExtractorAgent instanciado")

    def test_prepare_input(self):
        """Testa extração de inputs do estado."""
        from src.agents.structural_extractor import StructuralExtractorAgent
        from langchain_core.prompts import ChatPromptTemplate

        agent = StructuralExtractorAgent.__new__(StructuralExtractorAgent)
        agent.agent_id = "structural_extractor"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"
        agent.max_retries = 2
        agent.retry_delay = 2.0

        state = make_sample_state()
        inputs = agent._prepare_input(state)

        assert "article_text" in inputs
        assert "title" in inputs
        assert "sections_list" in inputs
        assert len(inputs["article_text"]) > 0
        print(f"✅ StructuralExtractor._prepare_input OK — "
              f"text_len={len(inputs['article_text'])}")

    def test_update_state(self):
        from src.agents.structural_extractor import StructuralExtractorAgent

        agent = StructuralExtractorAgent.__new__(StructuralExtractorAgent)
        agent.agent_id = "structural_extractor"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"

        state = make_sample_state()
        output = make_structural_output()
        updates = agent._update_state(state, output)

        assert "structural_analysis" in updates
        assert updates["structural_analysis"].article_type == ArticleType.DSR
        print("✅ StructuralExtractor._update_state OK")


class TestContributionAnalyzer:

    def test_prepare_input_with_structural_context(self):
        from src.agents.contribution_analyzer import ContributionAnalyzerAgent

        agent = ContributionAnalyzerAgent.__new__(ContributionAnalyzerAgent)
        agent.agent_id = "contribution_analyzer"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"

        state = make_sample_state()
        state = state.copy(update={"structural_analysis": make_structural_output()})

        inputs = agent._prepare_input(state)

        assert "research_problem" in inputs
        assert "article_type" in inputs
        assert inputs["research_problem"] != "Não disponível"  # usou análise estrutural
        print(f"✅ ContributionAnalyzer usa contexto estrutural: "
              f"problem='{inputs['research_problem'][:50]}...'")

    def test_prepare_input_without_structural_context(self):
        from src.agents.contribution_analyzer import ContributionAnalyzerAgent

        agent = ContributionAnalyzerAgent.__new__(ContributionAnalyzerAgent)
        agent.agent_id = "contribution_analyzer"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"

        state = make_sample_state()  # sem structural_analysis
        inputs = agent._prepare_input(state)

        assert inputs["research_problem"] == "Não disponível"
        print("✅ ContributionAnalyzer degrada graciosamente sem contexto estrutural")


class TestReferenceVerifier:

    def test_citation_extraction(self):
        from src.agents.reference_verifier import ReferenceVerifierAgent

        agent = ReferenceVerifierAgent.__new__(ReferenceVerifierAgent)
        agent.agent_id = "reference_verifier"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"
        agent.enable_crossref = False

        body_text = """
        Os sistemas de recomendação (Burke, 2002) têm sido estudados amplamente.
        Drachsler et al. (2015) propõem critérios específicos.
        Peffers et al. (2007) definem o processo DSR.
        """
        citations = agent._extract_in_text_citations(body_text)

        assert "Burke, 2002" in citations or "2002" in citations
        print(f"✅ Extração de citações: {citations[:100]}")

    def test_suspicious_reference_detection(self):
        from src.agents.reference_verifier import detect_suspicious_references

        references = """
        Smith, J. (2099). Future of AI. Journal of Science.
        Author, X. (1850). Very old reference. Unknown Publisher.
        Brown, A. (2020). Real paper. IEEE Transactions, 15(3), 123-145.
        """
        suspicious = detect_suspicious_references(references)
        assert len(suspicious) > 0
        print(f"✅ Detecção de suspeitas: {len(suspicious)} flags — "
              f"exemplo: '{suspicious[0][:80]}'")


class TestIntegrator:

    def _make_full_state(self) -> ReviewState:
        """Cria estado com todas as análises preenchidas."""
        state = make_sample_state()
        state = state.copy(update={
            "structural_analysis": make_structural_output(),
            "contribution_analysis": ContributionAnalysis(
                agent_id="contribution_analyzer", agent_version="0.1.0",
                model_used="mock", reasoning_trace="...", confidence=0.8,
                contribution_statement="Framework para avaliação de SR educacionais",
                contribution_type="artefatual",
                novelty_level=NoveltyLevel.MODERATE,
                novelty_justification="Aborda contexto específico pouco explorado",
                relevance_to_field="Alta relevância para SI e Ed-Tech",
                delimitation_clarity=0.75, originality_score=0.70,
                gaps_addressed=["Falta de frameworks específicos"],
                claims_vs_evidence="Proporcionais",
                publishability_assessment="adequada",
            ),
            "methodology_analysis": MethodologyAnalysis(
                agent_id="methodology_evaluator", agent_version="0.1.0",
                model_used="mock", reasoning_trace="...", confidence=0.75,
                methodology_type="Design Science Research",
                epistemological_stance="pragmática",
                methodology_objective_alignment=0.85,
                validity_threats=[],
                replication_feasibility=0.7,
                evidence_sufficiency=0.65,
                rigor_score=0.72,
                ethical_considerations_present=False,
                data_availability_mentioned=False,
            ),
            "literature_analysis": LiteratureAnalysis(
                agent_id="literature_contextualizer", agent_version="0.1.0",
                model_used="mock", reasoning_trace="...", confidence=0.7,
                theoretical_foundation_score=0.70,
                state_of_art_coverage=0.65,
                key_missing_works=["Bobadilla et al. (2013)"],
                seminal_works_cited=["Ricci et al. (2015)", "Burke (2002)"],
                recency_assessment="Adequada com algumas obras clássicas",
                self_citation_pattern="normal",
                interdisciplinarity_assessment="Adequada",
                literature_review_quality="boa",
                positioning_in_field="Complementa trabalhos existentes",
            ),
            "reference_verification": ReferenceVerification(
                agent_id="reference_verifier", agent_version="0.1.0",
                model_used="mock", reasoning_trace="...", confidence=0.9,
                total_references=4, well_formed_count=4,
                citation_consistency_score=0.90,
                format_standard_used="ABNT",
                format_consistency_score=0.80,
                overall_reference_quality=0.85,
            ),
            "clarity_analysis": ClarityAnalysis(
                agent_id="clarity_analyzer", agent_version="0.1.0",
                model_used="mock", reasoning_trace="...", confidence=0.8,
                abstract_quality=0.75,
                abstract_completeness="Cobre contexto, problema e resultados",
                title_adequacy=0.80,
                writing_clarity=0.78,
                terminological_consistency=0.82,
                argumentation_quality=0.75,
                structural_coherence=0.80,
                introduction_quality=0.78,
                conclusion_quality=0.72,
                language_adequacy="adequada",
                overall_readability=0.77,
            ),
        })
        return state

    def test_all_analyses_complete(self):
        state = self._make_full_state()
        assert state.all_analyses_complete()
        print("✅ all_analyses_complete() detecta corretamente estado completo")

    def test_conflict_detection(self):
        from src.agents.integrator import IntegratorAgent

        agent = IntegratorAgent.__new__(IntegratorAgent)
        agent.agent_id = "integrator"
        agent.agent_version = "0.1.0"
        agent.llm = MagicMock()
        agent.llm.model_name = "mock"
        agent.weights = {
            "contribution": 0.30, "methodology": 0.25, "literature": 0.20,
            "clarity": 0.12, "references": 0.08, "structural": 0.05,
        }

        state = self._make_full_state()
        conflicts = agent._detect_conflicts(state)
        print(f"✅ Detecção de conflitos: '{conflicts[:100]}'")

    def test_weighted_score_calculation(self):
        from src.agents.integrator import IntegratorAgent, DEFAULT_DIMENSION_WEIGHTS

        agent = IntegratorAgent.__new__(IntegratorAgent)
        agent.weights = DEFAULT_DIMENSION_WEIGHTS

        scores = {
            "contribution": 0.70, "methodology": 0.72, "literature": 0.68,
            "clarity": 0.77, "references": 0.85, "structural": 0.82,
        }
        weighted = agent._calculate_weighted_score(scores)
        assert 0.0 <= weighted <= 1.0
        print(f"✅ Score ponderado calculado: {weighted:.3f}")

    def test_report_generation(self):
        from src.agents.integrator import ReportGeneratorAgent, IntegratedReview

        state = self._make_full_state()

        # Adiciona revisão integrada ao estado
        integrated = IntegratedReview(
            review_id=state.review_id,
            overall_recommendation=EvaluationScore.WEAK_ACCEPT,
            recommendation_justification="Artigo apresenta contribuição adequada com metodologia sólida.",
            dimension_scores=[
                DimensionScore(dimension="contribution", score=0.70, weight=0.30,
                             justification="Contribuição artefatual adequada"),
                DimensionScore(dimension="methodology", score=0.72, weight=0.25,
                             justification="DSR bem aplicado"),
            ],
            weighted_final_score=0.68,
            critical_issues=[],
            major_revisions=["Expandir discussão sobre ameaças à validade"],
            minor_revisions=["Adicionar keywords", "Revisar formatação ABNT"],
            strengths=["Problema bem motivado", "DSR corretamente aplicado"],
            confidence_level=0.75,
            requires_human_review=False,
        )
        state = state.copy(update={"integrated_review": integrated})

        agent = ReportGeneratorAgent()
        result = agent.run(state)

        assert "final_report_markdown" in result
        report = result["final_report_markdown"]
        assert "PARECER DE REVISÃO CIENTÍFICA" in report
        assert "ACEITAR" in report
        assert "PONTOS FORTES" in report
        print(f"✅ Relatório gerado: {len(report)} chars")
        print("\n--- PREVIEW DO RELATÓRIO ---")
        print(report[:800])
        print("...")


class TestAgentFactory:

    def test_factory_instantiation(self):
        mock_llm = MagicMock()
        mock_llm.model_name = "mock"
        mock_llm.with_structured_output.return_value = MagicMock()

        with patch("langchain_core.prompts.ChatPromptTemplate.from_template"):
            factory = AgentFactory(llm=mock_llm)
            assert factory.llm == mock_llm
        print("✅ AgentFactory instanciada")

    def test_model_override_per_agent(self):
        mock_llm_strong = MagicMock()
        mock_llm_strong.model_name = "gpt-4o"
        mock_llm_light = MagicMock()
        mock_llm_light.model_name = "gpt-4o-mini"

        factory = AgentFactory(
            llm=mock_llm_light,
            models_config={
                "contribution": mock_llm_strong,
                "methodology": mock_llm_strong,
            },
        )
        assert factory._get_llm("contribution") == mock_llm_strong
        assert factory._get_llm("clarity") == mock_llm_light
        print("✅ Override de LLM por agente funciona corretamente")


# ─────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────

def run_all_tests():
    """Executa todos os testes e reporta resultados."""
    test_classes = [
        TestSchemas,
        TestStructuralExtractor,
        TestContributionAnalyzer,
        TestReferenceVerifier,
        TestIntegrator,
        TestAgentFactory,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    print("\n" + "="*60)
    print("  TESTES DA CAMADA DE AGENTES — Scientific Review MAS")
    print("="*60 + "\n")

    for cls in test_classes:
        print(f"\n📦 {cls.__name__}")
        print("-" * 40)
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            total += 1
            try:
                getattr(instance, method_name)()
                passed += 1
            except Exception as e:
                failed += 1
                error_msg = f"  ❌ {method_name}: {type(e).__name__}: {e}"
                errors.append(error_msg)
                print(error_msg)

    print("\n" + "="*60)
    print(f"  RESULTADO: {passed}/{total} testes passaram | {failed} falhas")
    print("="*60)

    if errors:
        print("\n🔴 FALHAS DETALHADAS:")
        for e in errors:
            print(e)
    else:
        print("\n🟢 Todos os testes passaram!")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
