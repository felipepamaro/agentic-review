"""
AVR — Agente de Verificação de Referências

Responsabilidade epistêmica:
    Verificar a consistência formal e existência das referências bibliográficas.
    Esta é a dimensão mais objetiva e verificável do sistema, adequada para
    automação com alta confiabilidade.

Verificações realizadas:
    1. Completude formal (autor, ano, título, fonte, volume, páginas...)
    2. Consistência entre citações no texto e lista de referências
    3. Detecção de referências potencialmente alucinadas
    4. Consistência do padrão de formatação (ABNT, APA, IEEE...)
    5. Identificação de URLs quebradas ou não verificáveis
    6. Referências não citadas no texto e citações sem referência

Integração com APIs externas (opcional):
    - CrossRef API: verificação de DOI e metadados
    - Semantic Scholar API: verificação por título/autor
    Quando disponíveis, aumentam significativamente a precisão da
    detecção de referências inexistentes.

Nota sobre alucinações de autores:
    Artigos científicos às vezes contêm referências inventadas pelo autor
    ou erros de memória. Este agente detecta padrões suspeitos mas NÃO
    pode garantir a existência de uma referência sem verificação externa.
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional

from ..schemas.analysis import ReferenceVerification, ReferenceIssue
from ..schemas.review_state import ReviewState
from .base_agent import BaseReviewAgent
from ..observability import StructuredLogger

logger = StructuredLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Heurísticas de verificação local (sem API)
# ─────────────────────────────────────────────────────────────

def detect_suspicious_references(references_text: str) -> List[str]:
    """
    Aplica heurísticas simples para detectar referências suspeitas.
    NÃO substitui verificação via API — serve como pré-filtro.
    """
    suspicious = []
    lines = [l.strip() for l in references_text.split("\n") if l.strip()]

    for i, line in enumerate(lines):
        # Anos futuros ou muito antigos
        years = re.findall(r'\b(19[0-9]{2}|20[0-9]{2})\b', line)
        if years:
            year = int(years[0])
            if year > 2025 or year < 1900:
                suspicious.append(f"Ref {i+1}: ano suspeito ({year}): {line[:100]}")

        # Padrão muito genérico — possível alucinação
        if re.search(r'\bJournal of (Science|Research|Studies)\b', line, re.I):
            if not re.search(r'(doi|volume|vol\.|pp\.|pages)', line, re.I):
                suspicious.append(f"Ref {i+1}: título de periódico genérico sem DOI: {line[:100]}")

        # Falta de informações mínimas
        has_year = bool(re.search(r'\b(19|20)\d{2}\b', line))
        has_author = bool(re.search(r'[A-Z][a-z]+,?\s+[A-Z]\.?', line))
        if not has_year or not has_author:
            suspicious.append(f"Ref {i+1}: informações insuficientes: {line[:100]}")

    return suspicious


# ─────────────────────────────────────────────────────────────
# Integração CrossRef (opcional)
# ─────────────────────────────────────────────────────────────

def verify_doi_crossref(doi: str) -> Optional[Dict]:
    """
    Verifica um DOI via CrossRef API.
    Retorna metadados se encontrado, None se não encontrado.
    Requer: pip install requests
    """
    try:
        import requests
        url = f"https://api.crossref.org/works/{doi}"
        resp = requests.get(url, timeout=5, headers={"User-Agent": "ReviewMAS/0.1"})
        if resp.status_code == 200:
            return resp.json().get("message", {})
        return None
    except Exception as e:
        logger.warning("crossref_lookup_failed", doi=doi, error=str(e))
        return None


# ─────────────────────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────────────────────

REFERENCE_VERIFIER_PROMPT = """
Você é um especialista em verificação bibliográfica e normalização de referências
em artigos científicos.

LISTA DE REFERÊNCIAS DO ARTIGO:
{references_text}

CITAÇÕES IDENTIFICADAS NO TEXTO:
{in_text_citations}

ANÁLISE DE SUSPEITAS (pré-processamento automático):
{suspicious_flags}

INSTRUÇÕES:

1. PADRÃO DE FORMATAÇÃO
   Identifique o padrão utilizado: ABNT | APA | IEEE | Vancouver | outro
   Avalie a consistência na aplicação (0.0–1.0).

2. COMPLETUDE FORMAL
   Para cada referência, verifique se possui os campos mínimos:
   - Autor(es)
   - Ano de publicação
   - Título da obra/artigo
   - Fonte (periódico, conferência, editora)
   - Informações de localização (volume, número, páginas ou DOI/URL)
   
   Relate issues como: format_error | missing_field | potentially_hallucinated |
   citation_mismatch | broken_url

3. CONSISTÊNCIA TEXTO x LISTA
   - Citações no texto que NÃO aparecem na lista de referências
   - Referências na lista que NÃO aparecem no texto (orphan references)
   
4. REFERÊNCIAS POTENCIALMENTE ALUCINADAS
   Marque referências que:
   - Têm padrões inconsistentes internamente (autor ≠ citação no texto)
   - Possuem informações implausíveis
   - Foram flagradas pela análise automática

5. SCORES GERAIS (0.0 a 1.0):
   - citation_consistency_score: consistência texto x lista
   - format_consistency_score: consistência do padrão formal
   - overall_reference_quality: qualidade geral das referências

6. CONTAGENS:
   - total_references
   - well_formed_count
   
7. CADEIA DE RACIOCÍNIO
   Apresente raciocínio para as principais decisões.

IMPORTANTE: Diferencie claramente entre erros de formatação (corrigíveis)
e referências potencialmente inexistentes (requerem verificação do autor).
"""


# ─────────────────────────────────────────────────────────────
# Agente
# ─────────────────────────────────────────────────────────────

class ReferenceVerifierAgent(BaseReviewAgent):
    """Agente de Verificação de Referências (AVR)."""

    agent_id = "reference_verifier"
    agent_version = "0.1.0"

    def __init__(self, llm, enable_crossref: bool = False, **kwargs):
        """
        Parameters
        ----------
        enable_crossref : bool
            Se True, verifica DOIs via CrossRef API (requer conexão à internet).
        """
        super().__init__(
            llm=llm,
            output_schema=ReferenceVerification,
            prompt_template=REFERENCE_VERIFIER_PROMPT,
            **kwargs,
        )
        self.enable_crossref = enable_crossref

    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        # Extrai seção de referências
        references_text = self._get_section_text(
            state,
            section_keys=[
                "references", "referências", "bibliography",
                "bibliografia", "works cited",
            ],
            max_chars=6000,
        )

        # Extrai citações no texto (introdução + demais seções)
        body_text = self._get_section_text(
            state,
            section_keys=[
                "introduction", "introdução", "method", "metodolog",
                "result", "resultado", "discussion", "discussão",
            ],
            max_chars=6000,
        )

        # Extrai citações pelo padrão (Autor, Ano) ou [N]
        in_text_citations = self._extract_in_text_citations(body_text)

        # Pré-processamento: heurísticas locais
        suspicious_flags = detect_suspicious_references(references_text)
        suspicious_str = (
            "\n".join(suspicious_flags[:20])
            if suspicious_flags
            else "Nenhuma suspeita detectada automaticamente."
        )

        # CrossRef opcional para DOIs encontrados
        if self.enable_crossref:
            dois = re.findall(r'10\.\d{4,}/\S+', references_text)
            verified = []
            for doi in dois[:10]:  # limita a 10 para controle de custo
                result = verify_doi_crossref(doi.rstrip("."))
                status = "✓ verificado" if result else "✗ não encontrado"
                verified.append(f"DOI {doi}: {status}")
            if verified:
                suspicious_str += "\n\nVERIFICAÇÃO VIA CROSSREF:\n" + "\n".join(verified)

        return {
            "references_text": references_text or "Seção de referências não identificada.",
            "in_text_citations": in_text_citations or "Citações no texto não extraídas.",
            "suspicious_flags": suspicious_str,
        }

    def _extract_in_text_citations(self, text: str) -> str:
        """Extrai citações no formato (Autor, Ano) e [N]."""
        # Formato autor-data: (Silva, 2020) ou Silva et al. (2020)
        autor_data = re.findall(
            r'\((?:[A-Z][a-záéíóú]+(?:\s+et\s+al\.?)?,?\s*)+\d{4}[a-z]?\)',
            text
        )
        # Formato numérico: [1], [2,3], [4-6]
        numericos = re.findall(r'\[\d+(?:[,\-]\d+)*\]', text)

        all_citations = list(set(autor_data + numericos))
        if not all_citations:
            return "Nenhuma citação extraída automaticamente."

        return f"Total de citações únicas extraídas: {len(all_citations)}\n" + \
               "\n".join(all_citations[:50])  # limita para não sobrecarregar prompt

    def _update_state(
        self, state: ReviewState, output: ReferenceVerification
    ) -> Dict[str, Any]:
        enriched = output.copy(
            update={
                "agent_id": self.agent_id,
                "agent_version": self.agent_version,
                "model_used": self._get_model_name(),
            }
        )
        return {"reference_verification": enriched}


# ─────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────

def create_reference_verifier(
    llm, enable_crossref: bool = False
) -> ReferenceVerifierAgent:
    return ReferenceVerifierAgent(llm=llm, enable_crossref=enable_crossref)


def reference_verifier_node(llm, enable_crossref: bool = False):
    agent = create_reference_verifier(llm, enable_crossref)
    return agent.run
