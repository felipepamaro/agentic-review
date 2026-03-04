"""
BaseReviewAgent — Classe base abstrata para todos os agentes especializados.

Responsabilidades desta classe:
- Contrato comum de execução (método run)
- Logging estruturado e rastreabilidade uniforme
- Integração com Langfuse para observabilidade de LLM
- Registro de métricas de execução (tokens, latência, custo)
- Tratamento padronizado de erros com fallback gracioso
- Suporte a retry com backoff exponencial

Cada agente concreto precisa implementar apenas:
- _prepare_input(state) → dict com os campos do prompt template
- _update_state(state, output) → dict com as chaves do estado a atualizar
- Definir: agent_id, agent_version, output_schema, prompt_template
"""

from __future__ import annotations

import time
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type
from datetime import datetime

from pydantic import BaseModel

from ..schemas.review_state import ReviewState, ExecutionStep
from ..observability import get_langfuse_handler, StructuredLogger

logger = StructuredLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Estimativa de custo (valores aproximados, atualizar conforme pricing)
# ─────────────────────────────────────────────────────────────

COST_PER_1K_TOKENS: Dict[str, Dict[str, float]] = {
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
    "llama3.1:70b": {"input": 0.0, "output": 0.0},   # local
    "llama3.1:8b":  {"input": 0.0, "output": 0.0},   # local
}


def estimate_cost(model: str, tokens_input: int, tokens_output: int) -> float:
    pricing = COST_PER_1K_TOKENS.get(model, {"input": 0.0, "output": 0.0})
    return (tokens_input / 1000 * pricing["input"]) + (
        tokens_output / 1000 * pricing["output"]
    )


# ─────────────────────────────────────────────────────────────
# Classe Base
# ─────────────────────────────────────────────────────────────

class BaseReviewAgent(ABC):
    """
    Contrato base para todos os agentes de revisão.

    Uso:
        class MyAgent(BaseReviewAgent):
            agent_id = "my_agent"
            agent_version = "0.1.0"

            def _prepare_input(self, state): ...
            def _update_state(self, state, output): ...
    """

    agent_id: str = "base_agent"
    agent_version: str = "0.1.0"

    def __init__(
        self,
        llm,
        output_schema: Type[BaseModel],
        prompt_template: str,
        max_retries: int = 2,
        retry_delay: float = 2.0,
    ):
        """
        Parameters
        ----------
        llm : BaseChatModel
            Modelo LLM (LangChain). Pode ser qualquer chat model compatível.
        output_schema : Type[BaseModel]
            Schema Pydantic que estrutura a saída do agente.
        prompt_template : str
            Template de prompt (formato LangChain ChatPromptTemplate).
        max_retries : int
            Número máximo de tentativas em caso de falha.
        retry_delay : float
            Delay base (segundos) entre tentativas (dobra a cada retry).
        """
        from langchain_core.prompts import ChatPromptTemplate

        self.llm = llm
        self.output_schema = output_schema
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self.prompt = ChatPromptTemplate.from_template(prompt_template)
        self.chain = self.prompt | self.llm.with_structured_output(output_schema)

    # ── Interface pública ──────────────────────────────────

    def run(self, state: ReviewState) -> Dict[str, Any]:
        """
        Executa o agente sobre o estado atual.
        Retorna um dicionário com as chaves do estado que devem ser atualizadas.
        Este é o nó que o LangGraph chama.
        """
        step = ExecutionStep(
            agent_id=self.agent_id,
            status="started",
        )

        logger.info(
            "agent_started",
            agent_id=self.agent_id,
            review_id=state.review_id,
            version=self.agent_version,
        )

        start_time = time.time()

        try:
            inputs = self._prepare_input(state)
            output = self._invoke_with_retry(inputs)

            elapsed = time.time() - start_time
            tokens_in, tokens_out = self._extract_token_counts(output)

            step = step.copy(
                update={
                    "status": "completed",
                    "elapsed_seconds": elapsed,
                    "model_used": self._get_model_name(),
                    "tokens_input": tokens_in,
                    "tokens_output": tokens_out,
                    "cost_usd": estimate_cost(
                        self._get_model_name(), tokens_in, tokens_out
                    ),
                }
            )

            logger.info(
                "agent_completed",
                agent_id=self.agent_id,
                review_id=state.review_id,
                elapsed=elapsed,
                tokens_total=tokens_in + tokens_out,
            )

            state_updates = self._update_state(state, output)
            state_updates["execution_steps"] = state.execution_steps + [step]

            return state_updates

        except Exception as exc:
            elapsed = time.time() - start_time
            error_msg = f"[{self.agent_id}] {type(exc).__name__}: {exc}"

            step = step.copy(
                update={
                    "status": "failed",
                    "elapsed_seconds": elapsed,
                    "error_message": str(exc),
                }
            )

            logger.error(
                "agent_failed",
                agent_id=self.agent_id,
                review_id=state.review_id,
                error=error_msg,
            )

            return {
                "errors": state.errors + [error_msg],
                "execution_steps": state.execution_steps + [step],
            }

    # ── Interface que os agentes concretos devem implementar ──

    @abstractmethod
    def _prepare_input(self, state: ReviewState) -> Dict[str, Any]:
        """
        Extrai e formata os dados do estado necessários para o prompt.
        Deve retornar um dict compatível com as variáveis do prompt_template.
        """

    @abstractmethod
    def _update_state(
        self, state: ReviewState, output: BaseModel
    ) -> Dict[str, Any]:
        """
        Mapeia o output tipado do LLM para as chaves do ReviewState.
        Retorna apenas as chaves que este agente modifica.
        """

    # ── Métodos internos ───────────────────────────────────

    def _invoke_with_retry(self, inputs: Dict[str, Any]) -> BaseModel:
        """Executa a chain com retry e backoff exponencial."""
        langfuse_handler = get_langfuse_handler()
        delay = self.retry_delay

        for attempt in range(self.max_retries + 1):
            try:
                return self.chain.invoke(
                    inputs,
                    config={"callbacks": [langfuse_handler]},
                )
            except Exception as exc:
                if attempt == self.max_retries:
                    raise
                logger.warning(
                    "agent_retry",
                    agent_id=self.agent_id,
                    attempt=attempt + 1,
                    error=str(exc),
                    next_delay=delay,
                )
                time.sleep(delay)
                delay *= 2  # backoff exponencial

    def _get_model_name(self) -> str:
        """Extrai o nome do modelo do LLM."""
        return getattr(self.llm, "model_name", None) or getattr(
            self.llm, "model", "unknown"
        )

    def _extract_token_counts(self, output: Any) -> tuple[int, int]:
        """
        Tenta extrair contagem de tokens do output.
        LangChain expõe isso via response_metadata em alguns models.
        """
        try:
            meta = getattr(output, "response_metadata", {}) or {}
            usage = meta.get("token_usage") or meta.get("usage", {})
            return (
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
        except Exception:
            return 0, 0

    def _get_section_text(
        self, state: ReviewState, section_keys: list[str], max_chars: int = 8000
    ) -> str:
        """
        Utilitário: extrai e concatena seções relevantes do documento.
        Respeita limite de caracteres para controle de contexto.
        """
        if not state.parsed_sections:
            return (state.raw_text or "")[:max_chars]

        parts = []
        total = 0
        for key in section_keys:
            # busca case-insensitive
            for sec_key, sec_text in state.parsed_sections.items():
                if key.lower() in sec_key.lower():
                    remaining = max_chars - total
                    if remaining <= 0:
                        break
                    chunk = f"## {sec_key}\n{sec_text[:remaining]}"
                    parts.append(chunk)
                    total += len(chunk)
                    break

        if not parts:
            return (state.raw_text or "")[:max_chars]

        return "\n\n".join(parts)
