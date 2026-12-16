"""Ollama-backed standalone query understanding and planning."""

from __future__ import annotations

import re

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.llm.contracts import GenerationResult
from atlas_rag.llm.provider import (
    OllamaGenerationError,
    OllamaMissingModelError,
    OllamaProvider,
    OllamaUnavailableError,
)
from atlas_rag.planning.contracts import ExecutionPlan, PlanStep


class PlanningError(RuntimeError):
    """Sanitized planning service error."""


class PlanningUnavailableError(PlanningError):
    pass


class PlanningModelUnavailableError(PlanningError):
    pass


class PlanningOutputError(PlanningError):
    pass


class QueryPlanner:
    """Create a bounded, validated plan without executing it."""

    def __init__(
        self,
        provider: OllamaProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or OllamaProvider(self.settings)

    def _aggregate_fallback(self, query: str) -> ExecutionPlan:
        return ExecutionPlan(
            status="ready",
            original_query=query,
            detected_language="ar" if re.search(r"[\u0600-\u06ff]", query) else "en",
            intent="structured_analytical",
            explanation="An explicit aggregate question uses the configured read-only data analysis path.",
            steps=(
                PlanStep(
                    step_id="structured_analysis",
                    operation="text_to_sql",
                    query=query,
                    result_limit=min(self.settings.sql_max_rows, self.settings.retrieval_top_k),
                    rationale="Use the configured read-only gateway for this aggregate business question.",
                ),
            ),
        )

    def _structured_lookup_fallback(self, query: str) -> ExecutionPlan:
        return ExecutionPlan(
            status="ready",
            original_query=query,
            detected_language="ar" if re.search(r"[\u0600-\u06ff]", query) else "en",
            intent="structured_analytical",
            explanation="An explicit business identifier lookup uses the configured read-only data analysis path.",
            steps=(
                PlanStep(
                    step_id="structured_lookup",
                    operation="text_to_sql",
                    query=query,
                    result_limit=min(self.settings.sql_max_rows, self.settings.retrieval_top_k),
                    rationale="Use the configured read-only gateway to look up the explicitly named business record.",
                ),
            ),
        )

    def _mixed_sql_and_policy_plan(self, query: str) -> ExecutionPlan:
        detected_language = "ar" if re.search(r"[\u0600-\u06ff]", query) else "en"
        return ExecutionPlan(
            status="ready",
            original_query=query,
            detected_language=detected_language,
            intent="relationship_multi_hop",
            explanation="This question combines a structured business record lookup with policy evidence retrieval.",
            steps=(
                PlanStep(
                    step_id="structured_lookup",
                    operation="text_to_sql",
                    query=query,
                    result_limit=min(self.settings.sql_max_rows, self.settings.retrieval_top_k),
                    rationale="Look up the referenced business record using the read-only SQL gateway.",
                ),
                PlanStep(
                    step_id="policy_retrieval",
                    operation="hybrid_retrieval",
                    query=query,
                    result_limit=min(6, self.settings.retrieval_top_k),
                    rationale="Retrieve relevant policy and document evidence for the policy clauses in the question.",
                ),
            ),
        )

    @staticmethod
    def _is_aggregate_question(query: str) -> bool:
        asks_duration = bool(
            re.search(
                r"\bhow many\s+(?:calendar\s+|business\s+|working\s+)?(?:days?|hours?|weeks?|months?|years?)\b|"
                r"كم\s+(?:يوماً|يوم|ساعة|أسبوع|شهر)",
                query,
                re.IGNORECASE,
            )
        )
        if asks_duration:
            return False
        matches_aggregate = bool(
            re.search(
                r"\b(?:how many\s+(?:orders?|customers?|products?|suppliers?|returns?|payments?|items?|categories|records?)|"
                r"count(?: the)?|total number of|average(?: number of)?)\b|كم\s+عدد|ما\s+عدد",
                query,
                re.IGNORECASE,
            )
        )
        contains_code_or_sql = bool(
            re.search(
                r"\b(?:select|insert|update|delete|drop|alter|create|truncate)\b|;|--",
                query,
                re.IGNORECASE,
            )
        )
        return matches_aggregate and not contains_code_or_sql

    @staticmethod
    def _is_supplier_product_lookup(query: str) -> bool:
        has_supplier_id = bool(re.search(r"\bSUP-\d{4,}\b", query, re.IGNORECASE))
        asks_product_supply = bool(
            re.search(r"\b(?:product|products|supply|supplies|supplier)\b", query, re.IGNORECASE)
        )
        contains_code_or_sql = bool(
            re.search(
                r"\b(?:select|insert|update|delete|drop|alter|create|truncate)\b|;|--",
                query,
                re.IGNORECASE,
            )
        )
        return has_supplier_id and asks_product_supply and not contains_code_or_sql

    @staticmethod
    def _is_structured_record_lookup(query: str) -> bool:
        has_record_id = bool(
            re.search(r"\b(?:ORD|CUST|RET|PAY)-\d{4,}\b", query, re.IGNORECASE)
        )
        contains_code_or_sql = bool(
            re.search(
                r"\b(?:select|insert|update|delete|drop|alter|create|truncate)\b|;|--",
                query,
                re.IGNORECASE,
            )
        )
        return has_record_id and not contains_code_or_sql

    @staticmethod
    def _mentions_policy_question(query: str) -> bool:
        return bool(
            re.search(
                r"\b(?:policy|window|eligibility|return(?:s)?\s+(?:window|policy)|"
                r"refund(?:s)?\s+(?:policy|take|time|days|duration|approval)|"
                r"shipping\s+(?:policy|fee|threshold|window)|discount|terms|according\s+to)\b|"
                r"سياسة|شروط|مدة\s+(?:الاسترجاع|الإرجاع)|الموافقة|استرداد",
                query,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _requires_two_hop_shared_supplier_path(query: str) -> bool:
        has_product_id = bool(re.search(r"\bPROD-\d{4,}\b", query, re.IGNORECASE))
        asks_for_another_product = bool(
            re.search(r"\b(?:other|another|different)\s+product\b", query, re.IGNORECASE)
        )
        asks_for_shared_supplier = bool(
            re.search(r"\b(?:same|shared)\s+supplier\b|\bshare\w*\s+(?:a\s+)?supplier\b", query, re.IGNORECASE)
        )
        return has_product_id and asks_for_another_product and asks_for_shared_supplier

    @staticmethod
    def _asks_about_source_disagreement(query: str) -> bool:
        return bool(
            re.search(
                r"\b(?:disagree|disagreement|conflict(?:ing)?|contradict(?:ory|ion)?|inconsistent|differ(?:ent|ence)?)\b|"
                r"تعارض|متضارب|تناقض|اختلاف",
                query,
                re.IGNORECASE,
            )
        )

    def plan(self, query: str) -> ExecutionPlan:
        if not isinstance(query, str) or not query.strip():
            raise PlanningOutputError("Query must be non-empty.")
        if len(query) > 10000:
            raise PlanningOutputError("Query exceeds the planning limit.")

        system = (
            "You are the ELORA query planner. Produce only a JSON object matching "
            "the supplied schema. Never invent entities, evidence IDs, filters, databases, "
            "schemas, SQL, code, or tools. Use only approved operation values. "
            "ELORA has an indexed evidence corpus from connected PDF and Excel sources and may have a read-only SQL source. "
            "Do not mark a factual question unsupported merely because its answer is not present in the question or because you cannot see the corpus contents. "
            "For factual questions about policies, documents, or indexed source content, return status=ready with intent=general_document and one hybrid_retrieval step. "
            "For explicit counts, sums, averages, or structured lookups of orders, customers, payments, returns, or suppliers over connected business records, return status=ready with intent=structured_analytical and one text_to_sql step for the read-only SQL gateway. "
            "For relationship questions about suppliers, products, categories, orders, or customers, prefer knowledge_graph or bounded multi_hop steps when the question asks how records are related. "
            "If one question needs both a graph relationship and a document fact, use intent=relationship_multi_hop with a knowledge_graph step followed by a hybrid_retrieval step that depends on the graph step. Search the document fact in the second step; never invent an entity from a graph result. "
            "Use hop_depth at least 2 when the requested relationship requires a path through an intermediate entity. "
            "For a combined graph-and-document plan with one document fact, keep the hybrid_retrieval result_limit at 1 so the final answer context stays focused. "
            "Use clarification only when the user's target is genuinely ambiguous. Use unsupported only for requests outside question answering and approved source analysis, such as executing arbitrary code or taking external actions. "
            f"Return no more than {self.settings.planning_max_steps} steps and "
            f"multi_hop hop_depth no greater than {self.settings.planning_max_hops}. "
            f"Use result_limit no greater than {self.settings.retrieval_top_k}. "
            "If the request is ambiguous, return status=clarification and no steps. "
            "If unsupported, return status=unsupported and no steps."
        )
        try:
            result: GenerationResult = self.provider.generate(
                query,
                system=system,
                structured_schema=ExecutionPlan,
            )
        except OllamaUnavailableError as error:
            raise PlanningUnavailableError("Planning service is unavailable.") from error
        except OllamaMissingModelError as error:
            raise PlanningModelUnavailableError("Planning model is unavailable.") from error
        except OllamaGenerationError as error:
            if self._is_aggregate_question(query):
                return self._aggregate_fallback(query)
            if self._is_supplier_product_lookup(query):
                return self._structured_lookup_fallback(query)
            if self._is_structured_record_lookup(query):
                if self._mentions_policy_question(query):
                    return self._mixed_sql_and_policy_plan(query)
                return self._structured_lookup_fallback(query)
            raise PlanningOutputError("Planner returned invalid or unusable output.") from error

        if not isinstance(result.structured, ExecutionPlan):
            raise PlanningOutputError("Planner did not return a validated execution plan.")

        plan = result.structured
        if plan.status == "unsupported" and ("?" in query or "؟" in query):
            detected_language = "ar" if re.search(r"[\u0600-\u06ff]", query) else "en"
            plan = plan.model_copy(
                update={
                    "status": "ready",
                    "original_query": query.strip(),
                    "detected_language": detected_language,
                    "intent": "general_document",
                    "steps": (
                        PlanStep(
                            step_id="corpus_search",
                            operation="hybrid_retrieval",
                            query=query.strip(),
                            result_limit=min(
                                6 if detected_language == "ar" else 3,
                                self.settings.retrieval_top_k,
                            ),
                            rationale="Search available evidence for the factual question before deciding that it is unanswerable.",
                        ),
                    ),
                    "explanation": "A natural-language question must search the indexed corpus before it can be classified as unanswerable.",
                }
            )
        if self._is_aggregate_question(query):
            plan = self._aggregate_fallback(query)
        elif self._is_supplier_product_lookup(query):
            plan = self._structured_lookup_fallback(query)
        elif self._is_structured_record_lookup(query) and not self._requires_two_hop_shared_supplier_path(query):
            if self._mentions_policy_question(query):
                plan = self._mixed_sql_and_policy_plan(query)
            else:
                plan = self._structured_lookup_fallback(query)
        # Some local instruct models classify an ordinary factual question as
        # unsupported solely because they cannot see the indexed corpus. Keep
        # unsupported reserved for the explicit unsupported intent; a generic
        # document question must reach retrieval before support is assessed.
        if plan.status == "unsupported" and plan.intent == "general_document":
            plan = plan.model_copy(
                update={
                    "status": "ready",
                    "steps": (
                        PlanStep(
                            step_id="corpus_search",
                            operation="hybrid_retrieval",
                            query=plan.original_query,
                            result_limit=min(
                                6 if plan.detected_language == "ar" else 3,
                                self.settings.retrieval_top_k,
                            ),
                            rationale="Search the indexed evidence corpus before determining whether evidence is sufficient.",
                        ),
                    ),
                }
            )
        if self._asks_about_source_disagreement(query):
            comparison_limit = min(self.settings.retrieval_top_k, 6)
            plan = plan.model_copy(
                update={
                    "steps": tuple(
                        step.model_copy(
                            update={"result_limit": max(step.result_limit, comparison_limit)}
                        )
                        if step.operation in {"hybrid_retrieval", "dense_retrieval", "bm25_retrieval"}
                        else step
                        for step in plan.steps
                    )
                }
            )
        if plan.intent == "relationship_multi_hop":
            if (
                self.settings.graph_max_depth >= 2
                and self._requires_two_hop_shared_supplier_path(query)
            ):
                plan = plan.model_copy(
                    update={
                        "steps": tuple(
                            step.model_copy(update={"hop_depth": 2})
                            if step.operation == "knowledge_graph" else step
                            for step in plan.steps
                        )
                    }
                )
            has_graph = any(step.operation == "knowledge_graph" for step in plan.steps)
            has_documents = any(step.operation == "hybrid_retrieval" for step in plan.steps)
            if has_graph and has_documents:
                graph_step_ids = tuple(
                    step.step_id for step in plan.steps if step.operation == "knowledge_graph"
                )
                plan = plan.model_copy(
                    update={
                        "steps": tuple(
                            step.model_copy(
                                update={
                                    "dependencies": tuple(
                                        dict.fromkeys((*step.dependencies, *graph_step_ids))
                                    ),
                                    "result_limit": min(
                                        step.result_limit,
                                        self.settings.retrieval_top_k,
                                        1,
                                    )
                                }
                            )
                            if step.operation == "hybrid_retrieval" else step
                            for step in plan.steps
                        )
                    }
                )
        if re.search(r"[\u0600-\u06ff]", query):
            plan = plan.model_copy(update={"detected_language": "ar"})
            if len(plan.steps) == 1 and plan.steps[0].operation in {
                "dense_retrieval",
                "bm25_retrieval",
                "hybrid_retrieval",
            }:
                plan = plan.model_copy(
                    update={
                        "steps": (
                            plan.steps[0].model_copy(
                                update={
                                    "query": query.strip(),
                                    "result_limit": min(6, self.settings.retrieval_top_k),
                                }
                            ),
                        )
                    }
                )
        if len(plan.steps) > self.settings.planning_max_steps:
            raise PlanningOutputError("Planner exceeded the configured step limit.")
        if len(plan.entities) > self.settings.planning_max_entities:
            raise PlanningOutputError("Planner exceeded the configured entity limit.")
        for step in plan.steps:
            if step.result_limit > self.settings.retrieval_top_k:
                raise PlanningOutputError("Planner exceeded the configured result limit.")
            if step.hop_depth > self.settings.planning_max_hops:
                raise PlanningOutputError("Planner exceeded the configured multi-hop depth.")
            if step.operation == "multi_hop" and step.hop_depth < 2:
                raise PlanningOutputError("Multi-hop operations require bounded depth of at least 2.")
            if step.operation == "knowledge_graph" and step.hop_depth > self.settings.graph_max_depth:
                raise PlanningOutputError("Planner exceeded the configured graph traversal depth.")
        return plan
