from dataclasses import dataclass, field
from typing import Any, Dict, List

from .rag.retrieval import DocRetriever
from .tools.sqlite_tool import SQLiteTool
from .dspy_signatures import (
    RouterModule,
    OptimizedRouterModule,
    build_optimized_router_predictor,
    NLtoSQLModule,
    SynthesizerModule,
    RouterOutput,
    NL2SQLOutput,
    SynthesizerOutput,
)


@dataclass
class AgentState:
    question: str
    route: str | None = None
    doc_chunks: List[Any] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    sql_query: str = ""
    sql_result: Dict[str, Any] = field(default_factory=dict)
    final_answer: Any = None
    explanation: str = ""
    confidence: float = 0.0
    citations: List[str] = field(default_factory=list)
    attempts: int = 0  # used for repair loop


class PlannerModule:
    """
    Very simple planner.

    Reads the question and extracts any useful high-level constraints
    (e.g., which campaign period or KPI is mentioned). The constraints
    dictionary is then passed to NLtoSQLModule.
    """

    def __call__(self, question: str) -> Dict[str, Any]:
        q = question.lower()
        constraints: Dict[str, Any] = {}

        if "summer beverages 1997" in q:
            constraints["campaign"] = "summer_beverages_1997"
            constraints["start_date"] = "1997-06-01"
            constraints["end_date"] = "1997-06-30"

        if "winter classics 1997" in q:
            constraints["campaign"] = "winter_classics_1997"
            constraints["start_date"] = "1997-12-01"
            constraints["end_date"] = "1997-12-31"

        if "average order value" in q:
            constraints["kpi"] = "aov"

        if "gross margin" in q:
            constraints["kpi"] = "gross_margin"

        return constraints


class HybridAgent:
    """
    Retail Analytics Copilot (hybrid agent).

    Graph order:
        router -> retriever -> planner -> nl_to_sql ->
        executor -> synthesizer -> (repair loop) -> stop
    """

    def __init__(self, db_path: str, docs_path: str) -> None:
        # default heuristic router
        router: RouterModule = RouterModule()

        # Try to upgrade to DSPy-optimized router (Ollama-based)
        try:
            dspy_router = build_optimized_router_predictor()
            router = OptimizedRouterModule(dspy_router)
            print("✅ Using DSPy-optimized Router")
        except Exception as e:
            print(f"⚠️ Using heuristic Router (DSPy optimization unavailable): {e}")

        self.router = router
        self.retriever = DocRetriever(docs_path)
        self.planner = PlannerModule()
        self.nl2sql = NLtoSQLModule()
        self.synth = SynthesizerModule()
        self.db = SQLiteTool(db_path)

    def _single_pass(self, state: AgentState) -> AgentState:
        """One pass through the graph without repair."""

        # 1) router
        route_out: RouterOutput = self.router(state.question)
        state.route = route_out.route

        # 2) retriever
        state.doc_chunks = []
        if state.route in {"rag", "hybrid"}:
            k = 5 if "policy" in state.question.lower() or "return" in state.question.lower() else 3
            state.doc_chunks = self.retriever.retrieve(state.question, k=k)

        # 3) planner
        state.constraints = {}
        if state.route in {"sql", "hybrid"}:
            state.constraints = self.planner(state.question)

        # 4) nl_to_sql
        state.sql_query = ""
        state.sql_result = {}
        if state.route in {"sql", "hybrid"}:
            sql_out: NL2SQLOutput = self.nl2sql(state.question, state.constraints)
            state.sql_query = sql_out.sql
            if state.sql_query.strip():
                state.sql_result = self.db.run_query(state.sql_query)
            else:
                state.sql_result = {
                    "columns": [],
                    "rows": [],
                    "error": "No SQL generated",
                    "raw_sql": "",
                }

        # 5) synthesizer
        synth_out: SynthesizerOutput = self.synth(
            state.question,
            state.doc_chunks,
            state.sql_result,
        )
        state.final_answer = synth_out.answer
        state.explanation = synth_out.explanation
        state.confidence = synth_out.confidence
        state.citations = synth_out.citations

        return state

    def run(self, question: str) -> Dict[str, Any]:
        state = AgentState(question=question)

        # Simple repair loop: up to 2 attempts
        for attempt in range(2):
            state.attempts = attempt + 1
            state = self._single_pass(state)

            # stop if we have an answer and no SQL error
            sql_error = state.sql_result.get("error") if state.sql_result else None
            if state.final_answer is not None and (not sql_error or state.route == "rag"):
                break

            # very simple repair: if SQL failed because of empty SQL, force rag
            if sql_error == "No SQL generated":
                state.route = "rag"

        return {
            "final_answer": state.final_answer,
            "sql": state.sql_query if state.route != "rag" else "",
            "confidence": state.confidence,
            "explanation": state.explanation,
            "citations": state.citations,
        }
