"""Run configuration for the Search-o1 API test harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

EMPTY_DOCUMENTS_CONDITION = "std_rag_empty_documents_v1"


@dataclass
class RunConfig:
    """Effective configuration of one test run.

    Every field is written to the run manifest.  The API key is never stored;
    only the name of the environment variable is recorded.
    """

    model: str = "Qwen/Qwen3-32B"
    base_url: str = "https://api.deepinfra.com/v1/openai"
    api_key_env: str = "DEEPINFRA_API_KEY"
    tokenizer_path: str | None = None

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.05
    seed: int | None = 0

    max_tokens_per_call: int = 16384
    max_refiner_tokens: int = 4096
    max_context_tokens: int = 40960
    max_total_output_tokens: int = 60000
    max_search_limit: int = 4
    max_fetch_limit: int = 4
    max_turns: int = 8
    top_k_docs: int = 3
    max_doc_chars: int = 3000

    retrieval_backend: str = "pool"
    web_provider: str = "yahoo"
    web_api_key_env: str = "BRAVE_SEARCH_API_KEY"
    web_cache_dir: str = "tests/_web_cache"
    web_cache_only: bool = False
    web_timeout_s: float = 30.0
    ablation_replay_from: str | None = None

    prompt_family: str = "generic"
    thinking: bool = True
    timeout_s: float = 180.0
    max_retries: int = 4

    dataset: str = "hotpotqa"
    split: str | None = None
    benchmarks_root: str | None = None
    out_root: str = "tests/_runs"
    run_id: str | None = None
    methods: tuple[str, ...] = ("auto",)
    paper_defaults: bool = False
    force: bool = False
    dry_run: bool = False
    verbose: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def public_dict(self) -> dict[str, Any]:
        """Configuration snapshot with no secret-bearing fields."""
        d = self.to_dict()
        d["api_key_env"] = self.api_key_env
        # Older manifests lack this key. Keep their original profile when
        # comparing the historical prompts and retrieval/retry behavior.
        d["protocol_revision"] = 2
        return d

    def apply_paper_defaults(self) -> None:
        """Paper sampling and retrieval defaults we can actually send.

        Keep the configured provider-compatible token limits. Iterative
        methods receive their released task-specific budgets in ``for_method``.
        """
        self.paper_defaults = True
        self.temperature = 0.7
        self.top_p = 0.8
        self.top_k = 20
        self.repetition_penalty = 1.05
        self.top_k_docs = 10
        self.max_search_limit = 10
        self.max_fetch_limit = 10
        self.max_turns = 15

    def for_method(self, method: str) -> RunConfig:
        """Resolve released retrieval budgets without mutating shared settings.

        RAG Agent uses five searches, five URL fetches, and ten main turns;
        its QA override also reduces retrieval depth to five. Search-o1 uses
        five searches for single-hop QA and ten otherwise, with fifteen main
        turns and retrieval depth ten. Model-token limits are independent of
        these retrieval settings.
        """
        if not self.paper_defaults:
            return self
        if method == "agentic_rag":
            open_qa = {"nq", "triviaqa", "hotpotqa", "2wiki", "musique", "bamboogle"}
            return replace(
                self,
                max_search_limit=5,
                max_fetch_limit=5,
                max_turns=10,
                top_k_docs=5 if self.dataset in open_qa else 10,
            )
        if method in {"search_o1", "search_o1_raw"}:
            return replace(
                self,
                max_search_limit=5 if self.dataset in {"nq", "triviaqa"} else 10,
                max_turns=15,
                top_k_docs=10,
            )
        return self
