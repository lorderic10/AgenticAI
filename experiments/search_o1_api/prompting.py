"""Prompt construction and output parsing for all benchmark task types.

Instruction texts are imported from the upstream Search-o1 checkout rather than
copied, so the harness can point to the exact prompt source.
"""

from __future__ import annotations

import re
import string
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import BenchmarkQuestion

BEGIN_SEARCH_QUERY = "<|begin_search_query|>"
END_SEARCH_QUERY = "<|end_search_query|>"
BEGIN_SEARCH_RESULT = "<|begin_search_result|>"
END_SEARCH_RESULT = "<|end_search_result|>"
BEGIN_URL = "<|begin_url|>"
END_URL = "<|end_url|>"
BEGIN_FULL_PAGE = "<|begin_full_page|>"
END_FULL_PAGE = "<|end_full_page|>"


def search_result_block(information: str) -> str:
    """Use the same continuation boundary for refined and raw evidence."""
    return f"\n\n{BEGIN_SEARCH_RESULT}{information}{END_SEARCH_RESULT}\n\n"


REPO_ROOT = Path(__file__).resolve().parents[2]
_UPSTREAM_SCRIPTS = REPO_ROOT / "Search-o1" / "scripts"
if str(_UPSTREAM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_SCRIPTS))

try:
    import prompts as original_prompts  # noqa: E402
except ImportError as exc:  # pragma: no cover - environment error path
    raise ImportError(
        "Could not import Search-o1/scripts/prompts.py. "
        "Keep the upstream Search-o1 checkout in the repository root."
    ) from exc

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from utils.math_equivalence import is_equiv as _is_equiv  # noqa: E402
except Exception:  # pragma: no cover - optional evaluation helper
    _is_equiv = None


@dataclass
class SearchRequest:
    query: str
    complete: bool
    start: int
    end: int


@dataclass
class ToolRequest:
    tool: str
    content: str
    complete: bool
    start: int
    end: int


@dataclass
class RefinerExtraction:
    info: str
    answer_text: str
    thinking: str
    marker: str | None
    status: str


class PromptBuilder:
    def __init__(self, tokenizer: Any, *, prompt_family: str = "generic", thinking: bool = True):
        self.tokenizer = tokenizer
        self.prompt_family = prompt_family
        self.thinking = thinking

    @property
    def _model_name(self) -> str | None:
        return "qwq" if self.prompt_family == "qwq" else None

    def render_user(self, content: str) -> str:
        messages = [{"role": "user", "content": content}]
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": self.thinking,
        }
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def task_instruction(self, q: BenchmarkQuestion) -> str:
        if q.task_type == "multiple_choice":
            return original_prompts.get_task_instruction_multi_choice(
                q.question_with_choices, model_name=self._model_name
            )
        if q.task_type == "math":
            return original_prompts.get_task_instruction_math(
                q.question, model_name=self._model_name
            )
        if q.task_type == "code_generation":
            title = str(q.metadata.get("question_title") or "")
            return original_prompts.get_task_instruction_code(
                q.question, question_title=title, model_name=self._model_name
            )
        return original_prompts.get_task_instruction_openqa(
            q.question, model_name=self._model_name
        )

    def direct_user(self, q: BenchmarkQuestion) -> str:
        return self.task_instruction(q)

    def std_rag_user(self, q: BenchmarkQuestion, documents: str) -> str:
        instruction = original_prompts.get_naive_rag_instruction(q.question, documents)
        return instruction + "\n\n" + self.task_instruction(q)

    def search_o1_user(
        self, q: BenchmarkQuestion, max_search_limit: int, *, local_pool: bool = False
    ) -> str:
        if q.task_type == "multiple_choice":
            instruction = original_prompts.get_gpqa_search_o1_instruction(max_search_limit)
        elif q.task_type == "math":
            instruction = original_prompts.get_math_search_o1_instruction(max_search_limit)
        elif q.task_type == "code_generation":
            instruction = original_prompts.get_code_search_o1_instruction(max_search_limit)
        elif q.dataset in {"nq", "triviaqa"}:
            instruction = original_prompts.get_singleqa_search_o1_instruction(max_search_limit)
        else:
            instruction = original_prompts.get_multiqa_search_o1_instruction(max_search_limit)
        if local_pool:
            instruction += "\nThe search tool ranks the stored benchmark passages for this question.\n\n"
        return instruction + self.task_instruction(q)

    def agentic_rag_user(
        self, q: BenchmarkQuestion, max_search_limit: int, max_fetch_limit: int, *,
        local_pool: bool = False,
    ) -> str:
        """Use the upstream RAG Agent instructions, including both tools."""
        if q.task_type == "multiple_choice":
            instruction = original_prompts.get_gpqa_rag_agent_instruction
        elif q.task_type == "math":
            instruction = original_prompts.get_math_rag_agent_instruction
        elif q.task_type == "code_generation":
            instruction = original_prompts.get_code_rag_agent_instruction
        elif q.dataset in {"nq", "triviaqa"}:
            instruction = original_prompts.get_singleqa_rag_agent_instruction
        else:
            instruction = original_prompts.get_multiqa_rag_agent_instruction
        user = instruction(max_search_limit, max_fetch_limit)
        if local_pool:
            user += (
                "\nThe search tool ranks the stored benchmark passages for this question. "
                "To fetch a passage, copy its URL verbatim from the search results.\n\n"
            )
        return user + self.task_instruction(q)

    def refiner_user(self, prev_reasoning: str, query: str, documents: str) -> str:
        return original_prompts.get_webpage_to_reasonchain_instruction(
            prev_reasoning, query, documents
        )

    def count_tokens(self, text: str) -> int:
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(self.tokenizer.encode(text))


def truncate_prev_reasoning(prev_reasoning: str) -> str:
    """Mirror the truncation in run_search_o1.py (lines 565-583)."""
    all_reasoning_steps = prev_reasoning.replace("\n\n", "\n").split("\n")
    rendered = ""
    for i, step in enumerate(all_reasoning_steps):
        rendered += f"Step {i + 1}: {step}\n\n"
    prev_steps = rendered.split("\n\n")
    if len(prev_steps) <= 5:
        return "\n\n".join(prev_steps)
    truncated = ""
    for i, step in enumerate(prev_steps):
        if (
            i == 0
            or i >= len(prev_steps) - 4
            or BEGIN_SEARCH_QUERY in step
            or BEGIN_SEARCH_RESULT in step
        ):
            truncated += step + "\n\n"
        else:
            if not truncated.endswith("\n\n...\n\n"):
                truncated += "...\n\n"
    return truncated.strip("\n")


def parse_search_request(text: str) -> SearchRequest | None:
    """Find the last query marker pair in the newly generated text."""
    start = text.rfind(BEGIN_SEARCH_QUERY)
    if start < 0:
        return None
    after = text[start + len(BEGIN_SEARCH_QUERY) :]
    end = after.find(END_SEARCH_QUERY)
    if end >= 0:
        query = after[:end].strip()
        return SearchRequest(
            query,
            True,
            start,
            start + len(BEGIN_SEARCH_QUERY) + end + len(END_SEARCH_QUERY),
        )
    return SearchRequest(after.strip(), False, start, len(text))


def parse_tool_request(text: str) -> ToolRequest | None:
    """Find the last search or URL request in a new completion.

    An incomplete request is reported without assuming that the API removed a
    stop string. The controller may restore that string only after a stop finish.
    """
    candidates = []
    for tool, begin, end in (
        ("search", BEGIN_SEARCH_QUERY, END_SEARCH_QUERY),
        ("fetch", BEGIN_URL, END_URL),
    ):
        start = text.rfind(begin)
        if start < 0:
            continue
        content_start = start + len(begin)
        close = text.find(end, content_start)
        complete = close >= 0
        content_end = close if complete else len(text)
        candidates.append(ToolRequest(
            tool, text[content_start:content_end].strip(), complete, start,
            close + len(end) if complete else len(text),
        ))
    return max(candidates, key=lambda request: request.start) if candidates else None


def split_thinking(text: str) -> tuple[str, str]:
    """Split a Qwen3 output into its thinking block and its answer part."""
    close = "</think>"
    idx = text.rfind(close)
    if idx >= 0:
        cut = idx + len(close)
        return text[:cut], text[cut:]
    if "<think>" in text:
        return text, ""
    return "", text


def extract_final_information(raw: str) -> RefinerExtraction:
    thinking, answer = split_thinking(raw)
    for marker in ("**Final Information**", "**Modified Reasoning Steps**"):
        if marker in answer:
            info = answer.split(marker)[-1]
            info = info.replace("\n", "").strip("`").strip()
            return RefinerExtraction(info, answer, thinking, marker, "ok")
    status = "thinking_only" if thinking and not answer.strip() else "missing_marker"
    return RefinerExtraction("No helpful information found.", answer, thinking, None, status)


def _last_boxed(text: str) -> str:
    token = "\\boxed{"
    start = text.rfind(token)
    if start < 0:
        return ""
    i = start + len(token)
    depth = 1
    out: list[str] = []
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return ""
    value = "".join(out).strip()
    if value.startswith("\\text{") and value.endswith("}"):
        value = value[len("\\text{") : -1]
    return value.strip().strip("$").strip()


def extract_code_answer(raw: str) -> str:
    _, answer = split_thinking(raw)
    body = answer if answer.strip() else raw
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return ""


def resolve_choice(value: str, choices: dict[str, str]) -> str:
    value = value.strip()
    label = value.strip("()[].").upper()
    if label in choices:
        return label
    normalized = " ".join(value.casefold().split())
    for label, text in choices.items():
        if " ".join(text.casefold().split()) == normalized:
            return label
    m = re.fullmatch(r"(?:option\s*)?([A-Za-z])", value.strip())
    if m and m.group(1).upper() in choices:
        return m.group(1).upper()
    return value


def extract_answer(raw: str, task_type: str, choices: dict[str, str] | None = None) -> str:
    _, answer = split_thinking(raw)
    body = answer if answer.strip() else raw
    if task_type == "code_generation":
        return extract_code_answer(raw)
    boxed = _last_boxed(body)
    if task_type == "multiple_choice":
        return resolve_choice(boxed, choices or {}) if boxed else ""
    return boxed


def normalize_answer_qa(text: str) -> str:
    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.strip().split())

    def remove_punc(s: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in s if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def _normalize_math(text: str) -> str:
    text = text.strip().strip("$").strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\s+", "", text)
    return text


def score_answer(
    prediction: str,
    gold_answers: list[str],
    *,
    task_type: str = "short_answer",
    choices: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score one extracted answer.

    The score is deliberately conservative. Math equivalence uses the upstream
    helper when available; code generation is not executed and is marked as
    unevaluated.
    """
    if task_type == "code_generation":
        return {
            "evaluated": False,
            "em": 0.0,
            "f1": 0.0,
            "substring_acc": 0.0,
            "math_equiv": 0.0,
            "valid": bool(prediction.strip()),
        }

    if task_type == "multiple_choice":
        pred = prediction.strip().upper()
        best = 0.0
        for gold in gold_answers:
            best = max(best, float(pred == gold.strip().upper()))
        return {
            "evaluated": True,
            "em": best,
            "f1": best,
            "substring_acc": best,
            "valid": pred in choices if choices is not None else bool(pred),
            "choice_text": (choices or {}).get(pred, ""),
        }

    if task_type == "math":
        pred_math = _normalize_math(prediction)
        exact = bool(pred_math) and any(pred_math == _normalize_math(g) for g in gold_answers)
        equivalent = exact
        if pred_math and not exact:
            if _is_equiv is None:
                raise RuntimeError("The upstream math equivalence scorer is unavailable.")
            equivalent = any(
                _is_equiv(prediction.strip().strip("$"), g.strip().strip("$"))
                for g in gold_answers if g.strip()
            )
        return {
            "evaluated": True, "valid": bool(pred_math), "em": float(exact),
            "math_equiv": float(equivalent),
        }

    pred = normalize_answer_qa(prediction)
    best_em = 0.0
    best_f1 = 0.0
    best_acc = 0.0
    for gold in gold_answers:
        g = normalize_answer_qa(gold)
        em = float(bool(g) and pred == g)
        acc = float(g in pred) if g else 0.0
        pt = pred.split()
        gt = g.split()
        if not pt or not gt:
            f1 = 0.0
        else:
            common = 0
            for tok in set(pt) & set(gt):
                common += min(pt.count(tok), gt.count(tok))
            if common == 0:
                f1 = 0.0
            else:
                precision = common / len(pt)
                recall = common / len(gt)
                f1 = 2 * precision * recall / (precision + recall)
        best_em = max(best_em, em)
        best_f1 = max(best_f1, f1)
        best_acc = max(best_acc, acc)
    return {
        "evaluated": True,
        "em": best_em,
        "f1": best_f1,
        "substring_acc": best_acc,
        "valid": bool(pred),
    }
