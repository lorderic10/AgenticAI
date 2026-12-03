"""Read-only evidence for a separately labelled Std-RAG empty-D sensitivity.

This never reclassifies primary retrieval, grades answers, calls a model/search
provider, writes a database, or claims that Yahoo has no matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .archive_paths import is_archived, question_relative_path, resolve_artifact
from .config import RunConfig
from .data import record_fingerprint
from .database import profile_fingerprint
from .web_retrieval import PAPER_MIN_RESULTS, YAHOO_SKELETON_VERSION, _hash as web_hash, _yahoo_paa_scout_candidate


VERSION = "std-rag-empty-docs-eligibility-v1"
SKELETON_VERSION = YAHOO_SKELETON_VERSION
SKELETON_KEY = {"version": SKELETON_VERSION, "provider": "yahoo", "family": "four_scout_paa_no_external_or_known_result"}


class _Reject(ValueError):
    pass


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _require(condition, code):
    if not condition:
        raise _Reject(code)


def _read(path, kind, evidence):
    raw = path.read_bytes()
    value = json.loads(raw)
    evidence.append({"kind": kind, "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
    return value


def _jsonl(path, evidence):
    raw = path.read_bytes()
    rows = [(number, json.loads(line)) for number, line in enumerate(raw.decode().splitlines(), 1) if line.strip()]
    _require(all(isinstance(row, dict) for _, row in rows), "invalid_jsonl_object")
    evidence.append({"kind": "retrieval_log", "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})
    return rows


def _active(path, runs_root):
    path = resolve_artifact(Path(path).resolve(), runs_root)
    _require(path.is_relative_to(runs_root) and not is_archived(path, runs_root), "source_not_active")
    return path


def _source_request(manifest_path, runs_root, evidence):
    manifest_path = _active(manifest_path, runs_root)
    manifest = _read(manifest_path, "manifest", evidence)
    record = _read(manifest_path.with_name("record.json"), "record", evidence)
    benchmark, config = manifest.get("benchmark", {}), manifest.get("config", {})
    cell = record["dataset"], record["split"], record["id"]
    _require((benchmark.get("dataset"), benchmark.get("split"), benchmark.get("id")) == cell, "record_identity_mismatch")
    _require(manifest_path.name == "manifest.json" and manifest_path.parent.name == manifest.get("run_id")
             and manifest_path.parent.parent == runs_root / question_relative_path(*cell)
             and config.get("run_id") == manifest.get("run_id") and bool(manifest.get("started_at")), "source_path_or_run_identity_mismatch")
    fingerprint = record_fingerprint(record)
    _require(benchmark.get("record_sha256") == fingerprint, "record_fingerprint_mismatch")
    _require(manifest.get("finished_at") and not manifest.get("partial"), "source_not_terminal")
    _require(config.get("paper_defaults") is True and config.get("retrieval_backend") == "web"
             and config.get("web_provider") == "yahoo" and not config.get("dry_run")
             and not config.get("web_cache_only") and not config.get("sensitivity_condition"), "source_not_original_yahoo_condition")
    cfg = RunConfig(**{key: value for key, value in config.items() if key in RunConfig.__dataclass_fields__}).for_method("std_rag")
    query = record["question"][:500] if cell[0] == "livecodebench" else record["question"]
    _require(isinstance(query, str) and query.strip(), "invalid_original_question")
    profile = profile_fingerprint(config)
    run_uid = _sha({"dataset": cell[0], "split": cell[1], "qid": cell[2], "run_id": str(manifest["run_id"]), "started_at": manifest.get("started_at")})
    attempt_uid = _sha({"run": run_uid, "method": "std_rag", "attempt": "manifest"})
    return manifest_path, manifest, record, cfg, query, profile, run_uid, attempt_uid


def _surface(rows, query, requested_k, attempt_uid, evidence, *, html_sha256=None):
    query_sha = web_hash(query)
    searches = [(line, row) for line, row in rows if row.get("operation") == "search"]
    _require(len(searches) == 1, "ambiguous_original_search")
    search_line, search = searches[0]
    _require(search.get("query") == query and search.get("provider") == "yahoo" and search.get("status") == "error"
             and (search.get("error") or {}).get("reason") == "sdk_empty_or_unparsed_response", "original_search_not_bound_failure")
    attempts = [(line, row) for line, row in rows if row.get("operation") == "search_provider_attempt"]
    _require(attempts and all(row.get("query_sha256") == query_sha and row.get("provider") == "yahoo"
             and row.get("backend") == "yahoo" and row.get("requested_k") == requested_k for _, row in attempts), "provider_query_or_k_mismatch")
    line, event = attempts[-1]
    _require(line < search_line and all(row.get("status") == "error" for _, row in attempts)
             and event.get("search_policy") == search.get("search_policy") and event.get("search_policy")
             and search.get("paper_defaults") is True and search.get("web_cache_only") is False,
             "provider_attempt_not_bound_to_terminal_search")
    diagnostics = event.get("diagnostics", {})
    _require(event.get("status") == "error" and event.get("library") == "ddgs" and event.get("library_version") == "9.16.1"
             and event.get("paper_defaults") is True and not event.get("web_cache_only"), "provider_condition_not_verified")
    _require(diagnostics.get("reason") == "sdk_empty_or_unparsed_response"
             and diagnostics.get("http_statuses") == [200] and diagnostics.get("engine_result_counts") == [0]
             and diagnostics.get("sdk_http_observer_available") is True and diagnostics.get("http_requests_observed") == 1, "http200_native_zero_not_verified")
    surfaces = diagnostics.get("yahoo_dom_extraction", [])
    _require(len(surfaces) == 1 and _yahoo_paa_scout_candidate(surfaces[0]), "strict_scout_paa_surface_not_verified")
    surface = surfaces[0]
    _require(surface.get("applied") is False and surface.get("result_count") == 0
             and surface.get("legacy_result_count") == 0 and surface.get("html_sha256"), "surface_not_bound_to_unparsed_response")
    if html_sha256 is not None:
        _require(surface["html_sha256"] == html_sha256, "representative_response_hash_mismatch")
    page = surface["page_diagnostics"]
    links = page["result_area_links"]
    _require(links.get("version") == "yahoo-links-v1" and links.get("classification") == "structural_hints_only"
             and all(links.get(key) == 0 for key in ("external_unique_declared_target_count", "ad_redirect_anchor_count",
                 "non_sponsored_external_outside_known_modules_count")), "unexpected_result_link_diagnostics")
    _require(page.get("version") == "yahoo-structure-v1" and page.get("yahoo_search_form_count") == 1
             and page.get("query_input_count") == 1 and page.get("serp_frame_markers", {}).get("searchCenterMiddle") is True
             and all(page.get(key) == 0 for key in ("external_linked_h2_h3_count", "no_results_container_count",
                 "iframe_count", "json_result_key_script_count"))
             and all(page.get("text_indicators", {}).get(key) == 0 for key in ("no_results_en", "no_results_de")),
             "static_result_area_not_verified")
    _require(all(page.get(key) == 0 for key in ("consent_form_count", "challenge_form_count", "challenge_resource_count"))
             and all(page.get("text_indicators", {}).get(key) == 0 for key in ("challenge", "consent", "service_error")), "detected_challenge_consent_or_service_error")
    evidence.append({"kind": "provider_attempt", "line": line,
        "uid": _sha({"attempt": attempt_uid, "file": "retrieval_calls.jsonl", "line": line, "event": event}),
        "event_sha256": _sha(event), "query_sha256": query_sha, "html_sha256": surface["html_sha256"]})
    return surface, diagnostics


def _representative(cache_root, runs_root, profile, evidence):
    path = cache_root / "diagnostics" / (web_hash(SKELETON_KEY) + ".json")
    envelope = _read(path, "representative_static_skeleton", evidence)
    data = envelope["data"]
    _require(envelope.get("version") == 1 and envelope.get("kind") == "diagnostics" and envelope.get("key") == SKELETON_KEY
             and envelope.get("sha256") == web_hash(data) and data.get("version") == SKELETON_VERSION
             and data.get("automatic_classification") is False, "representative_integrity_mismatch")
    _require(not data.get("limits", {}).get("node_limit_reached"), "representative_outer_structure_truncated")
    module_names = {"genaipaa", "paa-container", "paa-item", "paa-ai", "paa-ai-body", "paa-scout-wrap"}
    nodes, cuts = [], []
    def walk(node, inside=False):
        inside = inside or bool(set(node.get("classes", [])) & module_names)
        nodes.append(node)
        if "children" not in node and "collapsed" not in node:
            cuts.append(inside)
        for child in node.get("children", []):
            walk(child, inside)
    for node in data["skeleton"]:
        walk(node)
    _require(all(cuts) and all(not row.get("direct_children_truncated") for row in data["frame_direct_children"]), "representative_outer_structure_truncated")
    middle = [node for node in nodes if "searchCenterMiddle" in node.get("frame_kinds", [])]
    _require(len(middle) == 1 and len(middle[0].get("children", [])) == 1, "representative_middle_not_single_module")
    item = middle[0]["children"][0]
    _require(item.get("tag") == "li" and len(item.get("children", [])) == 1
             and "genaipaa" in item["children"][0].get("classes", []), "representative_middle_not_single_module")
    _require(sum("paa-item" in node.get("classes", []) for node in nodes) == 4
             and all(node.get("target_kind") in {None, "internal_scout"} for node in nodes), "representative_has_other_document_targets")
    flags = data.get("signals", {})
    _require(all(flags.get(key) == 0 for key in ("loading", "error", "challenge", "consent", "data_external_targets_inside_modules",
             "data_external_targets_outside_modules", "javascript_href_count", "fragment_href_count", "onclick_nodes_outside_modules")), "representative_has_unresolved_external_or_error_signal")
    source_log = _active(Path(data["source_log"]), runs_root)
    _require(source_log.name == "retrieval_calls.jsonl" and source_log.parent.name == "std_rag", "representative_source_not_std_rag")
    _, _, _, cfg, query, source_profile, _, attempt_uid = _source_request(source_log.parent.parent / "manifest.json", runs_root, evidence)
    _require(source_profile == profile and web_hash(query) == data["query_sha256"], "representative_profile_or_query_mismatch")
    rows = _jsonl(source_log, evidence)
    surface, diagnostics = _surface(rows, query, max(PAPER_MIN_RESULTS, min(cfg.top_k_docs, 200)), attempt_uid, evidence, html_sha256=data["html_sha256"])
    _require(surface["page_diagnostics"]["result_area_links"] == data["source_link_diagnostics"], "representative_counts_mismatch")
    captures = diagnostics.get("yahoo_skeleton_capture", [])
    _require(len(captures) == 1, "representative_source_capture_missing")
    capture = captures[0]
    _require(capture.get("status") == "captured" and capture.get("version") == SKELETON_VERSION
             and capture.get("capture_reused") is False and Path(capture["path"]).resolve() == path
             and capture.get("sha256") == envelope["sha256"]
             and capture.get("current_html_sha256") == capture.get("snapshot_html_sha256") == data["html_sha256"],
             "representative_source_capture_mismatch")
    return data, envelope["sha256"]


def diagnose_empty_docs_eligibility(manifest_path, *, runs_root=Path("tests/_runs"), cache_root=None,
                                    expected_profile_sha256=None, expected_sample_plan_sha256=None) -> dict:
    """Qualify saved evidence only; never authorize or dispatch a paid run."""
    evidence = []
    result = {"version": VERSION, "eligible": False, "reasons": [], "eligibility_uid": None, "method": "std_rag", "evidence": evidence,
        "limitations": ["A separate forced-empty-D sensitivity condition; primary retrieval remains a failure.",
            "No claim that Yahoo has zero matches or that dynamic result delivery is complete.",
            "A shared representative static skeleton supplements each question's own strict source-bound counters; it is not that question's full HTML.",
            "Interactive/opaque PAA and top-control elements remain documented; within-PAA depth cuts and answer-body collapse do not establish client completeness."]}
    try:
        root = Path(runs_root).resolve()
        path, manifest, record, cfg, query, profile, run_uid, attempt_uid = _source_request(manifest_path, root, evidence)
        result.update(dataset=record["dataset"], split=record["split"], qid=record["id"], run_id=manifest["run_id"],
            source_run_uid=run_uid, source_attempt_uid=attempt_uid, source_profile_sha256=profile,
            sample_plan_sha256=(manifest.get("sample_plan") or {}).get("sha256"), record_sha256=record_fingerprint(record),
            query_sha256=web_hash(query), query_rule="first_500_characters" if record["dataset"] == "livecodebench" else "original_question",
            provider="yahoo", top_k_docs=cfg.top_k_docs, requested_k=max(PAPER_MIN_RESULTS, min(cfg.top_k_docs, 200)))
        _require(expected_profile_sha256 is None or profile == expected_profile_sha256, "source_profile_mismatch")
        _require(expected_sample_plan_sha256 is None or result["sample_plan_sha256"] == expected_sample_plan_sha256, "source_sample_mismatch")
        reported = manifest.get("methods", {}).get("std_rag", {})
        evaluation = reported.get("evaluation") or {}
        _require(reported.get("status") == "error" and not reported.get("answer") and reported.get("calls") == 0
                 and evaluation.get("outcome") == "execution_error" and evaluation.get("error_type") == "SearchError",
                 "source_not_zero_call_std_rag_failure")
        call_path = path.parent / "std_rag/calls.jsonl"
        raw = call_path.read_bytes()
        evidence.append({"kind": "model_call_log", "path": str(call_path), "sha256": hashlib.sha256(raw).hexdigest()})
        _require(not raw.strip(), "source_already_attempted_model_call")
        retrieval = _read(path.parent / "std_rag/retrieval.json", "original_retrieval_request", evidence)
        _require((retrieval.get("dataset"), retrieval.get("split"), retrieval.get("qid")) == (record["dataset"], record["split"], record["id"])
                 and retrieval.get("query") == query and retrieval.get("top_k") == cfg.top_k_docs
                 and retrieval.get("backend") == "web" and retrieval.get("status") == "error" and retrieval.get("documents") == [], "saved_retrieval_not_original_empty_failure")
        rows = _jsonl(path.parent / "std_rag/retrieval_calls.jsonl", evidence)
        surface, _ = _surface(rows, query, result["requested_k"], attempt_uid, evidence)
        selected_cache = Path(cache_root or cfg.web_cache_dir).resolve()
        _require(selected_cache == Path(cfg.web_cache_dir).resolve(), "cache_identity_mismatch")
        representative, data_sha = _representative(selected_cache, root, profile, evidence)
        result.update(representative_same_response=representative["html_sha256"] == surface["html_sha256"],
            representative_data_sha256=data_sha, diagnostic_summary={"html_sha256": surface["html_sha256"],
                "html_characters": surface.get("html_characters"), "declared_href_anchors": 4, "internal_scout_targets": 4,
                "declared_external_http_anchors": 0, "paa_items": 4, "http_statuses": [200], "native_result_counts": [0],
                "representative_interactive_outside_modules": representative["signals"].get("interactive_without_href_outside_modules"),
                "representative_opaque_data_outside_modules": representative["signals"].get("opaque_data_attribute_nodes_outside_modules")})
        result["eligible"] = True
        result["reasons"] = ["original_zero_call_std_rag_failure_on_verified_static_scout_paa_surface"]
        result["eligibility_uid"] = _sha({key: value for key, value in result.items() if key not in {"eligibility_uid", "limitations"}})
    except _Reject as exc:
        result["reasons"] = [str(exc)]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result["reasons"] = ["diagnostic_evidence_invalid"]
        result["diagnostic_error_type"] = type(exc).__name__
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--runs-root", type=Path, default=Path("tests/_runs"))
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--expected-profile-sha256")
    parser.add_argument("--expected-sample-plan-sha256")
    args = parser.parse_args(argv)
    result = diagnose_empty_docs_eligibility(args.manifest, runs_root=args.runs_root, cache_root=args.cache_root,
        expected_profile_sha256=args.expected_profile_sha256, expected_sample_plan_sha256=args.expected_sample_plan_sha256)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
