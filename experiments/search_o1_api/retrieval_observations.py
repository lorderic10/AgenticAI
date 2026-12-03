"""Small, URL-free observations from saved web-retrieval event records."""

from __future__ import annotations

import re
from collections import defaultdict


_POLICY = re.compile(r"[A-Za-z0-9_.:+-]{1,160}\Z")
_UNKNOWN_POLICIES = {"legacy-single-attempt", "unknown"}


def unknown_web_observations():
    return {"observability":"unknown", "event_search_policies":None,
        "provider_attempt_search_policies":None, "captured_content_search_policies":None,
        "search_operations_observed":None, "provider_search_attempts_observed":None,
        "provider_search_errors_observed":None, "search_cache_hits_observed":None,
        "search_cache_misses_observed":None, "search_cache_unknown_events":None,
        "page_cache_hits_observed":None, "page_cache_misses_observed":None,
        "snippet_fallbacks_observed":None, "content_policy_unknown_events":None,
        "page_selection_policies":None, "returned_batch_with_omitted_page_hits":None}


def _policies(rows, field):
    return sorted({row[field] for row in rows if isinstance(row[field], str)
                   and _POLICY.fullmatch(row[field]) and row[field] not in _UNKNOWN_POLICIES})


def _returned_with_omissions(searches):
    observed = []
    for row in searches:
        if (row["operation"] != "search" or not _policies([row], "page_selection_policy")
                or row["omitted_count"] is None or row["returned_count"] is None):
            continue
        if row["status"] == "ok" and row["returned_count"] > 0:
            observed.append(row["omitted_count"] > 0)
        elif row["status"] in {"error", "zero_limit", "no_results"} and row["returned_count"] == 0:
            observed.append(False)
    if any(observed):
        return True
    page_searches = sum(row["operation"] == "search" for row in searches)
    return False if observed and len(observed) == page_searches else None


def collect_web_observations(connection):
    """Project only operation/status/policy/cache flags; never queries or documents.

    Captured provider attempts describe a cache snapshot's history and are not
    counted as provider requests made by this attempt. A policy attached to a
    cache-read event does not establish the policy that produced its contents.
    """
    grouped = defaultdict(list)
    for row in connection.execute(
        "SELECT attempt_id,json_extract(payload_json,'$.operation') AS operation,"
        "json_extract(payload_json,'$.status') AS status,"
        "json_extract(payload_json,'$.search_policy') AS policy,"
        "json_extract(payload_json,'$.captured_search_policy') AS captured_policy,"
        "json_extract(payload_json,'$.page_selection_policy') AS page_selection_policy,"
        "CASE WHEN json_type(payload_json,'$.omitted_page_hits')='array' "
        "THEN json_array_length(payload_json,'$.omitted_page_hits') END AS omitted_count,"
        "CASE WHEN json_type(payload_json,'$.results')='array' "
        "THEN json_array_length(payload_json,'$.results') END AS returned_count,"
        "CASE json_type(payload_json,'$.cache_hit') WHEN 'true' THEN 1 WHEN 'false' THEN 0 END AS cache_hit "
        "FROM tool_events WHERE source_path LIKE '%/retrieval_calls.jsonl'"):
        if row["operation"] in {"search", "search_snippets", "search_provider_attempt", "fetch"}:
            grouped[row["attempt_id"]].append(dict(row))
    result = {}
    for attempt_id, rows in grouped.items():
        searches = [row for row in rows if row["operation"] in {"search", "search_snippets"}]
        providers = [row for row in rows if row["operation"] == "search_provider_attempt"]
        fetches = [row for row in rows if row["operation"] == "fetch"]
        def caches(events, value):
            return sum(row["cache_hit"] == value for row in events) if any(row["cache_hit"] is not None for row in events) else None
        cache_only = bool(searches) and all(row["cache_hit"] == 1 for row in searches)
        result[attempt_id] = {"observability":"observed_events",
            "event_search_policies":_policies(rows, "policy") or None,
            "provider_attempt_search_policies":_policies(providers, "policy") or ([] if cache_only and not providers else None),
            "captured_content_search_policies":_policies(searches, "captured_policy") or None,
            "search_operations_observed":len(searches),
            "provider_search_attempts_observed":len(providers) if providers else 0 if cache_only else None,
            "provider_search_errors_observed":sum(row["status"] == "error" for row in providers) if providers else 0 if cache_only else None,
            "search_cache_hits_observed":caches(searches, 1), "search_cache_misses_observed":caches(searches, 0),
            "search_cache_unknown_events":sum(row["cache_hit"] is None for row in searches),
            "page_cache_hits_observed":caches(fetches, 1), "page_cache_misses_observed":caches(fetches, 0),
            "page_selection_policies":_policies(searches, "page_selection_policy") or None,
            "returned_batch_with_omitted_page_hits":_returned_with_omissions(searches),
            "snippet_fallbacks_observed":sum(row["status"] == "snippet_fallback" for row in fetches) if fetches else None,
            "content_policy_unknown_events":sum(not _policies([row], "captured_policy") for row in searches)}
    return result
