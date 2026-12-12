import copy
import json

import pytest

from verl.tools.search_post_edit_protocol import (
    EvidenceBudgetError,
    compact_evidence,
    evidence_config,
    truncate_tokens,
)


class ByteTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode("utf-8", errors="replace")


def compact(payload, **kwargs):
    return compact_evidence(payload, [r["span_id"] for r in payload["results_by_span"]],
                            tokenizer=ByteTokenizer(), **kwargs)


def test_unicode_truncation_includes_ellipsis_in_budget():
    tok = ByteTokenizer()
    for text in ("hello world", "你好世界你好", "సంక నాకిపోతావ్", "🤗🤗🤗🤗"):
        for limit in range(3, 15):
            result = truncate_tokens(text, limit, tok)
            assert len(tok.encode(result)) <= limit
            assert "\ufffd" not in result
            if len(tok.encode(text)) > limit:
                assert result.endswith("...")
            else:
                assert result == text


def test_compression_fields_metadata_and_switch():
    payload = {"results_by_span": [{"span_id": 0, "results": [dict(
        title="a" * 30, url="https://example.com:443/a/long/path?q=value",
        summary="你好" * 20, rerank_score=0.987654, content="", authority=2,
    )]}]}
    original = copy.deepcopy(payload)
    result, metadata = compact(payload, field_token_limits={"summary": 20, "title": 10})
    row = result["results_by_span"][0]["results"][0]
    assert row["url"] == "example.com:443" and row["rerank_score"] == 0.99
    assert row["title"] == "a" * 7 + "..."
    assert len(ByteTokenizer().encode(row["summary"])) <= 20
    assert result["truncated"] and metadata[0]["compression"]["field_truncations"] == 2
    assert metadata[0]["raw_results"] == original["results_by_span"][0]["results"]
    assert payload == original
    result, _ = compact(payload, compress_url_and_score=False)
    row = result["results_by_span"][0]["results"][0]
    assert row["url"].startswith("https://") and row["rerank_score"] == 0.987654


def test_global_score_order_uses_original_precision_and_counts_markers():
    payload = {"results_by_span": [
        {"span_id": 0, "results": [{"summary": "A" * 400, "rerank_score": 0.901}]},
        {"span_id": 1, "results": [{"summary": "B" * 400, "rerank_score": 0.904}]},
    ]}
    result, metadata = compact(payload, max_tokens=800, search_rounds_remaining=1)
    assert result["results_by_span"][0]["results"] == [
        {"omitted": True, "reason": "token_budget_exceeded"}]
    assert result["results_by_span"][1]["results"][0]["summary"] == "B" * 400
    assert metadata[0]["compression"]["dropped_results"] == 1
    assert len(ByteTokenizer().encode(json.dumps(result, ensure_ascii=False))) <= 800


def test_ties_missing_scores_and_template_overhead():
    payload = {"results_by_span": [{"span_id": 0, "results": [
        {"summary": "A" * 400, "rerank_score": 0.9},
        {"summary": "B" * 400, "rerank_score": 0.9},
        {"summary": "C" * 400},
    ]}]}
    result, _ = compact(payload, max_tokens=800, count_tokens=lambda text: len(text.encode()) + 100)
    entries = result["results_by_span"][0]["results"]
    assert entries[0]["summary"].startswith("A")
    assert entries[1]["omitted"] and entries[2]["omitted"]
    assert len(json.dumps(result).encode()) + 100 <= 800
    with pytest.raises(EvidenceBudgetError):
        compact(payload, max_tokens=10)


@pytest.mark.parametrize("options", [
    {"max_tool_response_tokens": 0}, {"field_token_limits": {"summary": True}},
    {"field_token_limits": {"unknown": 10}}, {"compress_url_and_score": "false"},
])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        evidence_config(options)


@pytest.mark.parametrize("payload", [
    {}, {"results_by_span": [{"span_id": 0, "results": [{"summary": 3}]}]},
    {"results_by_span": [{"span_id": 0, "results": [{"rerank_score": float("nan")}]}]},
])
def test_invalid_response(payload):
    with pytest.raises(ValueError):
        compact_evidence(payload, [0], tokenizer=ByteTokenizer())
