"""Search post-edit v2 wire protocol. Mirrored in GRRM utils and verl.tools.

Keep these two dependency-free copies identical; parity is covered by tests.
"""

import copy
import json
import math
import re
from urllib.parse import urlsplit

VERSION = "search-post-edit-v2"
TOOL_NAME = "translation_search_batch"
TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Search translation evidence for source spans in one search round.",
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "span_id": {"type": "integer", "minimum": 0},
                            "query": {"type": "string", "minLength": 1, "maxLength": 128},
                        },
                        "required": ["span_id", "query"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["queries"],
            "additionalProperties": False,
        },
    },
}


class ProtocolError(ValueError):
    pass


def loads(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ProtocolError("duplicate_json_key")
            result[key] = value
        return result

    try:
        return json.loads(
            text,
            object_pairs_hook=unique,
            parse_constant=lambda _: (_ for _ in ()).throw(ProtocolError("invalid_json")),
        )
    except (ValueError, TypeError) as exc:
        raise ProtocolError("invalid_json") from exc


def validate_budget(max_rounds):
    if type(max_rounds) is not int or max_rounds < 0:
        raise ProtocolError("max_search_rounds_must_be_nonnegative_integer")


def validate_queries(arguments, span_count):
    if not isinstance(arguments, dict) or set(arguments) != {"queries"}:
        raise ProtocolError("invalid_batch_parameters")
    queries = arguments["queries"]
    if not isinstance(queries, list) or not 1 <= len(queries) <= span_count:
        raise ProtocolError("query_count_exceeds_spans_or_empty")
    normalized, seen = [], set()
    for query in queries:
        if (
            not isinstance(query, dict)
            or set(query) - {"span_id", "query", "need_content"}
            or not {"span_id", "query"} <= set(query)
        ):
            raise ProtocolError("invalid_query_parameters")
        sid, text, content = query["span_id"], query["query"], query.get("need_content", False)
        if type(sid) is not int or not 0 <= sid < span_count or sid in seen:
            raise ProtocolError("invalid_or_duplicate_span_id")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 128:
            raise ProtocolError("invalid_query_length")
        if re.search(r"(?:^|\s)-?(?:site|lang|ori_question|after|before):", text, re.I):
            raise ProtocolError("query_contains_search_operator")
        if type(content) is not bool:
            raise ProtocolError("need_content_must_be_boolean")
        seen.add(sid)
        normalized.append(dict(span_id=sid, query=text.strip(), need_content=content))
    return {"queries": normalized}


def require_analysis(text):
    """Validate the pilot's mandatory, nonempty Analysis section."""
    if not isinstance(text, str):
        raise ProtocolError("missing_analysis")
    match = re.fullmatch(r"# Analysis[ \t]*\r?\n(.+)", text.strip(), re.S)
    if not match or not match[1].strip():
        raise ProtocolError("missing_analysis")
    analysis = match[1].strip()
    if re.search(r"^# (?:Analysis|Final JSON)[ \t]*$", analysis, re.M) or re.search(
        r"</?(?:think|thinking)>", analysis
    ):
        raise ProtocolError("invalid_analysis_format")
    return analysis


def resolve_format(extra=None, *, prompt_type=None, think_tag=None):
    """Explicit configuration overrides per-record metadata; old records use INST."""
    extra = extra or {}
    prompt_type = prompt_type if prompt_type is not None else extra.get('prompt_type', 'inst')
    think_tag = think_tag if think_tag is not None else extra.get('think_tag', 'think')
    if prompt_type not in ('inst', 'fit'):
        raise ValueError('prompt_type must be inst or fit')
    if not isinstance(think_tag, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', think_tag):
        raise ValueError('think_tag must be a bare tag name matching [A-Za-z][A-Za-z0-9_-]*')
    return prompt_type, think_tag


def parse_fit_turn(content, tool_calls=None, *, think_tag='think'):
    resolve_format(prompt_type='fit', think_tag=think_tag)
    if not isinstance(content, str):
        raise ProtocolError('missing_thinking_tags')
    match = re.fullmatch(
        rf'\s*<{re.escape(think_tag)}>(.*?)</{re.escape(think_tag)}>\s*(.*)', content, re.S)
    if not match:
        raise ProtocolError('missing_thinking_tags')
    analysis, answer = match[1], match[2].strip()
    if any(tag in analysis or tag in answer for tag in (f'<{think_tag}>', f'</{think_tag}>')):
        raise ProtocolError('duplicate_thinking_tags')
    if tool_calls is not None and not isinstance(tool_calls, list):
        raise ProtocolError('invalid_tool_calls')
    if tool_calls:
        if answer:
            raise ProtocolError('mixed_tool_call_and_content')
        if len(tool_calls) != 1:
            raise ProtocolError('expected_one_batch_call')
        call = tool_calls[0]
        if not isinstance(call, dict) or call.get('type', 'function') != 'function':
            raise ProtocolError('invalid_tool_call')
        function = call.get('function')
        if not isinstance(function, dict) or function.get('name') != TOOL_NAME:
            raise ProtocolError('unknown_tool')
        arguments = function.get('arguments')
        arguments = loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(arguments, dict):
            raise ProtocolError('invalid_batch_parameters')
        return 'search', arguments
    if answer.startswith('<tool_call>'):
        match = re.fullmatch(r'<tool_call>\s*(.*?)\s*</tool_call>', answer, re.S)
        if not match:
            raise ProtocolError('expected_one_complete_batch_call')
        call = loads(match[1])
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise ProtocolError('invalid_tool_call')
        if call['name'] != TOOL_NAME:
            raise ProtocolError('unknown_tool')
        if not isinstance(call['arguments'], dict):
            raise ProtocolError('invalid_batch_parameters')
        return 'search', call['arguments']
    final = loads(answer)
    if (not isinstance(final, dict) or set(final) != {'translation'}
            or not isinstance(final['translation'], str) or not final['translation'].strip()):
        raise ProtocolError('invalid_final_translation')
    return 'finish', final['translation']


def parse_turn(content, tool_calls=None, *, prompt_type='inst', think_tag='think'):
    """Pilot envelope: mandatory Analysis, then native call or fenced Final JSON.

    Native APIs put Analysis in content and calls in tool_calls. Hermes contains
    both in one generated string. Never repair missing sections or invalid JSON.
    """
    resolve_format(prompt_type=prompt_type, think_tag=think_tag)
    if prompt_type == 'fit':
        return parse_fit_turn(content, tool_calls, think_tag=think_tag)
    if tool_calls is not None and not isinstance(tool_calls, list):
        raise ProtocolError("invalid_tool_calls")
    if tool_calls:
        if len(tool_calls) != 1:
            raise ProtocolError("expected_one_batch_call")
        require_analysis(content)
        call = tool_calls[0]
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise ProtocolError("invalid_tool_call")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != TOOL_NAME:
            raise ProtocolError("unknown_tool")
        return "search", loads(function.get("arguments"))
    if not isinstance(content, str):
        raise ProtocolError("missing_assistant_content")
    text = content.strip()
    if "<tool_call>" in text or "</tool_call>" in text:
        matches = list(re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.S))
        if len(matches) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
            raise ProtocolError("expected_one_complete_batch_call")
        match = matches[0]
        require_analysis(text[: match.start()])
        if text[match.end() :].strip():
            raise ProtocolError("unexpected_text_after_tool_call")
        call = loads(match[1])
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            raise ProtocolError("invalid_tool_call")
        if call["name"] != TOOL_NAME:
            raise ProtocolError("unknown_tool")
        return "search", call["arguments"]
    if not re.match(r"^# Analysis[ \t]*\r?\n", text):
        raise ProtocolError("missing_analysis")
    match = re.fullmatch(
        r"(# Analysis[ \t]*\r?\n.+?)\r?\n# Final JSON[ \t]*\r?\n"
        r"```json[ \t]*\r?\n(.*?)\r?\n```",
        text,
        re.S,
    )
    if not match:
        raise ProtocolError("invalid_final_envelope")
    require_analysis(match[1])
    final = loads(match[2])
    if (
        not isinstance(final, dict)
        or set(final) != {"translation"}
        or not isinstance(final["translation"], str)
        or not final["translation"].strip()
    ):
        raise ProtocolError("invalid_final_translation")
    return "finish", final["translation"]


DEFAULT_EVIDENCE_CONFIG = {
    "field_token_limits": {"title": 512, "url": 512, "snippet": 512, "summary": 800, "content": 2048},
    "max_tool_response_tokens": 8192,
    "compress_url_and_score": True,
}
EVIDENCE_POLICY_VERSION = "token-evidence-v1"


class EvidenceBudgetError(ValueError):
    """Even omission markers cannot fit the available tool-message budget."""


def evidence_config(options=None):
    """Resolve partial overrides and reject configuration errors before a rollout."""
    config = copy.deepcopy(DEFAULT_EVIDENCE_CONFIG)
    options = dict(options or {})
    if set(options) - set(config):
        raise ValueError("Unknown evidence configuration option")
    limits = dict(options.pop("field_token_limits", {}) or {})
    if set(limits) - set(config["field_token_limits"]):
        raise ValueError("Unknown evidence field")
    config["field_token_limits"].update(limits)
    config.update(options)
    for value in [config["max_tool_response_tokens"], *config["field_token_limits"].values()]:
        if type(value) is not int or value < 1:
            raise ValueError("Evidence token limits must be positive integers")
    if type(config["compress_url_and_score"]) is not bool:
        raise ValueError("compress_url_and_score must be boolean")
    return config


def tool_error(reason):
    return {
        "results_by_span": [], "error": reason, "search_rounds_remaining": 0,
        "instruction": "Search is unavailable. Do not call tools again. Output the final translation now.",
    }


def truncate_tokens(text, limit, tokenizer):
    """Keep a Unicode-safe prefix; the ellipsis counts towards the token limit."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= limit:
        return text
    suffix = "..."
    suffix_size = len(tokenizer.encode(suffix, add_special_tokens=False))
    if suffix_size > limit:
        raise ValueError("Field token limit cannot fit the ellipsis")
    end = min(len(ids), limit - suffix_size)
    while end >= 0:
        prefix = tokenizer.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        candidate = prefix + suffix
        if not prefix.endswith("\ufffd") and len(tokenizer.encode(candidate, add_special_tokens=False)) <= limit:
            return candidate
        end -= 1
    return suffix


def compact_evidence(payload, span_ids, *, tokenizer, max_tokens=8192,
                     field_token_limits=None, compress_url_and_score=True,
                     search_rounds_remaining=None, count_tokens=None):
    """Validate, truncate fields, then replace lowest-scored results with markers.

    count_tokens optionally counts the serialized JSON including chat framing.
    Raw evidence and service metadata are returned separately, never in model input.
    """
    config = evidence_config(dict(max_tool_response_tokens=max_tokens,
        field_token_limits=field_token_limits, compress_url_and_score=compress_url_and_score))
    limits = config["field_token_limits"]
    count = count_tokens or (lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    if not isinstance(payload, dict) or not isinstance(payload.get("results_by_span"), list):
        raise ValueError("invalid_search_response")
    rows = payload["results_by_span"]
    if len(rows) != len(span_ids):
        raise ValueError("search_response_span_mismatch")
    evidence, metadata, ranked = [], [], []
    truncated = False
    for row_index, (row, sid) in enumerate(zip(rows, span_ids, strict=True)):
        if not isinstance(row, dict) or type(row.get("span_id")) is not int or row["span_id"] != sid:
            raise ValueError("search_response_span_mismatch")
        if row.get("error") is not None:
            raise ValueError("search_service_query_failed")
        if not isinstance(row.get("results"), list):
            raise ValueError("invalid_search_results")
        results = []
        stats = {"field_truncations": 0, "dropped_results": 0}
        for index, result in enumerate(row["results"]):
            if not isinstance(result, dict):
                raise ValueError("invalid_search_result")
            item = {}
            for key, limit in limits.items():
                value = result.get(key)
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError("invalid_search_result_text")
                    if key == "url" and compress_url_and_score and value:
                        value = urlsplit(value if "://" in value else "//" + value).netloc
                    item[key] = truncate_tokens(value, limit, tokenizer)
                    if item[key] != value:
                        truncated = True
                        stats["field_truncations"] += 1
            for key in ("authority", "rerank_score"):
                value = result.get(key)
                if type(value) in (int, float):
                    if not math.isfinite(value):
                        raise ValueError("invalid_search_result_number")
                    item[key] = round(value, 2) if key == "rerank_score" and compress_url_and_score else value
            score = result.get("rerank_score")
            score = score if type(score) in (int, float) else -math.inf
            ranked.append((score, -len(ranked), row_index, index))
            results.append(item)
        evidence.append({"span_id": sid, "results": results, "filtered_count": row.get("filtered_count", 0)})
        metadata.append({"span_id": sid, "meta": row.get("meta", {}),
                         "raw_results": copy.deepcopy(row["results"]), "compression": stats})
    output = {"results_by_span": evidence, "truncated": truncated}
    if search_rounds_remaining is not None:
        output["search_rounds_remaining"] = search_rounds_remaining
    serialize = lambda obj: json.dumps(obj, ensure_ascii=False, allow_nan=False)
    # Count only model-visible fields; service metadata remains outside the prompt.
    original = {
        "results_by_span": [
            {"span_id": row["span_id"], "filtered_count": row.get("filtered_count", 0),
             "results": [{key: value for key, value in result.items()
                          if key in {*limits, "authority", "rerank_score"}}
                         for result in row["results"]]}
            for row in rows
        ],
        "truncated": False,
    }
    if search_rounds_remaining is not None:
        original["search_rounds_remaining"] = search_rounds_remaining
    before = count(serialize(original))
    ordered = iter(sorted(ranked))
    while count(serialize(output)) > max_tokens:
        try:
            _, _, row_index, index = next(ordered)
        except StopIteration as exc:
            raise EvidenceBudgetError("search_response_budget_too_small") from exc
        evidence[row_index]["results"][index] = {"omitted": True, "reason": "token_budget_exceeded"}
        metadata[row_index]["compression"]["dropped_results"] += 1
        output["truncated"] = True
    if metadata:
        metadata[0]["compression"].update(original_tokens=before, compacted_tokens=count(serialize(output)))
    return output, metadata
