import asyncio
import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl.experimental.agent_loop.search_post_edit_agent_loop import SearchPostEditAgentLoop
from verl.tools.search_post_edit_protocol import TOOL_SCHEMA
from verl.tools.translation_search_tool import SearchServiceError


class Tokenizer:
    eos_token = '<eos>'

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode(errors='replace')

    def apply_chat_template(self, messages, **kwargs):
        if messages == [{}]:
            return []
        text = ''.join(m['role'] + '\n' + m['content'] + '\n' for m in messages)
        if kwargs.get('add_generation_prompt'):
            text += 'assistant\n'
        return self.encode(text)


CALL = '<thinking>Check.</thinking>\n<tool_call>\n' + json.dumps({
    'name': 'translation_search_batch', 'arguments': {'queries': [{'span_id': 0, 'query': 'Meaning?'}]},
}) + '\n</tool_call><eos>'
FINAL = '<thinking>Supported.</thinking>\n{"translation":"done"}<eos>'


async def rollout(
    replies, *, payload=None, search_error=False, limit=4096, rounds=2, compression=None, cancelled_state=None
):
    loop = SearchPostEditAgentLoop.__new__(SearchPostEditAgentLoop)
    loop.tokenizer = Tokenizer()
    loop.config = OmegaConf.create({'data': {}, 'actor_rollout_ref': {'rollout': {
        'agent': {'search_post_edit': compression or {}}, 'response_length': limit,
        'prompt_length': 4096, 'max_model_len': None, 'calculate_log_probs': True,
    }}})
    state = cancelled_state or SimpleNamespace(searches=0, released=False, prompts=[], sampled=[])
    stream = iter(replies)

    async def generate(**kwargs):
        if cancelled_state is not None:
            raise asyncio.CancelledError
        state.prompts.append(kwargs['prompt_ids'])
        ids = loop.tokenizer.encode(next(stream))
        state.sampled.append(ids)
        return SimpleNamespace(token_ids=ids, log_probs=[-0.5] * len(ids))

    async def create(**kwargs):
        return 'instance', None

    async def execute(instance, body):
        state.searches += 1
        if search_error:
            raise SearchServiceError('search_service_failed:HTTPStatusError')
        data = payload or {'results_by_span': [{'span_id': 0, 'results': []}]}
        return SimpleNamespace(text=json.dumps(data)), 0, {'queries': body['queries']}

    async def release(instance):
        state.released = True

    loop.server_manager = SimpleNamespace(generate=generate)
    loop.search_tool = SimpleNamespace(tool_schema=SimpleNamespace(model_dump=lambda **kw: TOOL_SCHEMA),
                                      create=create, execute=execute, release=release)
    result = await loop.run({}, extra_info={'max_search_rounds': rounds, 'span_count': 1,
        'spans': [{'span_id': 0}], 'prompt_type': 'fit', 'think_tag': 'thinking'},
        raw_prompt=[{'role': 'user', 'content': 'Translate the source.'}])
    assert state.released
    assert len(result.response_ids) == len(result.response_mask) == len(result.response_logprobs)
    assert len(result.response_ids) <= limit
    sampled = [t for t, m in zip(result.response_ids, result.response_mask, strict=True) if m]
    assert sampled == [t for turn in state.sampled for t in turn][:len(sampled)]
    assert all(p == (-0.5 if m else 0) for p, m in zip(result.response_logprobs, result.response_mask, strict=True))
    return result, state


def test_two_searches_and_final_preserve_masks_and_tokens():
    result, state = asyncio.run(rollout([CALL, CALL, FINAL]))
    assert result.extra_fields['post_edit_termination'] == 'finished'
    assert result.extra_fields['post_edit_translation'] == 'done'
    assert state.searches == 2


@pytest.mark.parametrize('kind', ['search', 'invalid_response', 'budget', 'parameters'])
def test_error_result_then_one_valid_final(kind):
    call = CALL.replace('"span_id": 0', '"span_id": 9') if kind == 'parameters' else CALL
    kwargs = {'search_error': kind == 'search', 'rounds': 0 if kind == 'budget' else 2}
    if kind == 'invalid_response':
        kwargs['payload'] = {'bad': True}
    result, state = asyncio.run(rollout([call, FINAL], **kwargs))
    assert result.extra_fields['post_edit_termination'] == 'finished'
    assert result.extra_fields['post_edit_recovery_reason']
    trace = json.loads(result.extra_fields['post_edit_trace'])
    assert json.loads(trace[1]['content'])['search_rounds_remaining'] == 0
    assert trace[1]['delivered']
    assert state.searches == int(kind in ('search', 'invalid_response'))


def test_error_repeated_tool_call_stops_without_search_or_loop():
    result, state = asyncio.run(rollout([CALL, CALL], search_error=True))
    assert result.extra_fields['post_edit_termination'] == 'search_failed'
    assert state.searches == 1 and len(state.prompts) == 2


def test_tool_budget_uses_chat_framing_and_drops_low_scores():
    payload = {'results_by_span': [{'span_id': 0, 'results': [
        {'summary': 'A' * 700, 'rerank_score': 0.9}, {'summary': 'B' * 700, 'rerank_score': 0.1},
    ]}]}
    result, _ = asyncio.run(rollout([CALL, FINAL], payload=payload, compression={'max_tool_response_tokens': 1000}))
    trace = json.loads(result.extra_fields['post_edit_trace'])
    tool = json.loads(trace[1]['content'])
    assert tool['results_by_span'][0]['results'][1]['omitted']
    assert result.extra_fields['post_edit_termination'] == 'finished'


def test_budget_exhaustion_accepts_missing_final():
    result, state = asyncio.run(rollout([CALL], limit=len(CALL.encode()) + 1))
    assert result.extra_fields['post_edit_termination'] == 'context_limit'
    assert result.extra_fields['post_edit_translation'] == ''
    result, _ = asyncio.run(rollout(['x' * 100], limit=50))
    assert result.extra_fields['post_edit_termination'] == 'length_limit'


def test_cancellation_releases_tool_instance():
    state = SimpleNamespace(searches=0, released=False, prompts=[], sampled=[])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(rollout([], cancelled_state=state))
    assert state.released and state.searches == 0


def test_recovered_final_still_passes_reward_validation():
    from reward_utils.search_post_edit_reward import final_translation, tool_statistics

    result, _ = asyncio.run(rollout([CALL, FINAL], search_error=True))
    fields = result.extra_fields
    assert final_translation(fields, prompt_type='fit', think_tag='thinking') == 'done'
    batch = {key: [value] for key, value in fields.items()}
    stats = tool_statistics(batch, 1)
    assert stats['recovery_search_failed'] == stats['recovered_rollouts'] == 1
    assert stats['search_rounds'] == stats['tool_queries'] == 1


def test_search_adapter_preserves_raw_evidence():
    import httpx

    from verl.tools.translation_search_tool import TranslationSearchTool

    payload = {'results_by_span': [{'span_id': 0, 'results': [
        {'summary': 'unmodified' * 4000, 'url': 'https://example.org/full/path', 'rerank_score': 0.987654},
    ]}]}

    async def run():
        tool = TranslationSearchTool({'service_url': 'http://search'})
        tool.client = httpx.AsyncClient(base_url='http://search', transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)
        ))
        instance, _ = await tool.create(create_kwargs={'span_count': 1})
        try:
            response, _, metadata = await tool.execute(instance, {'queries': [{'span_id': 0, 'query': 'Meaning?'}]})
            assert json.loads(response.text) == payload
            assert metadata['queries'][0]['span_id'] == 0
        finally:
            await tool.release(instance)
            await tool.aclose()

    asyncio.run(run())
