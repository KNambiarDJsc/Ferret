"""Tests `render_batches_from_messages` against a fake tokenizer that faithfully reproduces
the two real-transformers behaviors that broke the first implementation (verified by hand
against `hf-internal-testing/tiny-random-LlamaForCausalLM` -- see docs/development-log.md):

1. `apply_chat_template` enforces role alternation across the *whole* messages list it's
   given, so calling it one message at a time (rather than on growing full-conversation
   prefixes) raises past the first turn.
2. `apply_chat_template(tokenize=True)` can return a dict-like `BatchEncoding` (not a bare
   `list[int]`) depending on the transformers version.

This fake doesn't require the real `transformers` package to be installed, so the regression
runs in the normal test suite.
"""

import pytest

from ferret.integrations.transformers import render_batches_from_messages

BOS, EOS = 1, 2


class _BatchEncodingLike(dict):
    """Minimal dict-like stand-in for transformers' BatchEncoding: indexable by string key,
    NOT a `list` instance -- this is exactly the distinction `_apply_chat_template_ids` must
    get right."""


def _tokens_for(role: str, content: str) -> list[int]:
    # Deterministic, content-derived "tokens" -- role marker + one id per word.
    marker = 100 if role == "user" else 200
    return [marker] + [hash(w) % 1000 + 300 for w in content.split()]


class AlternatingFakeTokenizer:
    """Mimics real chat-template alternation enforcement and multi-turn rendering, returning
    a BatchEncoding-like object (the modern-transformers shape)."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        expected_role = "user"
        for msg in messages:
            if msg["role"] != expected_role:
                raise ValueError("Conversation roles must alternate user/assistant/user/...")
            expected_role = "assistant" if expected_role == "user" else "user"

        ids = [BOS]
        for msg in messages:
            ids.extend(_tokens_for(msg["role"], msg["content"]))
            if msg["role"] == "assistant":
                ids.append(EOS)
        if not tokenize:
            return " ".join(str(t) for t in ids)
        return _BatchEncodingLike(input_ids=ids, attention_mask=[1] * len(ids))


class PlainListFakeTokenizer(AlternatingFakeTokenizer):
    """Same behavior, but returns a bare list[int] (the older-transformers shape)."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        result = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return result["input_ids"] if tokenize else result


@pytest.mark.parametrize("tokenizer_cls", [AlternatingFakeTokenizer, PlainListFakeTokenizer])
def test_render_batches_masks_only_assistant_turns(tokenizer_cls):
    tok = tokenizer_cls()
    examples = [
        {
            "messages": [
                {"role": "user", "content": "hi there"},
                {"role": "assistant", "content": "hello friend"},
            ]
        }
    ]
    batches = render_batches_from_messages(tok, examples, max_seq_length=128)
    assert len(batches) == 1
    b = batches[0]

    assistant_ids = _tokens_for("assistant", "hello friend") + [EOS]
    valid_labels = [t for t in b.labels if t != -100]
    assert valid_labels == assistant_ids

    user_ids = _tokens_for("user", "hi there")
    assert b.input_ids[: 1 + len(user_ids)] == [BOS] + user_ids


def test_render_batches_multi_turn_masks_both_assistant_turns():
    tok = AlternatingFakeTokenizer()
    examples = [
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        }
    ]
    batches = render_batches_from_messages(tok, examples, max_seq_length=128)
    b = batches[0]

    expected_valid = (_tokens_for("assistant", "b") + [EOS]) + (
        _tokens_for("assistant", "d") + [EOS]
    )
    valid_labels = [t for t in b.labels if t != -100]
    assert valid_labels == expected_valid

    # Every user token must be masked.
    user_token_ids = set(_tokens_for("user", "a")) | set(_tokens_for("user", "c"))
    for input_id, label in zip(b.input_ids, b.labels, strict=True):
        if input_id in user_token_ids:
            assert label == -100


def test_render_batches_would_have_caught_the_single_message_bug():
    """The original implementation called apply_chat_template one message at a time. Against
    an alternation-enforcing template, that fails on the second call (a single-element
    [assistant_message] list starts with role 'assistant', violating 'must start with
    user'). This is a direct regression test for that bug: it fails if
    render_batches_from_messages goes back to rendering messages one at a time."""
    tok = AlternatingFakeTokenizer()
    with pytest.raises(ValueError, match="alternate"):
        tok.apply_chat_template(
            [{"role": "assistant", "content": "d"}]
        )  # sanity: the fake fails too

    examples = [
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
            ]
        }
    ]
    # Must NOT raise: render_batches_from_messages always renders full growing prefixes.
    render_batches_from_messages(tok, examples, max_seq_length=128)


def test_render_batches_respects_max_seq_length():
    tok = AlternatingFakeTokenizer()
    examples = [
        {
            "messages": [
                {"role": "user", "content": "a b c d e"},
                {"role": "assistant", "content": "f g h i j"},
            ]
        }
    ]
    batches = render_batches_from_messages(tok, examples, max_seq_length=5)
    assert len(batches[0].input_ids) == 5
    assert len(batches[0].labels) == 5


def test_render_batches_skips_examples_without_messages():
    tok = AlternatingFakeTokenizer()
    batches = render_batches_from_messages(tok, [{"messages": []}, {}], max_seq_length=128)
    assert batches == []
