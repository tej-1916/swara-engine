"""Unit tests for typed compositional AST parser."""

from __future__ import annotations

import pytest

from swara.core.decoder import DecodedToken
from swara.core.grammar import CompositionalParser, ParseError, flatten_ast, format_ast
from swara.core.memory import VocabularyMemory


def _token(entry, is_unknown: bool = False) -> DecodedToken:
    return DecodedToken(
        word_id=None if is_unknown else entry.word_id,
        label="<UNKNOWN>" if is_unknown else entry.label,
        semantic_role=None if is_unknown else entry.semantic_role,
        start_frame=0,
        end_frame=10,
        dtw_score=0.2 if is_unknown else 0.9,
        pooled_score=0.2 if is_unknown else 0.9,
        score=0.2 if is_unknown else 0.9,
        margin=0.0 if is_unknown else 0.3,
        runner_up_label=None,
        is_unknown=is_unknown,
        reject_reason="unknown" if is_unknown else None,
    )


def _setup_vocab(tmp_path):
    import numpy as np

    mem = VocabularyMemory(tmp_path / "vocab")
    dummy = np.ones((5, 39), dtype=np.float32)
    dummy /= np.linalg.norm(dummy, axis=1, keepdims=True)
    act_r = mem.enroll(
        label="TokR",
        semantic_role="action",
        action="move_right",
        templates=[dummy],
        extractor_name="mfcc-39-cmvn",
    )
    act_u = mem.enroll(
        label="TokU",
        semantic_role="action",
        action="move_up",
        templates=[dummy],
        extractor_name="mfcc-39-cmvn",
    )
    mod_pre = mem.enroll(
        label="Pre2",
        semantic_role="multiplier",
        repeat=2,
        attachment="prefix",
        templates=[dummy],
        extractor_name="mfcc-39-cmvn",
    )
    mod_post = mem.enroll(
        label="Post3",
        semantic_role="multiplier",
        repeat=3,
        attachment="postfix",
        templates=[dummy],
        extractor_name="mfcc-39-cmvn",
    )
    inv = mem.enroll(
        label="Flip",
        semantic_role="invert",
        attachment="prefix",
        templates=[dummy],
        extractor_name="mfcc-39-cmvn",
    )
    comb = mem.enroll(
        label="Then", semantic_role="combinator", templates=[dummy], extractor_name="mfcc-39-cmvn"
    )
    return mem, act_r, act_u, mod_pre, mod_post, inv, comb


def test_prefix_and_postfix_modifiers(tmp_path):
    mem, act_r, act_u, mod_pre, mod_post, _, _ = _setup_vocab(tmp_path)
    parser = CompositionalParser()

    ast_pre = parser.parse([_token(mod_pre), _token(act_r)], mem)
    assert flatten_ast(ast_pre) == ["move_right", "move_right"]
    assert "repeat(2" in format_ast(ast_pre)

    ast_post = parser.parse([_token(act_u), _token(mod_post)], mem)
    assert flatten_ast(ast_post) == ["move_up", "move_up", "move_up"]


def test_nested_invert_multiplier_and_sequence(tmp_path):
    mem, act_r, act_u, mod_pre, _, inv, comb = _setup_vocab(tmp_path)
    parser = CompositionalParser()

    ast = parser.parse(
        [_token(mod_pre), _token(inv), _token(act_r), _token(comb), _token(act_u)],
        mem,
    )
    assert flatten_ast(ast) == ["move_left", "move_left", "move_up"]


def test_rejects_unknown_tokens_and_dangling_modifiers(tmp_path):
    mem, act_r, _, mod_pre, mod_post, _, _ = _setup_vocab(tmp_path)
    parser = CompositionalParser()

    with pytest.raises(ParseError):
        parser.parse([], mem)

    with pytest.raises(ParseError):
        parser.parse([_token(mod_pre), _token(act_r, is_unknown=True)], mem)

    with pytest.raises(ParseError):
        parser.parse([_token(mod_pre)], mem)

    with pytest.raises(ParseError):
        parser.parse([_token(mod_post), _token(act_r)], mem)
