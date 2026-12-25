"""Unit tests for bounded 2D VirtualGridExecutor."""

from __future__ import annotations

import pytest

from swara.core.executor import VirtualGridExecutor


def test_executes_moves_and_clamps_to_bounds():
    exe = VirtualGridExecutor(width=5, height=5, start=(2, 2))
    res = exe.execute(["move_right", "move_right", "move_right", "move_up"])
    assert res.final_position == (4, 3)
    assert res.steps[2].clamped is True
    assert res.steps[3].clamped is False


def test_reset_and_stay_and_invalid_action():
    exe = VirtualGridExecutor(width=5, height=5, start=(1, 1))
    exe.execute(["move_left", "move_left", "stay", "reset"])
    assert exe.position == (1, 1)

    with pytest.raises(ValueError):
        exe.execute(["teleport"])
