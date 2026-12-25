"""Bounded deterministic virtual 2D grid executor for parsed commands."""

from __future__ import annotations

from pydantic import BaseModel

ACTION_DELTAS: dict[str, tuple[int, int]] = {
    "move_right": (1, 0),
    "move_left": (-1, 0),
    "move_up": (0, 1),
    "move_down": (0, -1),
    "stay": (0, 0),
}


class ExecutionStep(BaseModel):
    action: str
    before: tuple[int, int]
    after: tuple[int, int]
    clamped: bool


class ExecutionResult(BaseModel):
    start_position: tuple[int, int]
    final_position: tuple[int, int]
    steps: list[ExecutionStep]


class VirtualGridExecutor:
    """Simulates command execution on a bounded [0, width-1] x [0, height-1] 2D grid."""

    def __init__(
        self,
        width: int = 5,
        height: int = 5,
        start: tuple[int, int] = (2, 2),
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Grid dimensions must be positive")
        sx, sy = start
        if not (0 <= sx < width and 0 <= sy < height):
            raise ValueError(f"Start position {start} out of bounds for {width}x{height} grid")
        self.width = width
        self.height = height
        self.start = start
        self.position: tuple[int, int] = start

    def reset(self) -> tuple[int, int]:
        self.position = self.start
        return self.position

    def execute(self, actions: list[str]) -> ExecutionResult:
        origin = self.position
        steps: list[ExecutionStep] = []
        for action in actions:
            before = self.position
            if action == "reset":
                self.position = self.start
                steps.append(
                    ExecutionStep(action=action, before=before, after=self.position, clamped=False)
                )
                continue
            if action not in ACTION_DELTAS:
                raise ValueError(f"Unsupported action '{action}'")
            dx, dy = ACTION_DELTAS[action]
            raw_x, raw_y = before[0] + dx, before[1] + dy
            clamped_x = max(0, min(self.width - 1, raw_x))
            clamped_y = max(0, min(self.height - 1, raw_y))
            after = (clamped_x, clamped_y)
            self.position = after
            steps.append(
                ExecutionStep(
                    action=action,
                    before=before,
                    after=after,
                    clamped=(after != (raw_x, raw_y)),
                )
            )
        return ExecutionResult(start_position=origin, final_position=self.position, steps=steps)
