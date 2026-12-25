"""Typed compositional AST parser supporting prefix, postfix, and nearest modifiers."""

from __future__ import annotations

from dataclasses import dataclass

from swara.core.decoder import DecodedToken
from swara.core.memory import AttachmentBias, SemanticRole, VocabularyMemory

MAX_EXPANDED_STEPS = 64

INVERSION_MAP: dict[str, str] = {
    "move_right": "move_left",
    "move_left": "move_right",
    "move_up": "move_down",
    "move_down": "move_up",
    "reset": "reset",
    "stay": "stay",
}


class ParseError(ValueError):
    """Raised when decoded tokens contain unknowns or invalid grammatical structure."""


@dataclass(frozen=True, slots=True)
class ActionNode:
    action: str


@dataclass(frozen=True, slots=True)
class InvertNode:
    child: ASTNode


@dataclass(frozen=True, slots=True)
class RepeatNode:
    count: int
    child: ASTNode


@dataclass(frozen=True, slots=True)
class SequenceNode:
    children: tuple[ASTNode, ...]


ASTNode = ActionNode | InvertNode | RepeatNode | SequenceNode


@dataclass(slots=True)
class _Item:
    role: SemanticRole
    attachment: AttachmentBias
    action: str | None = None
    repeat: int | None = None
    node: ASTNode | None = None
    label: str = ""


class CompositionalParser:
    """Parses verified word tokens into a deterministic typed command AST."""

    def parse(self, tokens: list[DecodedToken], memory: VocabularyMemory) -> ASTNode:
        if not tokens:
            raise ParseError("Cannot parse empty token list")

        items: list[_Item] = []
        for tok in tokens:
            if tok.is_unknown or tok.word_id is None:
                raise ParseError(f"Refusing to parse unknown token '{tok.label}'")
            entry = memory.get(tok.word_id)
            if entry is None:
                raise ParseError(f"Token references missing vocabulary entry '{tok.word_id}'")
            if entry.semantic_role == "action":
                if not entry.action:
                    raise ParseError(f"Action word '{entry.label}' lacks bound action")
                items.append(
                    _Item(
                        role="action",
                        attachment=entry.attachment,
                        action=entry.action,
                        node=ActionNode(entry.action),
                        label=entry.label,
                    )
                )
            elif entry.semantic_role == "multiplier":
                if entry.repeat is None:
                    raise ParseError(f"Multiplier word '{entry.label}' lacks repeat count")
                items.append(
                    _Item(
                        role="multiplier",
                        attachment=entry.attachment,
                        repeat=entry.repeat,
                        label=entry.label,
                    )
                )
            elif entry.semantic_role == "invert":
                items.append(_Item(role="invert", attachment=entry.attachment, label=entry.label))
            elif entry.semantic_role == "combinator":
                items.append(
                    _Item(role="combinator", attachment=entry.attachment, label=entry.label)
                )
            else:
                raise ParseError(f"Unsupported semantic role '{entry.semantic_role}'")

        # Split into clauses separated by explicit combinators.
        clauses: list[list[_Item]] = []
        current: list[_Item] = []
        for item in items:
            if item.role == "combinator":
                if not current:
                    raise ParseError(f"Combinator '{item.label}' missing left operand")
                clauses.append(current)
                current = []
            else:
                current.append(item)
        if not current:
            raise ParseError("Trailing combinator missing right operand")
        clauses.append(current)

        parsed_clauses: list[ASTNode] = [self._parse_clause(c) for c in clauses]
        if len(parsed_clauses) == 1:
            return parsed_clauses[0]
        return SequenceNode(tuple(parsed_clauses))

    def _parse_clause(self, clause: list[_Item]) -> ASTNode:
        # Step 1: bind invert modifiers first (tighter precedence than repeat).
        work = self._bind_modifiers(clause, target_role="invert")
        # Step 2: bind multiplier modifiers (repeat).
        work = self._bind_modifiers(work, target_role="multiplier")

        nodes: list[ASTNode] = []
        for item in work:
            if item.node is None:
                raise ParseError(
                    f"Dangling modifier '{item.label}' ({item.role}) with no target action"
                )
            nodes.append(item.node)
        if not nodes:
            raise ParseError("Empty command clause")
        return nodes[0] if len(nodes) == 1 else SequenceNode(tuple(nodes))

    @staticmethod
    def _wrap(mod: _Item, child: ASTNode) -> ASTNode:
        if mod.role == "invert":
            return InvertNode(child)
        assert mod.repeat is not None
        return RepeatNode(mod.repeat, child)

    def _bind_modifiers(self, items: list[_Item], *, target_role: SemanticRole) -> list[_Item]:
        """Fold prefix, postfix, and nearest modifiers cleanly."""
        # Fold prefix modifiers right-to-left so nested prefixes compose cleanly.
        work = list(items)
        idx = len(work) - 1
        while idx >= 0:
            item = work[idx]
            if (
                item.role == target_role
                and item.node is None
                and item.attachment in ("prefix", "nearest")
            ):
                has_right = idx + 1 < len(work) and work[idx + 1].node is not None
                has_left = idx - 1 >= 0 and work[idx - 1].node is not None
                if item.attachment == "prefix":
                    if not has_right:
                        raise ParseError(
                            f"Prefix modifier '{item.label}' requires a following action"
                        )
                    target = work.pop(idx + 1)
                    assert target.node is not None
                    work[idx] = _Item(
                        role="action",
                        attachment="nearest",
                        node=self._wrap(item, target.node),
                        label=f"{item.label}({target.label})",
                    )
                elif has_right and not has_left:
                    target = work.pop(idx + 1)
                    assert target.node is not None
                    work[idx] = _Item(
                        role="action",
                        attachment="nearest",
                        node=self._wrap(item, target.node),
                        label=f"{item.label}({target.label})",
                    )
            idx -= 1

        # Next fold postfix (and remaining nearest) modifiers left to right.
        out: list[_Item] = []
        for item in work:
            if (
                item.role == target_role
                and item.node is None
                and item.attachment in ("postfix", "nearest")
            ):
                if not out or out[-1].node is None:
                    raise ParseError(f"Postfix modifier '{item.label}' requires a preceding action")
                prev = out.pop()
                assert prev.node is not None
                out.append(
                    _Item(
                        role="action",
                        attachment="nearest",
                        node=self._wrap(item, prev.node),
                        label=f"{prev.label}({item.label})",
                    )
                )
            else:
                out.append(item)
        return out


def flatten_ast(
    node: ASTNode, *, _inverted: bool = False, max_steps: int = MAX_EXPANDED_STEPS
) -> list[str]:
    """Expand a typed AST into a bounded sequence of primitive action names."""
    if isinstance(node, ActionNode):
        act = INVERSION_MAP.get(node.action, node.action) if _inverted else node.action
        return [act]
    if isinstance(node, InvertNode):
        return flatten_ast(node.child, _inverted=not _inverted, max_steps=max_steps)
    if isinstance(node, RepeatNode):
        sub = flatten_ast(node.child, _inverted=_inverted, max_steps=max_steps)
        if len(sub) * node.count > max_steps:
            raise ParseError(f"Expanded command exceeds maximum of {max_steps} steps")
        return sub * node.count
    if isinstance(node, SequenceNode):
        steps: list[str] = []
        for child in node.children:
            steps.extend(flatten_ast(child, _inverted=_inverted, max_steps=max_steps))
            if len(steps) > max_steps:
                raise ParseError(f"Expanded command exceeds maximum of {max_steps} steps")
        return steps
    raise ParseError(f"Unknown AST node: {node!r}")


def format_ast(node: ASTNode) -> str:
    """Render a compact human-readable AST string."""
    if isinstance(node, ActionNode):
        return f"action({node.action})"
    if isinstance(node, InvertNode):
        return f"invert({format_ast(node.child)})"
    if isinstance(node, RepeatNode):
        return f"repeat({node.count}, {format_ast(node.child)})"
    if isinstance(node, SequenceNode):
        inner = ", ".join(format_ast(c) for c in node.children)
        return f"seq({inner})"
    return str(node)
