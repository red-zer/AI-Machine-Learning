"""Kropki (Dots) rules engine.

Other Python files should import this module and call ``make_move``.
Pygame is not required here.

A move places one dot on an empty intersection. If that dot closes a
chain of the current player's dots around at least one enemy dot, the
inside becomes a base. Chains connect dots one square apart, including
diagonals. The edge of the board is not a wall. Captured dots stay put.
"""

from __future__ import annotations

from typing import Any


Move = tuple[int, int]
ORTHO = ((-1, 0), (1, 0), (0, -1), (0, 1))


class DotsGame:
    """Grid of intersections. ``cols`` and ``rows`` count intersections."""

    def __init__(self, cols: int = 16, rows: int = 12, players: int = 2) -> None:
        if cols < 3 or rows < 3:
            raise ValueError("Need at least 3×3 intersections")
        if not 2 <= players <= 4:
            raise ValueError("Players must be between 2 and 4")
        self.cols = cols
        self.rows = rows
        self.players = players
        self.grid = [[0 for _ in range(cols)] for _ in range(rows)]
        self.frozen = [[False for _ in range(cols)] for _ in range(rows)]
        self.bases: list[dict[str, Any]] = []
        self.captured: dict[int, set[Move]] = {p: set() for p in range(1, players + 1)}
        self.current_player = 1
        self.game_over = False
        self.winner: int | str | None = None
        self.resigned: int | None = None
        self.last_move: Move | None = None
        self._legal: list[Move] | None = None

    def scores(self) -> dict[int, int]:
        """+1 per enemy dot inside your bases, −1 per own dot inside an enemy base."""
        totals = {p: 0 for p in range(1, self.players + 1)}
        for owner, dots in self.captured.items():
            totals[owner] += len(dots)
            for row, col in dots:
                totals[self.grid[row][col]] -= 1
        return totals

    def state(self) -> dict[str, Any]:
        """Plain snapshot. Mutating it does not change the board."""
        return {
            "cols": self.cols,
            "rows": self.rows,
            "players": self.players,
            "current_player": self.current_player,
            "grid": [row[:] for row in self.grid],
            "frozen": [row[:] for row in self.frozen],
            "scores": self.scores(),
            "legal_moves": self.legal_moves(),
            "bases": [
                {
                    "player": base["player"],
                    "cells": list(base["cells"]),
                    "edges": list(base["edges"]),
                }
                for base in self.bases
            ],
            "game_over": self.game_over,
            "winner": self.winner,
            "last_move": self.last_move,
        }

    def legal_moves(self) -> list[Move]:
        if self._legal is not None:
            return list(self._legal)
        if self.game_over:
            self._legal = []
            return []
        found: list[Move] = []
        player = self.current_player
        for row in range(self.rows):
            for col in range(self.cols):
                if self.grid[row][col] or self.frozen[row][col]:
                    continue
                if self._closes_empty_base(player, row, col):
                    continue
                found.append((row, col))
        self._legal = found
        return list(found)

    def make_move(self, move: Move | dict[str, Any] | list[Any]) -> dict[str, Any]:
        """Place a dot for the current player.

        ``move`` is ``(row, col)`` or ``{"r": row, "c": col}``.
        An illegal move does not change the board and does not pass the turn.
        """
        parsed = self._parse_move(move)
        if parsed is None:
            return self._result(ok=False, error="bad move format", new_bases=[])
        row, col = parsed
        if self.game_over:
            return self._result(ok=False, error="game is over", new_bases=[])
        if not self._in_bounds(row, col):
            return self._result(ok=False, error="move out of range", new_bases=[])
        if self.grid[row][col]:
            return self._result(ok=False, error="intersection taken", new_bases=[])
        if self.frozen[row][col]:
            return self._result(ok=False, error="inside a base", new_bases=[])

        player = self.current_player
        self.grid[row][col] = player
        created = self._detect_bases(player)
        if created is None:
            self.grid[row][col] = 0
            return self._result(ok=False, error="empty base", new_bases=[])

        self.last_move = (row, col)
        self._apply_bases(player, created)
        self.current_player = player % self.players + 1
        self._legal = None
        if not self.legal_moves():
            self.finish()
        result = self._result(ok=True, error=None, new_bases=created, player=player)
        return result

    def resign(self, player: int | None = None) -> dict[str, Any]:
        """That player concedes. The game ends immediately."""
        if self.game_over:
            return self._result(ok=False, error="game is over", new_bases=[])
        player = self.current_player if player is None else player
        if player not in range(1, self.players + 1):
            return self._result(ok=False, error="bad player", new_bases=[])
        self.resigned = player
        self.game_over = True
        others = [p for p in range(1, self.players + 1) if p != player]
        self.winner = self._best(others)
        self._legal = []
        return self._result(ok=True, error=None, new_bases=[], player=player)

    def finish(self) -> dict[str, Any]:
        """Both sides agree to stop and count, or the board has no legal move."""
        if self.game_over:
            return self._result(ok=False, error="game is over", new_bases=[])
        self.game_over = True
        self.winner = self._best(list(range(1, self.players + 1)))
        self._legal = []
        return self._result(ok=True, error=None, new_bases=[])

    def reset(self) -> None:
        fresh = DotsGame(self.cols, self.rows, self.players)
        self.__dict__.update(fresh.__dict__)

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "DotsGame":
        """Rebuild a playable copy of a game from a state() snapshot.

        Used by learners for lookahead so they never mutate the real game.
        """
        game = cls(state["cols"], state["rows"], state["players"])
        game.grid = [row[:] for row in state["grid"]]
        game.frozen = [row[:] for row in state["frozen"]]
        game.current_player = state["current_player"]
        game.game_over = state["game_over"]
        game.winner = state["winner"]
        game.last_move = tuple(state["last_move"]) if state["last_move"] else None
        game.bases = []
        game.captured = {p: set() for p in range(1, state["players"] + 1)}
        for base in state["bases"]:
            cells = {tuple(c) for c in base["cells"]}
            edges = [(tuple(a), tuple(b)) for a, b in base["edges"]]
            game.bases.append({"player": base["player"], "cells": cells, "edges": edges})
            for row, col in cells:
                owner = game.grid[row][col]
                if owner not in (0, base["player"]):
                    game.captured[base["player"]].add((row, col))
        game._legal = None
        return game

    def copy(self) -> "DotsGame":
        return DotsGame.from_state(self.state())

    def skip_turn(self) -> None:
        """Hand the turn over without placing a dot.

        The window uses this when an agent raises or returns an illegal move.
        """
        if not self.game_over:
            self.current_player = self.current_player % self.players + 1
            self._legal = None

    def _best(self, contenders: list[int]) -> int | str:
        totals = self.scores()
        best = max(totals[p] for p in contenders)
        winners = [p for p in contenders if totals[p] == best]
        return winners[0] if len(winners) == 1 else "draw"

    def _parse_move(self, move: Move | dict[str, Any] | list[Any]) -> Move | None:
        if isinstance(move, dict):
            row = move.get("r", move.get("row"))
            col = move.get("c", move.get("col"))
        elif isinstance(move, (tuple, list)) and len(move) == 2:
            row, col = move
        else:
            return None
        try:
            return (int(row), int(col))
        except (TypeError, ValueError):
            return None

    def _in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _in_opponent_base(self, row: int, col: int, player: int) -> bool:
        for base in self.bases:
            if base["player"] != player and (row, col) in base["cells"]:
                return True
        return False

    def _walls(self, player: int) -> set[Move]:
        walls: set[Move] = set()
        for row in range(self.rows):
            for col in range(self.cols):
                if self.grid[row][col] != player:
                    continue
                if self._in_opponent_base(row, col, player):
                    continue
                walls.add((row, col))
        return walls

    def _outside(self, walls: set[Move]) -> set[Move]:
        """Cells that can still walk to the paper's edge without crossing a wall.

        Walk is 4-connected. A diagonal link between two walls has no orthogonal
        gap, so it seals the corner. Border cells that are not walls touch the
        outside, so the edge of the sheet never counts as a side of a base.
        """
        seen: set[Move] = set()
        stack: list[Move] = []
        for row in range(self.rows):
            for col in range(self.cols):
                if row not in (0, self.rows - 1) and col not in (0, self.cols - 1):
                    continue
                if (row, col) not in walls:
                    stack.append((row, col))
        while stack:
            row, col = stack.pop()
            if (row, col) in seen or (row, col) in walls:
                continue
            if not self._in_bounds(row, col):
                continue
            seen.add((row, col))
            for dr, dc in ORTHO:
                nxt = (row + dr, col + dc)
                if self._in_bounds(*nxt) and nxt not in seen and nxt not in walls:
                    stack.append(nxt)
        return seen

    def _unreachable(self, player: int) -> tuple[set[Move], set[Move]]:
        walls = self._walls(player)
        outside = self._outside(walls)
        enclosed: set[Move] = set()
        for row in range(self.rows):
            for col in range(self.cols):
                cell = (row, col)
                if cell in walls or cell in outside:
                    continue
                enclosed.add(cell)
        return enclosed, walls

    def _components(self, cells: set[Move]) -> list[set[Move]]:
        remaining = set(cells)
        parts: list[set[Move]] = []
        while remaining:
            start = remaining.pop()
            part = {start}
            stack = [start]
            while stack:
                row, col = stack.pop()
                for dr, dc in ORTHO:
                    nxt = (row + dr, col + dc)
                    if nxt in remaining:
                        remaining.remove(nxt)
                        part.add(nxt)
                        stack.append(nxt)
            parts.append(part)
        return parts

    def _closes_empty_base(self, player: int, row: int, col: int) -> bool:
        self.grid[row][col] = player
        try:
            return self._detect_bases(player) is None
        finally:
            self.grid[row][col] = 0

    def _detect_bases(self, player: int) -> list[dict[str, Any]] | None:
        """Return new base payloads, [] if none, or None if this dot closes an empty base."""
        enclosed, walls = self._unreachable(player)
        created: list[dict[str, Any]] = []
        for component in self._components(enclosed):
            fresh = {cell for cell in component if not self.frozen[cell[0]][cell[1]]}
            if not fresh:
                continue
            if not any(self.grid[r][c] not in (0, player) for r, c in fresh):
                return None
            created.append(self._describe_base(player, component, walls))
        return created

    def _describe_base(self, player: int, cells: set[Move], walls: set[Move]) -> dict[str, Any]:
        boundary = [
            dot
            for dot in walls
            if any(max(abs(dot[0] - r), abs(dot[1] - c)) == 1 for r, c in cells)
        ]
        return {
            "player": player,
            "cells": set(cells),
            "edges": _boundary_edges(boundary),
        }

    def _apply_bases(self, player: int, created: list[dict[str, Any]]) -> None:
        for base in created:
            for row, col in base["cells"]:
                self.frozen[row][col] = True
                owner = self.grid[row][col]
                if owner not in (0, player):
                    self.captured[player].add((row, col))
            self.bases.append(base)

    def _result(
        self,
        ok: bool,
        error: str | None,
        new_bases: list[dict[str, Any]],
        player: int | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "error": error,
            "player": player,
            "move": self.last_move if ok else None,
            "bases": [
                {
                    "player": base["player"],
                    "cells": list(base["cells"]),
                    "edges": list(base["edges"]),
                }
                for base in new_bases
            ],
            "captured": [
                (r, c)
                for base in new_bases
                for r, c in base["cells"]
                if self.grid[r][c] not in (0, base["player"])
            ],
            "scores": self.scores(),
            "next_player": self.current_player,
            "game_over": self.game_over,
            "winner": self.winner,
            "state": self.state(),
        }


def simulate_move(state: dict[str, Any], move: Move) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply `move` to a copy of `state` and return (new_state, make_move_result)."""
    game = DotsGame.from_state(state)
    result = game.make_move(move)
    return game.state(), result


def _boundary_edges(dots: list[Move]) -> list[tuple[Move, Move]]:
    """Lines between chain dots one square apart. Skip a diagonal shortcut across a filled corner."""
    points = set(dots)
    edges: list[tuple[Move, Move]] = []
    for row, col in dots:
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            other = (row + dr, col + dc)
            if other not in points:
                continue
            if abs(dr) == 1 and abs(dc) == 1:
                corner_a = (row, col + dc)
                corner_b = (row + dr, col)
                if corner_a in points and corner_b in points:
                    continue
            edges.append(((row, col), other))
    return edges
