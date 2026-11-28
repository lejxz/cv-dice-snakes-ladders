"""Minimal Snakes and Ladders game engine (~140 lines)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

LADDERS: Dict[int, int] = {
    4: 14,
    9: 31,
    20: 38,
    28: 84,
    40: 59,
    51: 67,
    63: 81,
    71: 91,
}

SNAKES: Dict[int, int] = {
    17: 7,
    54: 34,
    62: 19,
    64: 60,
    87: 24,
    93: 73,
    95: 75,
    99: 78,
}


def square_to_grid(square: int) -> Tuple[int, int]:
    """Map board square (1..100) to (row, col) in 0..9 top-to-bottom serpentine order."""
    if not (1 <= square <= 100):
        raise ValueError(f"Square must be in 1..100, got {square}")
    idx = square - 1
    row_from_bottom = idx // 10
    offset = idx % 10
    col = offset if row_from_bottom % 2 == 0 else (9 - offset)
    row = 9 - row_from_bottom
    return row, col


@dataclass
class MoveEvent:
    """Record of a single turn's dice roll and token movement."""

    player_idx: int
    roll: int
    start_pos: int
    landed_pos: int
    end_pos: int
    event: str  # "normal" | "ladder" | "snake" | "bounce" | "win"
    bonus_turn: bool
    source: str = "vision"


@dataclass
class _Snapshot:
    positions: List[int]
    current_player: int
    winner: Optional[int]


class SnakesAndLaddersGame:
    """10x10 Snakes and Ladders rules with bonus roll on 6, exact-100 bounce, and undo."""

    def __init__(self, num_players: int = 2) -> None:
        if not (1 <= num_players <= 4):
            raise ValueError(f"num_players must be in 1..4, got {num_players}")
        self.num_players = num_players
        self.positions: List[int] = [1] * num_players
        self.current_player: int = 0
        self.winner: Optional[int] = None
        self.history: List[MoveEvent] = []
        self._snapshots: List[_Snapshot] = []

    def reset(self) -> None:
        """Reset all players to square 1 and clear history."""
        self.positions = [1] * self.num_players
        self.current_player = 0
        self.winner = None
        self.history.clear()
        self._snapshots.clear()

    def roll(self, value: int, source: str = "vision") -> MoveEvent:
        """Apply a dice roll (1..6) for the current player and return the MoveEvent."""
        if not (1 <= value <= 6):
            raise ValueError(f"Dice value must be in 1..6, got {value}")
        if self.winner is not None:
            raise RuntimeError(f"Game already won by Player {self.winner + 1}")

        self._snapshots.append(
            _Snapshot(list(self.positions), self.current_player, self.winner)
        )

        p = self.current_player
        start_pos = self.positions[p]
        raw_pos = start_pos + value
        event = "normal"

        if raw_pos > 100:
            landed_pos = 200 - raw_pos
            event = "bounce"
        else:
            landed_pos = raw_pos

        if landed_pos in LADDERS:
            end_pos = LADDERS[landed_pos]
            event = "ladder"
        elif landed_pos in SNAKES:
            end_pos = SNAKES[landed_pos]
            event = "snake"
        else:
            end_pos = landed_pos

        self.positions[p] = end_pos
        if end_pos == 100:
            self.winner = p
            event = "win"

        bonus_turn = (value == 6) and (self.winner is None)
        if not bonus_turn and self.winner is None:
            self.current_player = (self.current_player + 1) % self.num_players

        move = MoveEvent(
            player_idx=p,
            roll=value,
            start_pos=start_pos,
            landed_pos=landed_pos,
            end_pos=end_pos,
            event=event,
            bonus_turn=bonus_turn,
            source=source,
        )
        self.history.append(move)
        return move

    def undo(self) -> Optional[MoveEvent]:
        """Undo the most recent move and restore the previous game state."""
        if not self.history or not self._snapshots:
            return None
        snap = self._snapshots.pop()
        self.positions = snap.positions
        self.current_player = snap.current_player
        self.winner = snap.winner
        return self.history.pop()
