# Group: C06 | Members: 100564529, 100564772, 100564578
"""Hinger game board state representation and core rules (Task 1).

Allowed libraries: Python 3.12 standard library and matplotlib only.
"""

from collections import deque


class State:
    """Represents a 5x5 Hinger game board state."""

    ROWS = 5
    COLS = 5
    HINGE_BONUS = 100
    _NEIGHBOUR_OFFSETS = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    def __init__(self, grid):
        """Initialise the State with a 5x5 2D list of counter counts."""
        if not isinstance(grid, (list, tuple)) or len(grid) != self.ROWS:
            raise ValueError(f"grid must be a {self.ROWS}x{self.COLS} 2D list.")
        parsed_grid = []
        for row in grid:
            if not isinstance(row, (list, tuple)) or len(row) != self.COLS:
                raise ValueError(f"Each row in grid must have length {self.COLS}.")
            parsed_row = []
            for val in row:
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError("Cell counter counts must be non-negative integers.")
                parsed_row.append(val)
            parsed_grid.append(parsed_row)
        self.grid = parsed_grid

    def __str__(self):
        """Return a readable borderless matrix string representation of the board."""
        return "\n".join(" ".join(str(cell) for cell in row) for row in self.grid)

    @classmethod
    def letter_to_pos(cls, letter):
        """Convert move letter ('A'-'Y') to board coordinates (row, col), or None."""
        if not isinstance(letter, str) or len(letter) != 1:
            return None
        if not ("A" <= letter <= "Y"):
            return None
        idx = ord(letter) - ord("A")
        return divmod(idx, cls.COLS)

    @classmethod
    def pos_to_letter(cls, row, col):
        """Convert board coordinates (row, col) to move letter ('A'-'Y')."""
        if not (0 <= row < cls.ROWS and 0 <= col < cls.COLS):
            raise ValueError(f"Position ({row}, {col}) is out of board bounds.")
        return chr(ord("A") + row * cls.COLS + col)

    def clone(self):
        """Return an independent deep copy of the current State."""
        return State([row[:] for row in self.grid])

    def is_valid_move(self, letter):
        """Return True if letter encodes an active cell ('A'-'Y') on the board."""
        pos = self.letter_to_pos(letter)
        if pos is None:
            return False
        row, col = pos
        return self.grid[row][col] > 0

    def valid_moves(self):
        """Return a list of all legitimate move letters ('A'-'Y') in row-major order."""
        moves = []
        for r in range(self.ROWS):
            for c in range(self.COLS):
                if self.grid[r][c] > 0:
                    moves.append(self.pos_to_letter(r, c))
        return moves

    def is_terminal(self):
        """Return True when no counters remain on the board."""
        return all(cell == 0 for row in self.grid for cell in row)

    def _active_neighbours(self, row, col):
        """Return coordinates of all active cells adjacent (8-way) to (row, col)."""
        neighbours = []
        for dr, dc in self._NEIGHBOUR_OFFSETS:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.ROWS and 0 <= nc < self.COLS and self.grid[nr][nc] > 0:
                neighbours.append((nr, nc))
        return neighbours

    def move_cost(self, letter):
        """Return the move cost (number of adjacent active cells) for a valid move."""
        pos = self.letter_to_pos(letter)
        if pos is None or self.grid[pos[0]][pos[1]] <= 0:
            raise ValueError(f"Invalid move {letter!r} for cost calculation.")
        return len(self._active_neighbours(pos[0], pos[1]))

    def is_hinger(self, row, col):
        """Return True if (row, col) is a hinger cell in the current state."""
        # Removing a counter from a cell with >1 counters never empties it.
        if self.grid[row][col] != 1:
            return False

        neighbours = self._active_neighbours(row, col)
        # With 0 or 1 active neighbours, removing this cell cannot split a region.
        if len(neighbours) <= 1:
            return False

        # Removing (row, col) splits its region iff not all active neighbours
        # remain reachable from the first neighbour without passing through (row, col).
        target_set = set(neighbours)
        start = neighbours[0]
        visited = {start, (row, col)}
        queue = deque([start])
        reached = 1

        while queue:
            cr, cc = queue.popleft()
            for dr, dc in self._NEIGHBOUR_OFFSETS:
                nr, nc = cr + dr, cc + dc
                if (
                    0 <= nr < self.ROWS
                    and 0 <= nc < self.COLS
                    and self.grid[nr][nc] > 0
                    and (nr, nc) not in visited
                ):
                    visited.add((nr, nc))
                    if (nr, nc) in target_set:
                        reached += 1
                        if reached == len(target_set):
                            return False
                    queue.append((nr, nc))

        return True

    def move_score_delta(self, letter):
        """Return (cost, bonus) for playing letter in the current state."""
        pos = self.letter_to_pos(letter)
        if pos is None or self.grid[pos[0]][pos[1]] <= 0:
            raise ValueError(f"Invalid move {letter!r}.")
        row, col = pos
        cost = len(self._active_neighbours(row, col))
        bonus = self.HINGE_BONUS if self.is_hinger(row, col) else 0
        return cost, bonus

    def move(self, letter):
        """Perform a legitimate move ('A'-'Y') in place; return True if valid, else False."""
        if not self.is_valid_move(letter):
            return False
        row, col = self.letter_to_pos(letter)
        self.grid[row][col] -= 1
        return True

    def successors(self):
        """Yield all State objects reachable in one legitimate move."""
        for r in range(self.ROWS):
            for c in range(self.COLS):
                if self.grid[r][c] > 0:
                    next_state = self.clone()
                    next_state.grid[r][c] -= 1
                    yield next_state

    def successors_with_moves(self):
        """Yield (letter, next_state) pairs for all legitimate moves."""
        for r in range(self.ROWS):
            for c in range(self.COLS):
                if self.grid[r][c] > 0:
                    next_state = self.clone()
                    next_state.grid[r][c] -= 1
                    yield self.pos_to_letter(r, c), next_state

    def numRegions(self):
        """Calculate and return the number of active connected regions."""
        visited = [[False] * self.COLS for _ in range(self.ROWS)]
        regions = 0

        for r in range(self.ROWS):
            for c in range(self.COLS):
                if self.grid[r][c] > 0 and not visited[r][c]:
                    regions += 1
                    visited[r][c] = True
                    queue = deque([(r, c)])
                    while queue:
                        cr, cc = queue.popleft()
                        for dr, dc in self._NEIGHBOUR_OFFSETS:
                            nr, nc = cr + dr, cc + dc
                            if (
                                0 <= nr < self.ROWS
                                and 0 <= nc < self.COLS
                                and self.grid[nr][nc] > 0
                                and not visited[nr][nc]
                            ):
                                visited[nr][nc] = True
                                queue.append((nr, nc))
        return regions

    def numHingers(self):
        """Return the number of hinger cells in the current board state."""
        count = 0
        for r in range(self.ROWS):
            for c in range(self.COLS):
                if self.is_hinger(r, c):
                    count += 1
        return count


def tester():
    """Validate State implementation against Figure 1.1 and edge cases."""
    # Task 1.8a: State s1 from Figure 1.1
    s1_grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]
    sa = State(s1_grid)
    print("State sa (s1 from Figure 1.1):")
    print(sa)

    # Verify s1 -> s2 ('Y') -> s3 ('M') transitions, costs, bonuses, regions, hingers
    assert sa.numRegions() == 2, f"Expected 2 regions in s1, got {sa.numRegions()}"
    assert len(sa.valid_moves()) == 11, "s1 should have 11 active cells"
    assert sa.numHingers() == 2, f"Expected 2 hingers in s1 ((1,1) and (2,2)), got {sa.numHingers()}"

    # Alice moves 'Y' at (4, 4): cost 2, bonus 0
    y_cost, y_bonus = sa.move_score_delta("Y")
    assert (y_cost, y_bonus) == (2, 0), f"Expected (2, 0) for 'Y', got {(y_cost, y_bonus)}"
    assert sa.move("Y") is True
    assert sa.numRegions() == 2, f"Expected 2 regions in s2, got {sa.numRegions()}"
    assert sa.numHingers() == 2, f"Expected 2 hingers in s2, got {sa.numHingers()}"

    # Bob moves 'M' at (2, 2): cost 3, bonus 100
    m_cost, m_bonus = sa.move_score_delta("M")
    assert (m_cost, m_bonus) == (3, 100), f"Expected (3, 100) for 'M', got {(m_cost, m_bonus)}"
    assert sa.move("M") is True
    assert sa.numRegions() == 3, f"Expected 3 regions in s3, got {sa.numRegions()}"
    assert sa.numHingers() == 0, f"Expected 0 hingers in s3, got {sa.numHingers()}"

    # Verify successors() is a generator and preserves original state
    succs = list(sa.successors())
    assert len(succs) == 9, f"Expected 9 successors from s3, got {len(succs)}"
    assert sa.numRegions() == 3, "Generating successors must not mutate current state"

    # Verify invalid moves do not mutate state
    before = str(sa)
    assert sa.move("Y") is False, "Empty cell move must return False"
    assert sa.move("Z") is False, "'Z' is end-game action, not a board move"
    assert sa.move("a") is False, "Lowercase move must return False"
    assert sa.move("INVALID") is False, "Invalid string must return False"
    assert str(sa) == before, "Invalid move must not alter grid"

    # Verify empty board and multi-counter edge cases
    empty = State([[0] * 5 for _ in range(5)])
    assert empty.is_terminal() is True
    assert empty.numRegions() == 0
    assert empty.numHingers() == 0
    assert list(empty.successors()) == []

    # Bridge cell with 2 counters is NOT a hinger until reduced to 1 counter
    bridge = State([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [1, 2, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    assert bridge.numRegions() == 1
    assert bridge.numHingers() == 0, "Cell with 2 counters cannot be a hinger yet"
    assert bridge.move("L") is True  # (2, 1) becomes 1
    assert bridge.numHingers() == 1, "Cell (2, 1) with 1 counter is now a hinger"

    print("All a1_state.py tests passed!")


if __name__ == "__main__":
    tester()
