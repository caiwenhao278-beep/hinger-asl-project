# Group: C06 | Members: 100564529, 100564772, 100564578
"""Strategic AI Agent for playing the Hinger game (Task 2).

Allowed libraries: Python 3.12 standard library and matplotlib only.
Implements Minimax, Alpha-Beta pruning, and Monte Carlo Tree Search (MCTS).
"""

import math
import random
import time

from a1_state import State


class _MCTSNode:
    """Internal tree node used by Monte Carlo Tree Search."""

    __slots__ = ("state", "parent", "move", "children", "untried_moves", "visits", "total_value", "player_turn")

    def __init__(self, state, parent=None, move=None, player_turn=1):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = []
        self.untried_moves = state.valid_moves()
        self.visits = 0
        self.total_value = 0.0
        # +1 means root player's turn to move from this node, -1 means opponent's turn
        self.player_turn = player_turn


class Agent:
    """Automated Hinger player supporting minimax, alphabeta, and mcts modes."""

    def __init__(self, name="C06"):
        """Initialise the agent with a name and supported strategy modes."""
        self.name = str(name)
        self.modes = ["minimax", "alphabeta", "mcts"]

    def __str__(self):
        """Return a readable string representation of the Agent."""
        return f"Agent(name={self.name!r}, modes={self.modes})"

    def next_move(self, state: State, mode: str = "alphabeta"):
        """Return a legitimate move letter ('A'-'Y') or None if no moves exist."""
        valid_moves = state.valid_moves()
        if not valid_moves:
            return None

        if len(valid_moves) == 1:
            return valid_moves[0]

        if mode not in self.modes:
            raise ValueError(f"Unknown mode {mode!r}. Choose from {self.modes}.")

        if mode == "minimax":
            return self._choose_minimax(state, valid_moves)
        if mode == "alphabeta":
            return self._choose_alphabeta(state, valid_moves)
        return self._choose_mcts(state)

    @staticmethod
    def _ordered_moves(state: State, moves):
        """Order moves descending by immediate net score (bonus - cost) for better pruning."""
        scored = []
        for move in moves:
            cost, bonus = state.move_score_delta(move)
            scored.append((bonus - cost, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    @staticmethod
    def _heuristic_eval(state: State, maximizing_turn: bool) -> float:
        """Estimate remaining score differential from the root player's perspective."""
        if state.is_terminal():
            return 0.0

        deltas = []
        for move in state.valid_moves():
            cost, bonus = state.move_score_delta(move)
            deltas.append(bonus - cost)
        deltas.sort(reverse=True)

        # Alternating greedy approximation of remaining score differential
        estimate = 0.0
        for idx, val in enumerate(deltas[:6]):
            weight = 1.0 if idx % 2 == 0 else -1.0
            estimate += weight * val

        scaled = 0.7 * estimate
        return scaled if maximizing_turn else -scaled

    def _minimax(self, state: State, depth: int, maximizing: bool) -> float:
        """Depth-limited Minimax search over remaining score differential."""
        if state.is_terminal():
            return 0.0
        if depth == 0:
            return self._heuristic_eval(state, maximizing)

        moves = state.valid_moves()
        if maximizing:
            best_val = -math.inf
            for move in moves:
                cost, bonus = state.move_score_delta(move)
                next_state = state.clone()
                next_state.move(move)
                val = (bonus - cost) + self._minimax(next_state, depth - 1, False)
                if val > best_val:
                    best_val = val
            return best_val

        best_val = math.inf
        for move in moves:
            cost, bonus = state.move_score_delta(move)
            next_state = state.clone()
            next_state.move(move)
            val = -(bonus - cost) + self._minimax(next_state, depth - 1, True)
            if val < best_val:
                best_val = val
        return best_val

    def _choose_minimax(self, state: State, valid_moves, depth: int | None = None):
        """Select best move using depth-limited Minimax."""
        move, _ = self._evaluate_minimax_root(state, valid_moves, depth=depth)
        return move

    def _evaluate_minimax_root(self, state: State, valid_moves, depth: int | None = None):
        """Return (best_move, best_value) from Minimax root search."""
        n_moves = len(valid_moves)
        if depth is None:
            depth = n_moves if n_moves <= 6 else (3 if n_moves <= 12 else 2)

        best_move = valid_moves[0]
        best_val = -math.inf
        for move in valid_moves:
            cost, bonus = state.move_score_delta(move)
            next_state = state.clone()
            next_state.move(move)
            val = (bonus - cost) + self._minimax(next_state, depth - 1, False)
            if val > best_val:
                best_val = val
                best_move = move
        return best_move, best_val

    def _alphabeta(self, state: State, depth: int, alpha: float, beta: float, maximizing: bool) -> float:
        """Depth-limited Alpha-Beta pruning search with move ordering."""
        if state.is_terminal():
            return 0.0
        if depth == 0:
            return self._heuristic_eval(state, maximizing)

        ordered = self._ordered_moves(state, state.valid_moves())
        if maximizing:
            value = -math.inf
            for immediate, move in ordered:
                next_state = state.clone()
                next_state.move(move)
                # Shift alpha/beta by signed immediate score added after recursion
                child_val = self._alphabeta(
                    next_state, depth - 1, alpha - immediate, beta - immediate, False
                )
                candidate = immediate + child_val
                if candidate > value:
                    value = candidate
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            return value

        value = math.inf
        for immediate, move in ordered:
            signed_delta = -immediate
            next_state = state.clone()
            next_state.move(move)
            # Shift alpha/beta by signed_delta (-immediate -> alpha + immediate, beta + immediate)
            child_val = self._alphabeta(
                next_state, depth - 1, alpha - signed_delta, beta - signed_delta, True
            )
            candidate = signed_delta + child_val
            if candidate < value:
                value = candidate
            if value < beta:
                beta = value
            if alpha >= beta:
                break
        return value

    def _choose_alphabeta(self, state: State, valid_moves, depth: int | None = None):
        """Select best move using Alpha-Beta pruning."""
        move, _ = self._evaluate_alphabeta_root(state, valid_moves, depth=depth)
        return move

    def _evaluate_alphabeta_root(self, state: State, valid_moves, depth: int | None = None):
        """Return (best_move, best_value) from Alpha-Beta root search."""
        n_moves = len(valid_moves)
        if depth is None:
            depth = n_moves if n_moves <= 8 else (4 if n_moves <= 14 else 3)

        ordered = self._ordered_moves(state, valid_moves)
        best_move = ordered[0][1]
        best_val = -math.inf
        alpha = -math.inf
        beta = math.inf

        for immediate, move in ordered:
            next_state = state.clone()
            next_state.move(move)
            # Shift alpha/beta by signed immediate score added after recursion
            child_val = self._alphabeta(
                next_state, depth - 1, alpha - immediate, beta - immediate, False
            )
            val = immediate + child_val
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
        return best_move, best_val

    def _choose_mcts(self, state: State, simulations: int = 200, exploration: float = 1.414):
        """Select move via UCB1 Monte Carlo Tree Search with epsilon-greedy rollouts."""
        rng = random.Random(42)
        root = _MCTSNode(state.clone(), player_turn=1)

        for _ in range(simulations):
            node = root
            score_diff = 0.0  # Root player's score minus opponent's score along path

            # 1. Selection
            while not node.untried_moves and node.children:
                parent_log = math.log(node.visits)
                best_child = max(
                    node.children,
                    key=lambda ch: (
                        (ch.total_value / ch.visits if ch.visits > 0 else 0.0)
                        + exploration * math.sqrt(parent_log / ch.visits)
                    ),
                )
                cost, bonus = node.state.move_score_delta(best_child.move)
                score_diff += node.player_turn * (bonus - cost)
                node = best_child

            # 2. Expansion
            if node.untried_moves:
                idx = rng.randrange(len(node.untried_moves))
                move = node.untried_moves.pop(idx)
                cost, bonus = node.state.move_score_delta(move)
                score_diff += node.player_turn * (bonus - cost)

                next_state = node.state.clone()
                next_state.move(move)
                child = _MCTSNode(
                    next_state,
                    parent=node,
                    move=move,
                    player_turn=-node.player_turn,
                )
                node.children.append(child)
                node = child

            # 3. Rollout (epsilon-greedy heuristic rollout)
            rollout_state = node.state.clone()
            turn = node.player_turn
            while not rollout_state.is_terminal():
                moves = rollout_state.valid_moves()
                if rng.random() < 0.7:
                    chosen = max(
                        moves,
                        key=lambda m: (lambda cb: cb[1] - cb[0])(rollout_state.move_score_delta(m)),
                    )
                else:
                    chosen = rng.choice(moves)
                cost, bonus = rollout_state.move_score_delta(chosen)
                score_diff += turn * (bonus - cost)
                rollout_state.move(chosen)
                turn = -turn

            # Map score_diff smoothly into [0, 1] reward for root player
            reward = 0.5 + 0.5 * math.tanh(score_diff / 100.0)

            # 4. Backpropagation
            curr = node
            while curr is not None:
                curr.visits += 1
                # Child value is evaluated from parent's decision perspective
                if curr.parent is not None:
                    curr.total_value += reward if curr.parent.player_turn == 1 else (1.0 - reward)
                else:
                    curr.total_value += reward
                curr = curr.parent

        if not root.children:
            return root.state.valid_moves()[0]
        best_child = max(root.children, key=lambda ch: ch.visits)
        return best_child.move


def tester():
    """Demonstrate and validate Agent behaviour across game scenarios."""
    agent = Agent("C06")
    print(agent)

    # Scenario 1: Empty board should return None
    empty = State([[0] * 5 for _ in range(5)])
    for mode in agent.modes:
        assert agent.next_move(empty, mode=mode) is None

    # Scenario 2: State s2 from Figure 1.1 has a high-value hinger at 'M' (bonus 100, cost 3)
    s2 = State([
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0],
    ])
    for mode in agent.modes:
        t0 = time.perf_counter()
        move = agent.next_move(s2, mode=mode)
        dt = (time.perf_counter() - t0) * 1000
        assert s2.is_valid_move(move), f"Mode {mode} returned invalid move {move}"
        cost, bonus = s2.move_score_delta(move)
        print(f"s2 [{mode:9s}] -> move={move}, delta={bonus - cost:+d} ({dt:.2f} ms)")

    # Scenario 3: Clear winning hinger puzzle where 'M' gives +98 vs other non-hingers
    puzzle = State([
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0],
    ])
    for mode in ("minimax", "alphabeta"):
        best = agent.next_move(puzzle, mode=mode)
        assert best == "M", f"Expected hinger 'M' in {mode}, got {best}"

    # Verify default mode works without specifying mode
    default_move = agent.next_move(puzzle)
    assert default_move == "M"

    # Scenario 4: Regression test (G, H, I, L, Q, R, S active) at equal depth=4
    reg_grid = [[0] * 5 for _ in range(5)]
    for ch in "GHILQRS":
        r, c = State.letter_to_pos(ch)
        reg_grid[r][c] = 1
    reg_state = State(reg_grid)
    reg_moves = reg_state.valid_moves()
    mm_move, mm_val = agent._evaluate_minimax_root(reg_state, reg_moves, depth=4)
    ab_move, ab_val = agent._evaluate_alphabeta_root(reg_state, reg_moves, depth=4)
    assert mm_val == ab_val == 96.0, f"Depth-4 mismatch: minimax={mm_val}, alphabeta={ab_val}"
    assert mm_move in ("H", "L", "R") and ab_move in ("H", "L", "R")

    # Equal-depth consistency check on s2 (depth=4)
    s2_moves = s2.valid_moves()
    _, s2_mm_val = agent._evaluate_minimax_root(s2, s2_moves, depth=4)
    _, s2_ab_val = agent._evaluate_alphabeta_root(s2, s2_moves, depth=4)
    assert s2_mm_val == s2_ab_val, f"s2 depth-4 mismatch: minimax={s2_mm_val}, alphabeta={s2_ab_val}"
    print(f"Regression test (depth=4): Minimax={mm_val} ({mm_move}), AlphaBeta={ab_val} ({ab_move})")

    print("All a2_agent.py tests passed!")


if __name__ == "__main__":
    tester()
