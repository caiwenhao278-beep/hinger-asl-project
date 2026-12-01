# Group: C06 | Members: 100564529, 100564772, 100564578
"""Core Hinger gameplay loop supporting AI vs AI and Human vs AI (Task 3).

Allowed libraries: Python 3.12 standard library, matplotlib, and pygame.
"""

import json
import time

from a1_state import State
from a2_agent import Agent


def _player_label(agent, fallback_label):
    """Return display name for an Agent or human player."""
    return agent.name if agent is not None else fallback_label


def _prompt_human_move(state: State, player_name: str) -> str:
    """Read a move letter from stdin for a human player."""
    print(f"\nCurrent board:\n{state}")
    print(f"Valid moves: {' '.join(state.valid_moves())} (or 'Z' to end game)")
    return input(f"{player_name}, enter move ('A'-'Z'): ").strip().upper()


def _save_history(history_file: str, history: list, result):
    """Persist game move history and outcome to a JSON file."""
    payload = {"moves": history, "result": result}
    with open(history_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def play(
    state: State,
    agentA: Agent | None,
    agentB: Agent | None,
    modeA: str = "alphabeta",
    modeB: str = "alphabeta",
    turn_time_limit: float | None = None,
    history_file: str | None = None,
    human_input_fn=None,
    verbose: bool = True,
):
    """Simulate a complete Hinger game session between agentA and agentB.

    Returns:
        (winner_score, winner_name) if a player wins, or None if the game is a draw.
    """
    nameA = _player_label(agentA, "Human A")
    nameB = _player_label(agentB, "Human B")
    if nameA == nameB:
        nameA = f"{nameA} (A)"
        nameB = f"{nameB} (B)"

    scores = [100, 100]
    total_time = [0.0, 0.0]
    names = [nameA, nameB]
    agents = [agentA, agentB]
    modes = [modeA, modeB]
    history = []
    move_count = 0
    turn = 0  # 0 for agentA, 1 for agentB

    input_reader = human_input_fn if human_input_fn is not None else _prompt_human_move

    if verbose:
        print(f"Starting Hinger: {nameA} vs {nameB}")

    while not state.is_terminal():
        player_name = names[turn]
        opp = 1 - turn
        opp_name = names[opp]

        t0 = time.perf_counter()
        if agents[turn] is not None:
            move = agents[turn].next_move(state, mode=modes[turn])
        else:
            move = input_reader(state, player_name)
        elapsed = time.perf_counter() - t0
        total_time[turn] += elapsed

        if turn_time_limit is not None and elapsed > turn_time_limit:
            if verbose:
                print(f"{player_name} exceeded turn time limit ({elapsed:.2f}s > {turn_time_limit}s). {opp_name} wins!")
            result = (scores[opp], opp_name)
            if history_file:
                _save_history(history_file, history, {"winner": opp_name, "score": scores[opp], "reason": "timeout"})
            return result

        # 'Z' immediately declares end of game and forfeits for the player who played it
        if move == "Z":
            if verbose:
                print(f"{player_name} played 'Z' to end the game. {opp_name} wins!")
            result = (scores[opp], opp_name)
            if history_file:
                _save_history(history_file, history, {"winner": opp_name, "score": scores[opp], "reason": "forfeit_Z"})
            return result

        if not state.is_valid_move(move):
            if verbose:
                print(f"Illegal move {move!r} by {player_name}. {opp_name} wins!")
            result = (scores[opp], opp_name)
            if history_file:
                _save_history(history_file, history, {"winner": opp_name, "score": scores[opp], "reason": "illegal_move"})
            return result

        cost, bonus = state.move_score_delta(move)
        state.move(move)
        scores[turn] += bonus - cost
        move_count += 1

        history.append({
            "turn": move_count,
            "player": player_name,
            "move": move,
            "cost": cost,
            "bonus": bonus,
            "score": scores[turn],
            "elapsed_s": round(elapsed, 4),
        })

        if verbose:
            print(
                f"Move {move_count:2d}: {player_name} -> {move} "
                f"(cost={cost}, bonus={bonus}, score={scores[turn]}, time={elapsed:.3f}s)"
            )

        turn = opp

    if verbose:
        print(
            f"\nGame over in {move_count} moves | "
            f"{nameA}: {scores[0]} ({total_time[0]:.2f}s) | "
            f"{nameB}: {scores[1]} ({total_time[1]:.2f}s)"
        )

    if scores[0] > scores[1]:
        if verbose:
            print(f"Winner: {nameA} with score {scores[0]}!")
        result = (scores[0], nameA)
    elif scores[1] > scores[0]:
        if verbose:
            print(f"Winner: {nameB} with score {scores[1]}!")
        result = (scores[1], nameB)
    else:
        if verbose:
            print(f"Draw! Both players scored {scores[0]}.")
        result = None

    if history_file:
        _save_history(
            history_file,
            history,
            {"winner": result[1] if result else None, "score": result[0] if result else scores[0], "reason": "completed"},
        )
    return result


def launch_pygame_gui(initial_state: State, ai_agent: Agent | None = None, mode: str = "alphabeta"):
    """Optional Pygame GUI for visual Human vs AI (or Human vs Human) Hinger gameplay."""
    try:
        import pygame
    except ImportError as exc:
        raise RuntimeError("Pygame is not installed. Run `pip install pygame` to use the GUI.") from exc

    pygame.init()
    cell_size = 90
    margin = 20
    header_h = 80
    width = State.COLS * cell_size + margin * 2
    height = State.ROWS * cell_size + margin * 2 + header_h
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Hinger Game - Group C06")
    font = pygame.font.SysFont(None, 32)
    small_font = pygame.font.SysFont(None, 22)

    state = initial_state.clone()
    scores = [100, 100]
    turn = 0  # 0 = Human, 1 = AI (or Human B)
    running = True
    status_msg = "Human A's turn (click a cell or press Z)"

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_z and not state.is_terminal():
                status_msg = "Played Z - Opponent wins!"
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and not state.is_terminal():
                if turn == 0 or ai_agent is None:
                    mx, my = event.pos
                    col = (mx - margin) // cell_size
                    row = (my - margin - header_h) // cell_size
                    if 0 <= row < State.ROWS and 0 <= col < State.COLS:
                        letter = State.pos_to_letter(row, col)
                        if state.is_valid_move(letter):
                            cost, bonus = state.move_score_delta(letter)
                            state.move(letter)
                            scores[turn] += bonus - cost
                            turn = 1 - turn
                            status_msg = f"Played {letter} (+{bonus}-{cost}). Next turn."

        if running and turn == 1 and ai_agent is not None and not state.is_terminal():
            ai_move = ai_agent.next_move(state, mode=mode)
            if ai_move is not None:
                cost, bonus = state.move_score_delta(ai_move)
                state.move(ai_move)
                scores[1] += bonus - cost
                status_msg = f"AI played {ai_move} (+{bonus}-{cost}). Your turn."
            turn = 0

        screen.fill((245, 245, 245))
        score_text = font.render(f"P1: {scores[0]}   |   P2: {scores[1]}", True, (25, 25, 25))
        status_text = small_font.render(status_msg, True, (60, 60, 60))
        screen.blit(score_text, (margin, 15))
        screen.blit(status_text, (margin, 50))

        for r in range(State.ROWS):
            for c in range(State.COLS):
                rect = pygame.Rect(margin + c * cell_size, header_h + margin + r * cell_size, cell_size - 6, cell_size - 6)
                active = state.grid[r][c] > 0
                color = (66, 133, 244) if active else (210, 210, 210)
                pygame.draw.rect(screen, color, rect, border_radius=8)
                label = small_font.render(f"{State.pos_to_letter(r, c)} ({state.grid[r][c]})", True, (255, 255, 255) if active else (90, 90, 90))
                screen.blit(label, (rect.x + 12, rect.y + 32))

        pygame.display.flip()

    pygame.quit()


def tester():
    """Validate gameplay loop, scoring, win/draw detection, and illegal move handling."""
    # 1. AI vs AI on State s1
    s1 = State([
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ])
    agent_ab = Agent("AlphaBetaBot")
    agent_mm = Agent("MinimaxBot")
    result = play(s1.clone(), agent_ab, agent_mm, modeA="alphabeta", modeB="minimax", verbose=True)
    assert result is None or (isinstance(result, tuple) and len(result) == 2)

    # 2. Scripted Human vs AI including illegal move detection
    small_board = State([
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    # Human plays illegal move 'B' (empty cell) -> AI wins immediately
    res_illegal = play(
        small_board.clone(),
        None,
        agent_ab,
        human_input_fn=lambda st, name: "B",
        verbose=False,
    )
    assert res_illegal == (100, "AlphaBetaBot"), f"Expected AlphaBetaBot to win on illegal move, got {res_illegal}"

    # 3. Forfeit with 'Z' -> opponent wins immediately
    res_forfeit = play(
        small_board.clone(),
        None,
        agent_ab,
        human_input_fn=lambda st, name: "Z",
        verbose=False,
    )
    assert res_forfeit == (100, "AlphaBetaBot"), f"Expected AlphaBetaBot to win on 'Z', got {res_forfeit}"

    # 4. Draw detection on symmetric 2-cell isolated board (both moves cost 0, bonus 0 -> 100 vs 100)
    draw_board = State([
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1],
    ])
    res_draw = play(draw_board.clone(), agent_ab, agent_mm, verbose=False)
    assert res_draw is None, f"Expected None (draw), got {res_draw}"

    print("All a3_game.py tests passed!")


if __name__ == "__main__":
    tester()
