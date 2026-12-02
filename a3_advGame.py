# Group: C06 | Members: 100564529, 100564772, 100564578
"""Interactive Hinger game with real-time ASL hand-pose recognition (Task 8)."""

from pathlib import Path
import pickle
import tempfile

from a1_state import State
from a2_agent import Agent
from a3_game import play
from data_preprocessing import extract_engineered_features
from extract_landmarks import HandLandmarkExtractor, centre_crop_and_resize

_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def load_trained_model(model_path: str = "models/best_classifier.pkl"):
    """Load the best trained classifier into memory once before gameplay starts."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run training_and_optimisation.py first."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _predict_with_confidence(image_bgr, model, extractor: HandLandmarkExtractor):
    """Run MediaPipe + Task 6 preprocessing + model inference on a BGR frame."""
    cropped = centre_crop_and_resize(image_bgr, size=256)
    raw_63, pts_2d = extractor.extract_with_points_from_bgr(cropped)
    if all(v == 0.0 for v in raw_63):
        return None, 0.0, []

    features = extract_engineered_features(raw_63)
    pred = str(model.predict([features])[0]).strip().upper()
    conf = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([features])[0]
        conf = float(max(probs))
    return pred, conf, pts_2d


def _draw_board_panel(
    state: State,
    scores: list[int],
    detected_letter: str | None,
    last_ai_move: str | None,
    status_line: str,
    panel_w: int = 480,
    panel_h: int = 540,
):
    """Render the 5x5 Hinger board, scores, and move highlights onto an image panel."""
    import cv2
    import numpy as np

    panel = np.full((panel_h, panel_w, 3), (245, 246, 248), dtype=np.uint8)

    cv2.putText(panel, "HINGER GAME (ASL HCI - C06)", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 35, 45), 2)
    cv2.putText(
        panel,
        f"Human: {scores[0]}   |   AI (C06): {scores[1]}",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (40, 80, 160),
        2,
    )

    cell_size = 76
    gap = 8
    origin_x = (panel_w - (5 * cell_size + 4 * gap)) // 2
    origin_y = 92

    for r in range(State.ROWS):
        for c in range(State.COLS):
            letter = State.pos_to_letter(r, c)
            val = state.grid[r][c]
            x1 = origin_x + c * (cell_size + gap)
            y1 = origin_y + r * (cell_size + gap)
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            if val > 0:
                bg = (210, 125, 45) if letter != last_ai_move else (175, 95, 35)
                fg = (255, 255, 255)
            else:
                bg = (215, 218, 222) if letter != last_ai_move else (180, 185, 210)
                fg = (110, 115, 120)

            cv2.rectangle(panel, (x1, y1), (x2, y2), bg, -1)

            if detected_letter == letter:
                border_col = (40, 190, 60) if val > 0 else (30, 60, 230)
                cv2.rectangle(panel, (x1, y1), (x2, y2), border_col, 4)
            elif last_ai_move == letter:
                cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 165, 255), 3)

            cv2.putText(panel, letter, (x1 + 10, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, fg, 2)
            cv2.putText(panel, f"({val})", (x1 + 18, y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, fg, 1)

    footer_y = origin_y + 5 * (cell_size + gap) + 18
    cv2.putText(panel, status_line[:48], (20, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 40), 1)
    cv2.putText(
        panel,
        "Controls: ENTER/SPACE=Play  I=Image  Q/ESC=Quit",
        (20, panel_h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (90, 95, 105),
        1,
    )
    return panel


def _draw_webcam_panel(
    frame_bgr,
    pts_2d: list[tuple[float, float]],
    detected_letter: str | None,
    conf: float,
    state: State | None,
    panel_w: int = 480,
    panel_h: int = 540,
):
    """Render live webcam feed with square ROI box, 21 hand landmarks, and prediction."""
    import cv2
    import numpy as np

    panel = np.full((panel_h, panel_w, 3), (28, 30, 36), dtype=np.uint8)
    cam_size = 420
    margin_x = (panel_w - cam_size) // 2
    margin_y = 65

    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    square = frame_bgr[top : top + side, left : left + side]
    resized_cam = cv2.resize(square, (cam_size, cam_size), interpolation=cv2.INTER_AREA)

    if pts_2d:
        px_pts = [(int(x * cam_size), int(y * cam_size)) for x, y in pts_2d]
        for a, b in _HAND_CONNECTIONS:
            cv2.line(resized_cam, px_pts[a], px_pts[b], (0, 230, 180), 2)
        for px, py in px_pts:
            cv2.circle(resized_cam, (px, py), 4, (0, 120, 255), -1)

    panel[margin_y : margin_y + cam_size, margin_x : margin_x + cam_size] = resized_cam
    cv2.rectangle(panel, (margin_x, margin_y), (margin_x + cam_size, margin_y + cam_size), (120, 200, 255), 2)

    if detected_letter is None:
        banner = "Hand: Not detected (show right hand in box)"
        col = (180, 180, 180)
    elif detected_letter == "Z":
        banner = f"ASL: Z ({conf*100:.0f}%) - FORFEIT / END GAME"
        col = (60, 180, 255)
    elif state is not None and not state.is_valid_move(detected_letter):
        banner = f"ASL: {detected_letter} ({conf*100:.0f}%) - EMPTY CELL"
        col = (60, 90, 255)
    else:
        banner = f"ASL: {detected_letter} ({conf*100:.0f}%) - VALID MOVE"
        col = (80, 235, 110)

    cv2.putText(panel, banner, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    cv2.putText(
        panel,
        "Hold right hand steady, press ENTER/SPACE to confirm",
        (20, panel_h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 205, 215),
        1,
    )
    return panel


def get_move(
    model,
    extractor: HandLandmarkExtractor | None = None,
    mode: str = "webcam",
    image_path: str | None = None,
    state: State | None = None,
    scores: list[int] | None = None,
    last_ai_move: str | None = None,
    status_line: str = "Your turn: show ASL hand sign",
    input_fn=None,
    retry_on_failure: bool = True,
) -> str | None:
    """Recognise an ASL hand pose ('A'-'Z') from a stored image file or live webcam UI.

    In image mode, missing files, unreadable images, or images with no detected hand
    prompt the user to retry (when retry_on_failure=True) without losing the turn.
    Entering 'Z' explicitly returns 'Z' (forfeit).
    """
    import cv2
    import numpy as np

    reader = input_fn if input_fn is not None else input
    owns_extractor = extractor is None
    if owns_extractor:
        extractor = HandLandmarkExtractor(static_image_mode=True, min_detection_confidence=0.5)

    try:
        if mode == "prompt":
            choice = reader("Input '1' for webcam, 'Z' to forfeit, or enter image file path: ").strip()
            if choice.upper() == "Z":
                return "Z"
            if choice == "1":
                mode = "webcam"
            else:
                mode = "image"
                image_path = choice

        if mode == "image":
            current_path = image_path
            while True:
                if not current_path:
                    current_path = reader("Enter ASL test image path (or 'Z' to end game): ").strip()
                if current_path.upper() == "Z":
                    return "Z"

                path_obj = Path(current_path)
                if not path_obj.is_file():
                    print(f"Image file does not exist: {current_path}. Please retry.")
                    if not retry_on_failure:
                        return None
                    current_path = None
                    continue

                img = cv2.imread(str(path_obj))
                if img is None:
                    print(f"Could not read image file: {current_path}. Please retry.")
                    if not retry_on_failure:
                        return None
                    current_path = None
                    continue

                letter, conf, _ = _predict_with_confidence(img, model, extractor)
                if letter is None:
                    print(f"No hand detected in image: {current_path}. Please retry.")
                    if not retry_on_failure:
                        return None
                    current_path = None
                    continue

                print(f"Recognised ASL move from image: {letter} ({conf*100:.1f}%)")
                return letter

        if mode == "webcam":
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("Webcam could not be opened. Falling back to image file input.")
                return get_move(
                    model,
                    extractor=extractor,
                    mode="image",
                    state=state,
                    scores=scores,
                    last_ai_move=last_ai_move,
                    status_line=status_line,
                    input_fn=reader,
                    retry_on_failure=retry_on_failure,
                )

            win_name = "Hinger ASL Interactive Game (Group C06)"
            chosen_letter = None
            curr_scores = scores if scores is not None else [100, 100]
            curr_state = state if state is not None else State([[0] * 5 for _ in range(5)])

            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    letter, conf, pts_2d = _predict_with_confidence(frame, model, extractor)
                    left_panel = _draw_board_panel(
                        curr_state, curr_scores, letter, last_ai_move, status_line
                    )
                    right_panel = _draw_webcam_panel(frame, pts_2d, letter, conf, state)
                    combined = np.hstack([left_panel, right_panel])
                    cv2.imshow(win_name, combined)

                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        chosen_letter = "Z"
                        break

                    key = cv2.waitKey(1) & 0xFF
                    if key in (13, 32):  # ENTER or SPACE
                        if letter is not None:
                            chosen_letter = letter
                            break
                    elif key in (ord("i"), ord("I")):
                        cap.release()
                        cv2.destroyAllWindows()
                        return get_move(
                            model,
                            extractor=extractor,
                            mode="image",
                            state=state,
                            scores=scores,
                            last_ai_move=last_ai_move,
                            status_line=status_line,
                            input_fn=reader,
                            retry_on_failure=retry_on_failure,
                        )
                    elif key in (ord("z"), ord("Z"), 27, ord("q"), ord("Q")):
                        chosen_letter = "Z"
                        break
            finally:
                cap.release()
                cv2.destroyAllWindows()

            print(f"Confirmed ASL move: {chosen_letter}")
            return chosen_letter

        raise ValueError(f"Unsupported get_move mode: {mode!r}")
    finally:
        if owns_extractor:
            extractor.close()


def play_interactive(
    state: State,
    agentA: Agent | None,
    agentB: Agent | None,
    model_path: str = "models/best_classifier.pkl",
    capture_mode: str = "webcam",
    input_fn=None,
    show_final_window: bool = True,
):
    """Run interactive Hinger with ASL hand-pose recognition for human turns."""
    import cv2

    model = load_trained_model(model_path)

    if capture_mode != "webcam" or agentA is not None or agentB is None:
        with HandLandmarkExtractor(static_image_mode=True, min_detection_confidence=0.5) as extractor:
            def asl_human_input(curr_state: State, player_name: str) -> str:
                print(f"\nCurrent board:\n{curr_state}")
                print(f"Valid moves: {' '.join(curr_state.valid_moves())} (or 'Z' to end game)")
                letter = get_move(
                    model,
                    extractor=extractor,
                    mode=capture_mode,
                    state=curr_state,
                    status_line=f"{player_name}: show ASL move",
                    input_fn=input_fn,
                    retry_on_failure=True,
                )
                return letter if letter is not None else "INVALID"

            return play(state, agentA, agentB, human_input_fn=asl_human_input, verbose=True)

    ai_name = agentB.name
    scores = [100, 100]
    last_ai_move = None
    status_line = "Game started! Show ASL letter & press ENTER"
    turn = 0
    winner_result = None

    with HandLandmarkExtractor(static_image_mode=True, min_detection_confidence=0.5) as extractor:
        while not state.is_terminal():
            if turn == 0:
                move = get_move(
                    model,
                    extractor=extractor,
                    mode="webcam",
                    state=state,
                    scores=scores,
                    last_ai_move=last_ai_move,
                    status_line=status_line,
                    input_fn=input_fn,
                    retry_on_failure=True,
                )
                if move == "Z":
                    status_line = f"Human played 'Z'. {ai_name} wins!"
                    print(status_line)
                    winner_result = (scores[1], ai_name)
                    break
                if not state.is_valid_move(move):
                    status_line = f"Illegal move {move!r}! {ai_name} wins!"
                    print(status_line)
                    winner_result = (scores[1], ai_name)
                    break
                cost, bonus = state.move_score_delta(move)
                state.move(move)
                scores[0] += bonus - cost
                status_line = f"You: {move} (+{bonus}-{cost}={bonus-cost:+d}). AI thinking..."
                print(f"Human -> {move} (cost={cost}, bonus={bonus}, score={scores[0]})")
            else:
                ai_move = agentB.next_move(state, mode="alphabeta")
                if ai_move is None:
                    break
                cost, bonus = state.move_score_delta(ai_move)
                state.move(ai_move)
                scores[1] += bonus - cost
                last_ai_move = ai_move
                status_line = f"AI played {ai_move} (+{bonus}-{cost}). Your turn!"
                print(f"{ai_name} -> {ai_move} (cost={cost}, bonus={bonus}, score={scores[1]})")
            turn = 1 - turn

        if winner_result is None:
            if scores[0] > scores[1]:
                winner_result = (scores[0], "Human")
                status_line = f"You WIN! ({scores[0]} vs {scores[1]})"
            elif scores[1] > scores[0]:
                winner_result = (scores[1], ai_name)
                status_line = f"{ai_name} WINS! ({scores[1]} vs {scores[0]})"
            else:
                winner_result = None
                status_line = f"DRAW! ({scores[0]} vs {scores[1]})"

        print(f"\nFinal Result: {status_line}")
        if show_final_window:
            final_board = _draw_board_panel(state, scores, None, last_ai_move, status_line)
            cv2.imshow("Hinger Final Result (Press any key to close)", final_board)
            cv2.waitKey(4000)
            cv2.destroyAllWindows()

    return winner_result


def tester():
    """Validate image-mode get_move retries, valid moves, illegal moves, and 'Z' forfeit."""
    import cv2
    import numpy as np

    model = load_trained_model()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        corrupt_img = tmp / "corrupt.jpg"
        corrupt_img.write_text("not an image", encoding="utf-8")

        blank_img = tmp / "no_hand.jpg"
        cv2.imwrite(str(blank_img), np.full((256, 256, 3), 240, dtype=np.uint8))

        valid_m = "dataset/M/100564529_M_1.jpg"
        valid_a = "dataset/A/100564529_A_1.jpg"
        valid_z = "dataset/Z/100564529_Z_1.jpg"

        # 1. Non-existent path -> corrupt file -> no-hand image -> valid M image (all retries succeed)
        scripted_retry = iter(["does_not_exist.jpg", str(corrupt_img), str(blank_img), valid_m])
        move = get_move(
            model,
            mode="image",
            input_fn=lambda _: next(scripted_retry),
            retry_on_failure=True,
        )
        assert move == "M", f"Expected 'M' after retries, got {move}"

        # 2. Inside gameplay: retry bad inputs on turn 1, keep turn & scores, then play hinger 'M'
        hinger_board = State([
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        turn_inputs = iter(["missing_file.jpg", str(corrupt_img), str(blank_img), valid_m])

        def scripted_or_finish(_prompt):
            try:
                return next(turn_inputs)
            except StopIteration:
                return (
                    "dataset/N/100564529_N_1.jpg"
                    if hinger_board.is_valid_move("N")
                    else "dataset/L/100564529_L_1.jpg"
                )

        res_win = play_interactive(
            hinger_board,
            None,
            Agent("C06"),
            capture_mode="image",
            input_fn=scripted_or_finish,
            show_final_window=False,
        )
        assert res_win == (198, "Human A"), f"Expected Human A win with 198, got {res_win}"

        # 3. Recognised 'Z' image -> immediate forfeit (opponent wins)
        res_z_img = play_interactive(
            State([[1, 0, 0, 0, 0]] + [[0] * 5 for _ in range(4)]),
            None,
            Agent("C06"),
            capture_mode="image",
            input_fn=lambda _: valid_z,
            show_final_window=False,
        )
        assert res_z_img == (100, "C06"), f"Expected C06 win on ASL 'Z', got {res_z_img}"

        # 4. Explicit 'Z' typed at image prompt -> immediate forfeit (opponent wins)
        res_z_text = play_interactive(
            State([[1, 0, 0, 0, 0]] + [[0] * 5 for _ in range(4)]),
            None,
            Agent("C06"),
            capture_mode="image",
            input_fn=lambda _: "Z",
            show_final_window=False,
        )
        assert res_z_text == (100, "C06"), f"Expected C06 win on typed 'Z', got {res_z_text}"

        # 5. Confirmed illegal move (valid ASL 'A' image on empty cell 'A') -> opponent wins
        only_m_board = State([
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        res_illegal = play_interactive(
            only_m_board,
            None,
            Agent("C06"),
            capture_mode="image",
            input_fn=lambda _: valid_a,
            show_final_window=False,
        )
        assert res_illegal == (100, "C06"), f"Expected C06 win on illegal move 'A', got {res_illegal}"

    print("All a3_advGame.py image-mode tests passed! (Physical webcam hardware not tested here.)")


if __name__ == "__main__":
    s1 = State([
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ])
    play_interactive(s1, None, Agent("C06"))
