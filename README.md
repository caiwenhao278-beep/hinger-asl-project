# Hinger Game with ASL Sign Language Interface — Group C06

**Module:** CMP-5058A / CMP-6058A / CMP-7058A Artificial Intelligence (2026–2027)  
**Group:** C06  
**Members:** 100564529, 100564772, 100564578  
**Python Version:** Python 3.12

---

## 1. Architecture & File Structure

### Part 1 — Combinatorial Hinger Game & Search Agents
- **`a1_state.py`** *(Python 3.12 stdlib only)*  
  Implements the `State` class representing the 5×5 board (`grid`), borderless matrix display (`__str__`), move validation & execution (`move`), generator `successors()`, 8-connected region counting (`numRegions`), hinger detection (`numHingers`, `is_hinger`), and move score calculation (`move_score_delta`). Includes `tester()` with State `sa` (`s1` from Figure 1.1).
- **`a2_agent.py`** *(Python 3.12 stdlib only)*  
  Implements the `Agent` class (`name="C06"`, `modes=["minimax", "alphabeta", "mcts"]`) with depth-limited Minimax, move-ordered Alpha-Beta pruning (shifting `alpha` and `beta` bounds by the signed immediate move score before recursion; default best mode), and UCB1 Monte Carlo Tree Search (`mcts`), plus `tester()` with equal-depth Minimax vs Alpha-Beta regression verification.
- **`a3_game.py`** *(Python 3.12 stdlib + optional `pygame`)*  
  Implements `play(state, agentA, agentB)` for AI vs AI and Human vs AI sessions, turn alternation, score tracking (`100 + bonuses - costs`), `'Z'` end-game forfeit, illegal-move detection, optional turn time limit & JSON move history export, and an optional Pygame GUI (`launch_pygame_gui`).

### Part 2 — ASL Hand-Pose Recognition & HCI Integration
- **`extract_landmarks.py`**  
  Provides `256×256` square-crop preprocessing (`smart_hand_square_crop`) and MediaPipe 21-landmark 3D coordinate extraction (`HandLandmarkExtractor`, supporting both `mediapipe.solutions.hands` and `mediapipe.tasks.vision.HandLandmarker` via `models/hand_landmarker.task`). Outputs 65-column tabular CSV (`data/cw_data.csv`), encoding undetected hands as 63-zero noise vectors.
- **`data_preprocessing.py`**  
  Performs row-independent cleaning (zero-vector noise, missing values, exact duplicates) and extracts 78 position/scale-invariant features per sample (`extract_engineered_features`: wrist-centred translation normalisation, maximum-radius scale normalisation, and 15 geometric distance features) saved to `data/cw_data_processed.csv`. Splits 80/20 stratified first and estimates per-class outlier removal (`filter_training_outliers`), PCA axes, and Random Forest feature importance **strictly on the training split** (test samples are never filtered or used for parameter estimation).
- **`knn.py`** *(Python 3.12 standard built-in libraries ONLY)*  
  From-scratch `KNNClassifier` (`euclidean`, `manhattan`, `cosine`; `uniform`/`distance` weights) and pure-stdlib `compute_classification_metrics()` (Accuracy, Macro Sensitivity, Macro F1, Macro OvR ROC AUC).
- **`training_and_optimisation.py`**  
  1. Splits `data/cw_data_processed.csv` **first** into 80/20 stratified train (`624`) and held-out test (`156`) sets (`random_state=42`).  
  2. Runs 5-fold stratified CV on the training set with **fold-isolated** outlier filtering (per-fold training stats only; validation folds are never filtered).  
  3. Compares default baselines vs grid-searched hyperparameters and saves exact configuration index mappings (`outputs/cv_tuning_mappings.json`, `outputs/cv_tuning_table.csv`).  
  4. Selects the deployment model **strictly by training 5-fold CV Accuracy (`best_cv_acc`, tie-breaker `best_cv_f1`)**, retrains on the outlier-filtered training set (`617` rows), and reports unbiased performance on the untouched test set (`156` rows).  
  5. Separately runs **Leave-One-Student-Out (LOSO)** cross-subject evaluation (`outputs/loso_results.json`, `outputs/loso_comparison.png`).
- **`a3_advGame.py`**  
  Loads `models/best_classifier.pkl` into memory and provides `get_move()` for both stored test images (`mode="image"`) and live webcam streaming (`mode="webcam"`), applying the identical preprocessing pipeline (`extract_engineered_features`). In image mode, missing files, unreadable images, or images with no detected hand prompt the user to retry without losing the current turn or score; explicit `'Z'` input or confirmed illegal board moves end the game according to Hinger rules.

### Data, Models & Outputs
- `dataset/A/` – `dataset/Z/`: 780 collected right-hand `256×256` `.jpg` images (30 per letter, 260 per group member).
- `data/`: `cw_data.csv` (raw 63-landmark features, 780 rows) and `cw_data_processed.csv` (row-level 78 engineered features + `target` + `student_id`, 780 rows).
- `models/`: `hand_landmarker.task`, `best_classifier.pkl` (selected by 5-fold CV: tuned linear `SVC`), individual tuned `.pkl` models, and `preprocessing_meta.json`.
- `outputs/`: `class_distribution.png`, `pca_landmarks.png`, `feature_importance.png`, `cv_tuning_*.png`, `cv_tuning_mappings.json`, `cv_tuning_table.csv`, `model_comparison.png`, `confusion_matrix_best.png`, `model_comparison.json`, `loso_comparison.png`, and `loso_results.json`.

---

## 2. How to Run

### Setup (Part 2 & Optional Pygame GUI)
```bash
pip install -r requirements.txt
```
*(If using MediaPipe `>=1.x` Tasks API, ensure `models/hand_landmarker.task` is present in `models/`, or install `mediapipe==0.10.21`.)*

### Running Part 1 & Pure-Stdlib k-NN Tests
```bash
python a1_state.py
python a2_agent.py
python a3_game.py
python knn.py
```

### Running Part 2 Pipeline & Interactive ASL Game
```bash
python extract_landmarks.py
python data_preprocessing.py
python training_and_optimisation.py
python a3_advGame.py
```
To run automated image-mode tests for `a3_advGame.py` without webcam hardware:
```bash
python -c "import a3_advGame; a3_advGame.tester()"
```
In `a3_advGame.py` interactive mode:
- Hold your right hand in the square ROI box and press **`ENTER` / `SPACE`** to confirm the predicted ASL move.
- Press **`I`** to load a test image file from disk (invalid/missing/no-hand images prompt retry while preserving turn and scores).
- Press **`Z`**, **`Q`**, **`ESC`**, or close the window to end the game.

---

## 3. Summary of Classifier Results

### 3.1 Random Photo-Level Stratified Split (80/20: 624 Train → 617 After Train-Only Outlier Filter, 156 Untouched Test)
> **Evaluation Scope:** Splitting randomly across photos measures how well the classifiers generalise to **new photos taken by the same cohort of group members** (where photos from all 3 members appear in both training and test sets).

Pre-specified deployment selection metric: **5-Fold Training CV Accuracy (`best_cv_acc`)**, tie-breaker `best_cv_f1`.

| Classifier | Default 5-Fold CV | Best Tuned 5-Fold CV | Selected Deployment Hyperparameters | Held-Out Test Accuracy | Test Macro Sensitivity | Test Macro F1 | Test OvR ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **k-NN (from scratch)** | 95.67% | 99.04% | `k=1, metric='euclidean', weights='uniform'` | **99.36%** | **99.36%** | **99.35%** | 0.9967 |
| **Decision Tree** | 93.59% | 93.91% | `criterion='gini', max_depth=12, min_samples_split=10` | 94.87% | 94.87% | 94.66% | 0.9733 |
| **Random Forest** | 97.59% | 98.23% | `n_estimators=200, max_depth=None, min_samples_split=2` | 98.72% | 98.72% | 98.72% | **0.9998** |
| **SVM (RBF/Linear)** *(Selected)* | 80.77% | **99.20%** | `C=10.0, kernel='linear', gamma='scale'` | 98.72% | 98.72% | 98.71% | **0.9998** |

### 3.2 Leave-One-Student-Out (LOSO) Cross-Subject Evaluation (Reported Separately)
> **Evaluation Scope:** Holding out all 260 images of one student at a time and training only on the other two students (with train-only outlier filtering per fold) measures **cross-subject generalisation to an unseen signer**.

| Classifier | Mean LOSO Accuracy | Mean LOSO Macro F1 | `100564529` Held-Out | `100564578` Held-Out | `100564772` Held-Out |
| --- | --- | --- | --- | --- | --- |
| **k-NN (from scratch)** | 76.28% | 0.7288 | 76.92% | 79.23% | 72.69% |
| **Decision Tree** | 65.64% | 0.6034 | 57.31% | 68.08% | 71.54% |
| **Random Forest** | 76.41% | 0.7300 | 75.38% | 82.31% | 71.54% |
| **SVM (RBF/Linear)** | **80.38%** | **0.7704** | **82.69%** | **82.31%** | **76.15%** |

The linear `SVC` selected by 5-fold CV also achieves the strongest cross-subject generalisation (80.38% mean LOSO accuracy), confirming good resistance to overfitting individual hand geometry.

---

## 4. AI Use Declaration (AMBER Policy)

- **Antigravity** assisted with code changes and regression tests for Alpha-Beta pruning, the training and evaluation pipeline, and image-input retry handling.
- **OpenAI Codex (ChatGPT)** helped audit and prepare the combined dataset, run and reproduce landmark extraction, training and evaluation, review and test the code, and update this README.
- The group members will review this declaration and explain their work during the Week 12 oral presentation without using AI tools in the presentation.

### Contributions to date

We worked on the coursework together. Each member collected 260 ASL photos (10 per letter), contributing to the combined dataset of 780 images.

| Member | Confirmed contribution |
| --- | --- |
| caiwenhao (`100564529`) | Collected 260 ASL photos, brought together the three members' photos, and manually played the game using a physical webcam. |
| zhangyunyi (`100564772`) | Collected 260 ASL photos for the combined dataset. |
| qiyan (`100564578`) | Collected 260 ASL photos for the combined dataset. |

### Remaining tasks

| Lead | Task and expected handover |
| --- | --- |
| caiwenhao | Rehearse a complete webcam game using the final version and try an image outside the training dataset. Record what was tested and prepare the live demonstration. |
| zhangyunyi | Verify the Part 2 figures against the latest evaluation outputs. Prepare the methods and results slides. Explain how the models were selected and that the supplementary cross-student evaluation reused settings tuned on data from all three students. |
| qiyan | Prepare the Part 1 slides, covering the Hinger rules and the Minimax and Alpha-Beta comparison. Coordinate the submission checklist and assemble `C06_code.zip`, including the source, README and extracted features. Coordinate the A1 poster if the group's module requires it. |

All three members will review the slides, rehearse the presentation, check that this declaration reflects the work and tools actually used, and submit the required material through Blackboard.
