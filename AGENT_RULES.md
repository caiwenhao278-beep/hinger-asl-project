# AGENT_RULES.md — 项目开发与合规规范

本项目为 UEA **Assignment 001: Hinger Game with Sign Language**（Python 3.12）。所有代码编写、修改与重构必须严格遵守以下规范：

## 1. 强制文件头注释规范（不遵守不予评分）
所有 `.py` 文件的第 1 行**必须**包含如下格式的注释头（正式提交前请替换为真实组名和学号）：

```python
# Group: C06 | Members: 100564529, 100564772, 100564578
```

## 2. Python 版本与严格库限制

| 模块文件 | 允许使用的库 | 严禁使用的库 |
| --- | --- | --- |
| `a1_state.py` | **仅限 Python 3.12 标准库** + `matplotlib` | `numpy`, `pandas`, `scikit-learn`, `pygame` 等一切其他第三方库 |
| `a2_agent.py` | **仅限 Python 3.12 标准库** + `matplotlib` | `numpy`, `pandas`, `scikit-learn`, `pygame` 等一切其他第三方库 |
| `a3_game.py` | **Python 3.12 标准库** + `matplotlib` + `pygame`（用于可选可视化） | `numpy`, `pandas`, `scikit-learn` 等 ML/科学计算库 |
| `knn.py` | **仅限 Python 3.12 标准内置库**（如 `math`, `collections`, `random`, `csv` 等） | **严禁使用任何第三方库**（包括 `numpy`, `pandas`, `scikit-learn`） |
| `extract_landmarks.py` / `data_preprocessing.py` / `training_and_optimisation.py` / `a3_advGame.py` | Python 3.12 标准库、`mediapipe`、`opencv-python`、`scikit-learn`、`pandas`、`numpy`、`matplotlib`、`seaborn`（以及课程讲义/Lab 使用过的库） | 未经课程允许或无法在实验室 PC 运行的冷门依赖 |

## 3. 核心接口与结构约束
- **Part 1**：
  - `a1_state.py`：必须包含 `State` 类（实例变量 `grid`；方法 `__init__`, `__str__`, `move`, `successors` [生成器], `numRegions`, `numHingers`）以及 `tester()`（仅在直接运行时执行，导入时不执行；需包含表示 Figure 1.1 State `s1` 的实例 `sa`）。
  - `a2_agent.py`：必须包含 `Agent` 类（实例变量 `name`, `modes` [至少含 `'minimax'`, `'alphabeta'`]；方法 `__init__`, `__str__`, `next_move(state, mode=...)`）以及 `tester()`。
  - `a3_game.py`：必须包含 `play(state, agentA, agentB)` 函数（支持 `Agent` 或 `None` 代表人类玩家；处理轮流走子、胜负平判断、非法走法判负）以及 `tester()`。
- **Part 2**：
  - 数据集必须为小组自采 ASL 右手静态手势图像（256x256，`{studentID}_{ASL-sign}_{example-number}.jpg`，按 A–Z 分文件夹），严禁使用外部数据集。
  - MediaPipe 提取 21 个手部关键点 `(x, y, z)` 共 63 维特征；未检测到手时 63 维全置为 `0` 并在清洗阶段作为噪声处理。
  - `knn.py` 的数据输入格式和评估指标输出必须与其他分类器保持一致，便于统一对比。
  - `a3_advGame.py` 必须将训练好的最佳模型常驻内存，实现 `get_move()` 方法（支持读取测试图片或摄像头帧），且预处理流水线必须与训练时完全一致。

## 4. 代码质量与文档要求
- 所有类与函数需提供清晰简洁的 docstring 和关键逻辑注释。
- 必须在 `README.md` 中说明项目架构、运行指令及**允许范围内的 AI 使用声明（AMBER 政策）**。
- 所有模块须在 **Python 3.12** 环境下验证通过，并确保可在学院实验室 PC（如 SCI 0.59）运行。
