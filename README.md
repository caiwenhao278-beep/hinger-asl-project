# Hinger Game with ASL Sign Language Interface — Group C06

UEA School of Computing Sciences — Assignment 001 (Python 3.12)
Group: **C06** | Members: **100564529, 100564772, 100564578**

## 1. 项目目录结构

- [AGENT_RULES.md](AGENT_RULES.md) — 开发规范与各模块库限制
- [requirements.txt](requirements.txt) — Part 2 及可视化第三方依赖
- **Part 1（Hinger 博弈与 AI）**
  - `a1_state.py` — `State` 棋盘状态、8 邻域连通区域 (`numRegions`) 与 Hinger 检测 (`numHingers`)
  - `a2_agent.py` — `Agent` 智能体（`minimax`、`alphabeta` 剪枝、`mcts`）
  - `a3_game.py` — `play(state, agentA, agentB)` 对局循环、超时/步数/历史记录与可选 Pygame GUI
- **Part 2（ASL 手语识别与 HCI 交互）**
  - `extract_landmarks.py` — 批量正方形裁剪缩放（256×256）+ MediaPipe 63 维关键点提取
  - `data_preprocessing.py` — 数据分析、噪声/重复/异常值清洗、手腕平移与尺度归一化、15 个几何距离特征构造
  - `knn.py` — **纯 Python 3.12 标准库**从零实现的 `KNNClassifier` 与评估指标函数
  - `training_and_optimisation.py` — k-NN / Decision Tree / Random Forest / SVM 对比、5-fold 交叉验证调参、测试集评估与出图
  - `a3_advGame.py` — 加载最佳模型并支持读取测试图或摄像头实时手势输入 (`get_move`)
- **目录**
  - `dataset/` — 存放按 `A`–`Z` 字母子文件夹分类的 `256x256` 照片
  - `data/` — `cw_data.csv` 与 `cw_data_processed.csv`
  - `models/` — 训练保存的 `.pkl` 模型与 `preprocessing_meta.json`
  - `outputs/` — EDA 图表、CV 调参曲线、模型对比图与混淆矩阵

## 2. 如何运行

### Part 1（无需第三方库，直接用 Python 3.12 运行）
```bash
python a1_state.py
python a2_agent.py
python a3_game.py
```

### Part 2（需先安装依赖并准备数据集）
1. 安装依赖（注：MediaPipe 建议使用支持 `mp.solutions.hands` 的版本，如 `mediapipe==0.10.21`）：
   ```bash
   pip install -r requirements.txt
   ```
2. 测试纯标准库手写 k-NN：
   ```bash
   python knn.py
   ```
3. 将采集的手势图片放到 `dataset/A/` ... `dataset/Z/`（或用 `extract_landmarks.batch_prepare_images` 批量裁剪缩放到 256×256）后，依次运行：
   ```bash
   python extract_landmarks.py
   python data_preprocessing.py
   python training_and_optimisation.py
   python a3_advGame.py
   ```

## 3. AI 使用声明（AMBER Policy）
- 本项目仅在编码学习与调试辅助中使用了生成式 AI 工具；所有代码逻辑已由小组成员理解并验证，第 12 周现场答辩不使用 AI 工具。
