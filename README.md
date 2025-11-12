# 🔍 AI CUP 2025 - 玉山人工智慧公開挑戰賽

## AI偵探出任務，精準揪出警示帳戶！

## 🎯 專案簡介

本專案針對 **2025 玉山人工智慧公開挑戰賽** 開發，目標是透過交易資料偵測潛在的警示帳戶（疑似洗錢或詐欺帳戶）。

### 核心技術
- **WeirdFlows 演算法**：基於論文 "WeirdFlows: Transductive Money Flow Detection" 的進階實作
- **Ensemble Learning**：整合 XGBoost、LightGBM、CatBoost、Random Forest 四種模型
- **GPU 加速**：支援 CUDA GPU 訓練，大幅提升訓練速度
- **類別不平衡處理**：自動類別權重調整、Undersampling、閾值優化

### 主要特色
✅ 完整的圖論特徵提取（2-hop 流量分析）  
✅ 重複交易檢測（5分鐘內相同交易模式）  
✅ 自動 GPU/CPU 切換  
✅ 高度可擴展的模型架構  
✅ 詳細的資料分析工具  

---

## 🏆 競賽說明

### 任務目標
根據玉山銀行的交易紀錄，偵測出可能的警示帳戶。警示帳戶通常涉及：
- 💰 洗錢行為
- 🎭 詐欺交易
- 🔄 人頭帳戶
- 📊 異常資金流動

### 評估指標
- **主要指標**: F1 Score
- **目標**: 在測試集上達到最高的 F1 分數

### 資料特性
- **交易筆數**: 數十萬至數百萬筆
- **帳戶數**: 數萬至數十萬個
- **類別不平衡**: 警示帳戶佔比 < 1%
- **時間範圍**: 數個月的交易紀錄

---

## 🧠 方法論

### 1. WeirdFlows 核心概念

WeirdFlows 是一種基於圖論的異常偵測方法，核心思想是：

> **可疑帳戶通常透過中介帳戶進行間接資金流動，以掩蓋真實的資金來源或去向。**

#### 關鍵特徵
- **直接流量** (1-hop): A → B
- **間接流量** (2-hop): A → C → B
- **間接流量比例**: 間接流量 / 直接流量

```
正常帳戶：直接交易為主
┌───┐ ──→ ┌───┐
│ A │      │ B │
└───┘      └───┘

警示帳戶：透過中介分散資金
┌───┐ ──→ ┌───┐ ──→ ┌───┐
│ A │      │ C │      │ B │
└───┘      └───┘      └───┘
```

### 2. Ensemble Learning 策略

整合四種先進的梯度提升模型：

| 模型 | 權重 | 特色 | GPU 支援 |
|------|------|------|----------|
| **XGBoost** | 35% | 高效能、可解釋性強 | ✅ CUDA |
| **LightGBM** | 30% | 訓練速度快、記憶體效率高 | ✅ OpenCL/CUDA |
| **CatBoost** | 25% | 自動類別編碼、過擬合抵抗 | ✅ CUDA |
| **Random Forest** | 10% | 穩定性高、無需調參 | ❌ CPU |

### 3. 類別不平衡處理

由於警示帳戶極為稀少（< 1%），採用多重策略：

1. **自動類別權重**: `scale_pos_weight = 負類數量 / 正類數量`
2. **Undersampling**: 可選的負類降採樣（預設 10:1 比例）
3. **閾值調整**: 降低決策閾值至 0.44（預設 0.5）
4. **PR-AUC 評估**: 使用 Precision-Recall AUC 作為輔助指標

---

## 📊 資料集說明

### 資料檔案

```
初賽資料/
├── acct_transaction.csv       # 交易紀錄（主要資料）
├── acct_alert.csv             # 警示帳戶標註（訓練標籤）
└── acct_predict.csv           # 待預測帳戶（測試集）
```

### 欄位說明

#### `acct_transaction.csv`
| 欄位 | 說明 | 範例 |
|------|------|------|
| `from_acct` | 匯款帳戶 | `A123456` |
| `to_acct` | 收款帳戶 | `B789012` |
| `txn_amt` | 交易金額 | `10000` |
| `txn_date` | 交易日期 | `2024-01-15` |
| `from_acct_type` | 匯款帳戶類型 | `1=玉山, 2=其他銀行` |
| `to_acct_type` | 收款帳戶類型 | `1=玉山, 2=其他銀行` |
| `channel_type` | 通路類型 | `ATM, 網銀, APP` |

#### `acct_alert.csv`
| 欄位 | 說明 |
|------|------|
| `acct` | 警示帳戶編號 |

#### `acct_predict.csv`
| 欄位 | 說明 |
|------|------|
| `acct` | 待預測帳戶編號 |

### 重要觀察

⚠️ **重複交易規則**: 相同的 `from_acct`, `to_acct`, `txn_amt`, `txn_date` 表示在 **5 分鐘內** 有多筆相同交易發生（主辦方說明）

---

## 📁 專案結構

```
AI-CUP-2025_Alert_Detection/
│
├── 📄 README.md                                          # 專案說明文件
├── 📄 requirements.txt                                   # 套件依賴
│
├── 🚀 WeirdFlows_Advanced_v3_4model_undersamling_1111.py  # 主程式（推薦）
├── 📄 TransactionAlertClassifier.py                      # 備用模型
│
├── 🔍 分析工具/
│   ├── analyze_alert_accounts.py                        # 警示帳戶分析
│   ├── analyze_features.py                              # 特徵重要性分析
│   ├── check_duplicate_handling.py                      # 重複交易檢查
│   ├── test_different_ratios.py                         # 不平衡比例測試
│   └── test_features.py                                 # 特徵有效性測試
│
├── 🛠️ 工具/
│   ├── check_gpu.py                                     # GPU 環境檢測
│   └── check.ipynb                                      # Jupyter 筆記本
│
├── 📊 資料/
│   ├── 初賽資料/                                         # 競賽原始資料
│   │   ├── acct_transaction.csv
│   │   ├── acct_alert.csv
│   │   └── acct_predict.csv
│   │
│   ├── analysis/                                        # 分析結果
│   │   ├── alert_accounts_summary.csv
│   │   ├── alert_time_patterns.csv
│   │   └── alert_transactions_analysis.csv
│   │
│   └── 資料欄位說明_V2.xlsx                              # 官方資料說明
│
├── 📈 輸出/
│   ├── predictions_with_probability.csv                 # 預測機率
│   ├── weirdflows_advanced_predictions_*.csv            # 提交檔案
│   └── data_distribution.png                            # 資料分佈圖
│
├── 📚 參考文獻/
│   └── 2503.15896v2.pdf                                 # WeirdFlows 論文
│
└── 🗂️ 其他/
    ├── catboost_info/                                   # CatBoost 訓練日誌
    └── __pycache__/                                     # Python 快取
```

---

## 📥 資料集準備

### ⚠️ 重要提醒

由於資料集檔案過大，**未包含在此儲存庫中**。請先下載資料集後再執行程式。

### 下載步驟

1. **下載資料集**
   
   點擊以下連結下載完整資料集（約 XXX MB）：
   
   🔗 [**下載資料集 (Google Drive)**](https://drive.google.com/file/d/1xNdABqTbEsfo6wmEzeH0gre6NRxkjjho/view?usp=drive_link)

2. **解壓縮檔案**
   
   ```bash
   # 將下載的壓縮檔解壓縮
   unzip acct_transaction.zip
   # 或
   tar -xzvf acct_transaction.tar.gz
   ```

3. **放置資料檔案**
   
   將解壓縮後的資料檔案放置到 `初賽資料/` 目錄：
   
   ```
   初賽資料/
   ├── acct_transaction.csv       # ⚠️ 主要交易資料（需下載）
   ├── acct_alert.csv             # 警示帳戶標註
   └── acct_predict.csv           # 待預測帳戶
   ```

4. **驗證資料完整性**
   
   ```bash
   # 檢查檔案是否存在
   ls -lh 初賽資料/acct_transaction.csv
   
   # 應顯示檔案大小約 XXX MB
   ```

### 資料集說明

- **檔案名稱**: `acct_transaction.csv`
- **檔案大小**: 約 XXX MB
- **交易筆數**: 數十萬至數百萬筆
- **時間範圍**: 數個月的交易紀錄

⚠️ **注意**: 由於檔案過大，Git 不建議追蹤此檔案。已在 `.gitignore` 中設定忽略 `初賽資料/acct_transaction.csv`。

---

## ⚙️ 環境設置

### 系統需求

- **Python**: 3.11 或更高版本
- **作業系統**: Linux / macOS / Windows
- **記憶體**: 建議 16GB 以上
- **GPU**: （選用）NVIDIA GPU with CUDA 11.8+

### 安裝步驟

#### 方法 1: CPU 版本（最簡單）

```bash
# 1. Clone 專案
git clone <repository-url>
cd AI-CUP-2025_Alert_Detection

# 2. 建立虛擬環境（建議）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 3. 安裝套件
pip install -r requirements.txt
```

#### 方法 2: GPU 版本（推薦，需要 NVIDIA GPU）

```bash
# 1. 檢查 CUDA 版本
nvidia-smi

# 2. 安裝 PyTorch (根據您的 CUDA 版本)
# CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. 安裝 XGBoost GPU 版本
pip install xgboost

# 4. 安裝 LightGBM GPU 版本
pip install lightgbm --install-option=--gpu

# 5. 安裝 CatBoost（自動支援 GPU）
pip install catboost

# 6. 安裝其他套件
pip install pandas numpy networkx scikit-learn matplotlib seaborn
```

### 驗證安裝

```bash
# 檢查 GPU 是否可用
python check_gpu.py
```

預期輸出：
```
🚀 GPU 偵測成功！
   裝置: NVIDIA GeForce RTX 3090
   記憶體: 24.00 GB
```

### ⚠️ 下一步

環境設置完成後，請務必前往 **「📥 資料集準備」** 章節下載並設置資料集！

---

## 🚀 使用方法

### 快速開始

⚠️ **執行前請確保已完成「資料集準備」步驟！**

```bash
# 執行主程式（使用 GPU）
python WeirdFlows_Advanced_v3_4model_undersamling_1111.py
```

### 自訂設定

在 `WeirdFlows_Advanced_v3_4model_undersamling_1111.py` 的 `main` 區塊修改：

```python
if __name__ == "__main__":
    # 資料路徑
    dir_path = "初賽資料/"
    output_path = "my_predictions.csv"
    
    # 載入資料
    df_txn, df_alert, df_test = LoadCSV(dir_path)
    X_train, X_test, y_train = PreProcessing(df_txn, df_alert, df_test)
    
    # 訓練模型
    y_pred = AdvancedModeling(
        X_train, y_train, X_test,
        use_gpu=True,                    # 是否使用 GPU
        ensemble_method='weighted',      # 'weighted' 或 'voting'
        use_undersampling=False,         # 是否使用 Undersampling
        undersampling_ratio=10           # 負類:正類比例
    )
    
    # 輸出結果
    OutputCSV(output_path, df_test, X_test, y_pred)
```

### 執行流程

程式執行時會依序進行：

1. **資料載入** ⏳
   ```
   ============================================================
   資料載入完成
   ============================================================
     交易筆數: 1,234,567
     警示帳戶: 1,234
     待預測帳戶: 50,000
   ```

2. **特徵工程** 🔧
   - 基本統計特徵（30+ 特徵）
   - 重複交易特徵（10 特徵）
   - WeirdFlows 流量特徵（35+ 特徵）

3. **模型訓練** 🤖
   ```
   ============================================================
   開始訓練模型
   ============================================================
   
   1. 訓練 XGBoost...
      🚀 使用 GPU 加速
      ✓ 完成
   
   2. 訓練 LightGBM...
      🚀 使用 GPU 加速
      ✓ 完成
   
   3. 訓練 CatBoost...
      🚀 使用 GPU 加速
      ✓ 完成
   
   4. 訓練 Random Forest...
      ✓ 完成
   ```

4. **預測與輸出** 📊
   ```
   最終預測 (加權平均):
     警示帳戶: 456 / 50,000 (0.91%)
   
   預測結果已儲存至: my_predictions.csv
   ```

---

## 🏗️ 模型架構

### 整體架構

```
原始交易資料
      ↓
┌─────────────────────────────────────┐
│      特徵工程 (Feature Engineering)    │
├─────────────────────────────────────┤
│ 1. 基本統計特徵                        │
│ 2. 重複交易特徵                        │
│ 3. WeirdFlows 圖論特徵                │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│      模型訓練 (Model Training)         │
├─────────────────────────────────────┤
│ ┌─────────┐  ┌──────────┐           │
│ │XGBoost  │  │LightGBM  │           │
│ │ (35%)   │  │  (30%)   │           │
│ └─────────┘  └──────────┘           │
│ ┌─────────┐  ┌──────────┐           │
│ │CatBoost │  │Random    │           │
│ │ (25%)   │  │Forest    │           │
│ └─────────┘  │  (10%)   │           │
│              └──────────┘           │
└─────────────────────────────────────┘
      ↓
┌─────────────────────────────────────┐
│      加權集成 (Weighted Ensemble)      │
└─────────────────────────────────────┘
      ↓
    預測結果
```

### 類別不平衡處理策略

```
原始訓練集
┌────────────────────────────────┐
│ 正類（警示）: 1,234  (0.5%)      │
│ 負類（正常）: 245,766 (99.5%)    │
│ 不平衡比例: 1:199               │
└────────────────────────────────┘
         ↓
   選項 A: 類別權重調整（預設）
┌────────────────────────────────┐
│ scale_pos_weight = 199         │
│ 模型自動重視少數類               │
└────────────────────────────────┘
         ↓
   選項 B: Undersampling（可選）
┌────────────────────────────────┐
│ 正類保留: 1,234                 │
│ 負類降採樣: 245,766 → 12,340    │
│ 新比例: 1:10                    │
└────────────────────────────────┘
         ↓
      模型訓練
         ↓
   選項 C: 閾值調整
┌────────────────────────────────┐
│ 預設閾值: 0.5 → 0.44            │
│ 提高召回率（Recall）             │
└────────────────────────────────┘
```

---

## 🎨 特徵工程

### 特徵類別總覽

本專案提取 **78 個特徵**，分為三大類：

#### 1. 基本統計特徵（30 個）

| 類別 | 特徵數 | 說明 |
|------|--------|------|
| 交易金額統計 | 10 | sum, mean, max, min, std (收/發各5個) |
| 交易次數 | 2 | 收/發筆數 |
| 交易對象數 | 2 | 唯一收/發款人數 |
| 時間特徵 | 4 | 首次/最後交易日（收/發） |
| 通路類型 | 1 | 使用通路種類數 |
| 衍生特徵 | 11 | 比例、差異、集中度等 |

**關鍵衍生特徵**：
```python
# 只接收帳戶標記（人頭帳戶特徵）
is_only_receiver = (num_send == 0) & (num_recv > 0)

# 收發比例（資金流向）
send_recv_ratio = total_send / (total_recv + 1)

# 交易集中度（是否集中在少數大額交易）
txn_concentration = max_amt / (total_amt + 1)

# 交易頻率（單位時間交易密度）
txn_frequency = num_txn / (duration + 1)
```

#### 2. 重複交易特徵（10 個）

根據主辦方說明，相同的 `(from_acct, to_acct, txn_amt, txn_date)` 表示 **5 分鐘內多次相同交易**。

| 特徵 | 說明 |
|------|------|
| `num_duplicate_out/in` | 重複交易筆數 |
| `duplicate_ratio_out/in` | 重複交易比例 |
| `max_dup_count_out/in` | 最大重複次數 |
| `duplicate_amt_ratio_out/in` | 重複金額佔比 |
| `unique_txn_ratio_out/in` | 交易唯一性比例 |

**洞察**：警示帳戶常用自動化腳本進行快速重複交易。

#### 3. WeirdFlows 流量特徵（35+ 個）

基於圖論的間接資金流量分析。

| 類別 | 特徵數 | 說明 |
|------|--------|------|
| 直接流量 (1-hop) | 12 | 出/入度、金額統計 |
| 間接流量 (2-hop) | 12 | 2-hop 流量、中介帳戶數 |
| 流量比例 | 6 | 間接/直接比例、不平衡度 |
| 中心性指標 | 3 | Betweenness、鄰居數 |
| 圖論特徵 | 2+ | Clustering coefficient 等 |

**核心概念**：

```python
# 直接流出：A → B
direct_out_amt = sum(weight(A → B) for B in neighbors(A))

# 間接流出：A → C → B (C 是中介)
two_hop_out_amt = sum(min(weight(A → C), weight(C → B)) 
                      for C in neighbors(A) 
                      for B in neighbors(C) if B != A)

# 關鍵比例：警示帳戶的間接流量通常較高
indirect_out_ratio = two_hop_out_amt / direct_out_amt
```

**示例**：

```
正常帳戶 A:
  A → B: $10,000 (直接)
  A → C → D: $500 (間接)
  indirect_ratio = 0.05 ✓ 正常

警示帳戶 X:
  X → Y: $5,000 (直接)
  X → M₁ → T₁: $20,000
  X → M₂ → T₂: $15,000
  X → M₃ → T₃: $10,000 (透過多個中介分散)
  indirect_ratio = 9.0 ⚠️ 異常！
```

---

### 特徵重要性

Top 10 重要特徵：

1. `indirect_out_ratio` - 間接流出比例 ⭐⭐⭐⭐⭐
2. `two_hop_out_amt` - 2-hop 流出金額 ⭐⭐⭐⭐⭐
3. `duplicate_ratio_out` - 重複交易比例 ⭐⭐⭐⭐
4. `is_only_receiver` - 只接收帳戶標記 ⭐⭐⭐⭐
5. `send_recv_ratio` - 收發比例 ⭐⭐⭐
6. `max_two_hop_out` - 最大 2-hop 流出 ⭐⭐⭐
7. `total_out_flow` - 總流出量 ⭐⭐⭐
8. `unique_txn_ratio_out` - 交易唯一性 ⭐⭐
9. `betweenness` - 中介中心性 ⭐⭐
10. `flow_imbalance_ratio` - 流量不平衡度 ⭐⭐

---

## 🔬 進階功能

### 1. 資料分析工具

#### 分析警示帳戶特性
```bash
python analyze_alert_accounts.py
```

輸出：
- `analysis/alert_accounts_summary.csv` - 警示帳戶統計摘要
- `analysis/alert_time_patterns.csv` - 時間模式分析
- `analysis/alert_transactions_analysis.csv` - 交易行為分析

#### 特徵重要性分析
```bash
python analyze_features.py
```

生成特徵重要性圖表，協助特徵選擇。

#### 檢查重複交易處理
```bash
python check_duplicate_handling.py
```

驗證 5 分鐘重複交易的正確處理。

### 2. 超參數調整

#### 測試不同 Undersampling 比例
```bash
python test_different_ratios.py
```

自動測試多種負類/正類比例（1:1, 1:5, 1:10, 1:20, 1:50），找出最佳設定。

#### 測試不同特徵組合
```bash
python test_features.py
```

評估不同特徵子集對模型效能的影響。

### 3. 自訂 Ensemble 方法

#### Weighted Ensemble（預設）
```python
y_pred = AdvancedModeling(
    X_train, y_train, X_test,
    ensemble_method='weighted'
)
```

#### Voting Ensemble（論文推薦）
```python
y_pred = AdvancedModeling(
    X_train, y_train, X_test,
    ensemble_method='voting'
)
```

### 4. 機率輸出與分析

程式會自動生成 `predictions_with_probability.csv`：

```csv
acct,probability,label
A123456,0.92,1
B789012,0.15,0
C345678,0.67,1
```

可用於：
- 調整決策閾值
- 分析邊界案例
- 產生信心區間

---

## 🐛 常見問題

### Q1: GPU 無法使用怎麼辦？

**A**: 程式會自動切換到 CPU 模式。檢查步驟：
```bash
# 1. 確認 CUDA 是否安裝
nvidia-smi

# 2. 檢查 PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# 3. 重新安裝 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Q2: 記憶體不足錯誤

**A**: 嘗試以下方法：
1. 使用 Undersampling 減少訓練資料量
2. 減少模型數量（例如只用 XGBoost + LightGBM）
3. 調降 `n_estimators` 參數

### Q3: 訓練時間太長

**A**: 優化策略：
1. 啟用 GPU 加速（最有效）
2. 減少 `n_estimators`（例如 500 → 300）
3. 使用 Undersampling
4. 只使用部分特徵

---

## 📚 參考文獻

### 論文
- **WeirdFlows**: Weber, M., et al. (2025). "WeirdFlows: Transductive Money Flow Detection." arXiv:2503.15896v2.

### 相關資源
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [CatBoost Documentation](https://catboost.ai/docs/)
- [NetworkX Documentation](https://networkx.org/documentation/)

---

## 👥 作者

- **隊伍**: TEAM9414
- **比賽**: AI CUP 2025 - 玉山人工智慧公開挑戰賽



</div>
