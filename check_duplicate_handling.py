"""
檢查程式碼如何處理重複交易
根據主辦方說明：相同欄位的交易代表在5分鐘內有多筆相同金額的轉帳
"""

import pandas as pd
import numpy as np

print("="*80)
print("檢查重複交易處理方式")
print("="*80)

# 模擬資料：包含重複交易
test_data = pd.DataFrame({
    'from_acct': ['A', 'A', 'A', 'B', 'B'],
    'to_acct': ['B', 'B', 'C', 'C', 'C'],
    'txn_amt': [1000, 1000, 500, 2000, 2000],
    'txn_date': ['2024-01-01', '2024-01-01', '2024-01-02', '2024-01-01', '2024-01-01'],
    'txn_time': ['10:00', '10:00', '11:00', '10:00', '10:05'],
    'channel_type': [1, 1, 1, 2, 2]
})

print("\n📊 測試資料:")
print(test_data)
print(f"\n總筆數: {len(test_data)}")

# ===== 方法 1: 目前程式碼的做法 (基本特徵) =====
print("\n" + "="*80)
print("方法 1: 目前程式碼 - ExtractBasicFeatures 的處理方式")
print("="*80)

# 發送交易統計 (目前的做法)
out_agg = test_data.groupby('from_acct').agg({
    'txn_amt': ['sum', 'count', 'mean', 'max', 'min'],
    'to_acct': 'nunique'
})
out_agg.columns = ['_'.join(col).strip() for col in out_agg.columns.values]

print("\n發送交易聚合結果:")
print(out_agg)

print("\n🔍 分析:")
print("  - 帳戶 A → B 有兩筆 1000 元（完全相同）")
print("  - txn_amt sum: 會計算 1000 + 1000 = 2000 ✓ (正確，兩筆交易)")
print("  - txn_amt count: 會計算為 3 筆 ✓ (A 總共有 3 筆發送)")
print("  - to_acct nunique: 會計算為 2 個 ✓ (B 和 C)")

# ===== 方法 2: 目前程式碼的做法 (網路特徵) =====
print("\n" + "="*80)
print("方法 2: 目前程式碼 - build_transaction_network 的處理方式")
print("="*80)

# 網路邊的聚合 (目前的做法)
edge_weights = test_data.groupby(['from_acct', 'to_acct'])['txn_amt'].agg([
    'sum', 'count', 'mean', 'max', 'min'
])

print("\n網路邊權重聚合結果:")
print(edge_weights)

print("\n🔍 分析:")
print("  - A → B 邊:")
print("    • sum: 2000 (1000+1000) ✓ 兩筆交易都被計算")
print("    • count: 2 ✓ 識別出有兩筆交易")
print("  - B → C 邊:")
print("    • sum: 4000 (2000+2000) ✓ 兩筆交易都被計算")
print("    • count: 2 ✓ 識別出有兩筆交易")

# ===== 驗證：如果不聚合會怎樣 =====
print("\n" + "="*80)
print("⚠️  如果不處理重複會發生什麼？")
print("="*80)

# 假設錯誤地去重
wrong_dedup = test_data.drop_duplicates(subset=['from_acct', 'to_acct', 'txn_amt'])
print(f"\n錯誤做法 - 去除重複後的資料:")
print(wrong_dedup)
print(f"筆數: {len(test_data)} → {len(wrong_dedup)} (損失了 {len(test_data) - len(wrong_dedup)} 筆)")

wrong_agg = wrong_dedup.groupby(['from_acct', 'to_acct'])['txn_amt'].agg(['sum', 'count'])
print("\n錯誤聚合結果:")
print(wrong_agg)
print("\n❌ A → B 的 sum 變成 1000 (錯誤！應該是 2000)")
print("❌ B → C 的 sum 變成 2000 (錯誤！應該是 4000)")

# ===== 結論 =====
print("\n" + "="*80)
print("✅ 結論")
print("="*80)
print("""
1. 目前程式碼的處理方式：
   ✓ groupby(['from_acct', 'to_acct']).agg() 會保留所有交易
   ✓ sum 會累加所有相同來源-目的地的交易金額
   ✓ count 會計算交易筆數（包括重複的）
   
2. 這是正確的做法！因為：
   - 同一時間區間內的多筆相同交易，代表「真的有多筆交易發生」
   - 應該累計金額：2筆1000元 = 2000元總流量
   - 應該計數：count=2 代表交易頻率
   
3. 對特徵的影響：
   ✓ total_send/total_recv: 正確累加所有交易金額
   ✓ num_send/num_recv: 正確計算交易次數
   ✓ avg_send/avg_recv: 會因為多筆交易而更準確
   ✓ 網路流量特徵: 正確反映總流量和交易頻率
   
4. 不需要修改程式碼！
   目前的 groupby + agg 操作已經正確處理了重複交易。
""")

# ===== 實際數據驗證 =====
print("\n" + "="*80)
print("📊 建議：用實際資料驗證")
print("="*80)
print("""
可以執行以下程式碼來檢查實際資料中的重複情況：

import pandas as pd
df_txn = pd.read_csv('初賽資料/acct_transaction.csv')

# 檢查完全重複的交易
duplicates = df_txn[df_txn.duplicated(keep=False)]
print(f"重複交易筆數: {len(duplicates):,} / {len(df_txn):,}")

# 檢查最常見的重複模式
dup_groups = df_txn.groupby(['from_acct', 'to_acct', 'txn_amt', 'txn_date']).size()
top_dups = dup_groups[dup_groups > 1].sort_values(ascending=False).head(10)
print("\\n最常見的重複交易模式:")
print(top_dups)
""")
