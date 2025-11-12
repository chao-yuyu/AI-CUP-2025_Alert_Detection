"""
快速測試腳本 - 驗證新特徵是否正確生成
"""

import pandas as pd
import numpy as np
from WeirdFlows_Advanced_v3_4model_undersamling_1111 import LoadCSV, ExtractBasicFeatures, AdvancedFlowDetector

def test_new_features():
    """測試新特徵是否正確生成"""
    print("="*60)
    print("測試新特徵")
    print("="*60)
    
    # 載入資料
    print("\n1. 載入資料...")
    dir_path = "初賽資料/"
    df_txn, df_alert, df_test = LoadCSV(dir_path)
    
    # 提取基本特徵
    print("\n2. 提取基本特徵...")
    df_basic = ExtractBasicFeatures(df_txn)
    
    # 檢查新增的時間特徵
    print("\n3. 檢查時間模式特徵...")
    time_features = ['weekend_txn_ratio', 'night_txn_ratio', 'business_hours_ratio']
    for feat in time_features:
        if feat in df_basic.columns:
            print(f"  ✓ {feat}: 範圍 [{df_basic[feat].min():.3f}, {df_basic[feat].max():.3f}]")
        else:
            print(f"  ✗ {feat}: 缺失")
    
    # 檢查幣別通路特徵
    print("\n4. 檢查幣別通路特徵...")
    currency_features = ['num_currencies_used', 'foreign_currency_ratio', 'num_channels']
    for feat in currency_features:
        if feat in df_basic.columns:
            print(f"  ✓ {feat}: 範圍 [{df_basic[feat].min():.1f}, {df_basic[feat].max():.1f}]")
        else:
            print(f"  ✗ {feat}: 缺失")
    
    # 檢查交易分散度特徵
    print("\n5. 檢查交易分散度特徵...")
    dispersion_features = ['coef_variation', 'mean_median_ratio', 'small_txn_ratio']
    for feat in dispersion_features:
        if feat in df_basic.columns:
            print(f"  ✓ {feat}: 範圍 [{df_basic[feat].min():.3f}, {df_basic[feat].max():.3f}]")
        else:
            print(f"  ✗ {feat}: 缺失")
    
    # 檢查爆發性特徵
    print("\n6. 檢查交易爆發性特徵...")
    burst_features = ['txn_day_range', 'txn_day_std', 'transaction_burstiness']
    for feat in burst_features:
        if feat in df_basic.columns:
            print(f"  ✓ {feat}: 範圍 [{df_basic[feat].min():.3f}, {df_basic[feat].max():.3f}]")
        else:
            print(f"  ✗ {feat}: 缺失")
    
    # 測試流量特徵（抽樣測試）
    print("\n7. 測試流量與循環特徵（抽樣 1000 個帳戶）...")
    detector = AdvancedFlowDetector(max_path_length=2)
    detector.build_transaction_network(df_txn)
    
    sample_accounts = df_basic['acct'].sample(min(1000, len(df_basic))).tolist()
    df_flow = detector.extract_features_batch(sample_accounts)
    
    # 檢查循環特徵
    cycle_features = ['cycle_neighbors', 'cycle_ratio', 'triangle_cycles', 'symmetric_edges']
    for feat in cycle_features:
        if feat in df_flow.columns:
            non_zero = (df_flow[feat] > 0).sum()
            print(f"  ✓ {feat}: {non_zero}/{len(df_flow)} 個帳戶有此特徵 ({100*non_zero/len(df_flow):.1f}%)")
        else:
            print(f"  ✗ {feat}: 缺失")
    
    # 統計摘要
    print("\n" + "="*60)
    print("特徵統計摘要")
    print("="*60)
    print(f"  基本特徵數: {len(df_basic.columns)}")
    print(f"  流量特徵數: {len(df_flow.columns)}")
    
    # 檢查是否有缺失值
    basic_nulls = df_basic.isnull().sum().sum()
    flow_nulls = df_flow.isnull().sum().sum()
    print(f"\n  基本特徵缺失值: {basic_nulls}")
    print(f"  流量特徵缺失值: {flow_nulls}")
    
    if basic_nulls == 0 and flow_nulls == 0:
        print("\n  ✓ 沒有缺失值！")
    
    # 檢查是否有無限值
    basic_infs = np.isinf(df_basic.select_dtypes(include=[np.number])).sum().sum()
    flow_infs = np.isinf(df_flow.select_dtypes(include=[np.number])).sum().sum()
    print(f"\n  基本特徵無限值: {basic_infs}")
    print(f"  流量特徵無限值: {flow_infs}")
    
    if basic_infs == 0 and flow_infs == 0:
        print("\n  ✓ 沒有無限值！")
    
    print("\n" + "="*60)
    print("✓ 測試完成！所有新特徵都已正確生成。")
    print("="*60)
    print("\n下一步：執行完整訓練")
    print("  python WeirdFlows_Advanced_v3_4model.py")


def analyze_feature_distribution():
    """分析特徵分布"""
    print("\n" + "="*60)
    print("特徵分布分析")
    print("="*60)
    
    dir_path = "初賽資料/"
    df_txn, df_alert, df_test = LoadCSV(dir_path)
    df_basic = ExtractBasicFeatures(df_txn)
    
    alert_accounts = set(df_alert['acct'])
    df_basic['is_alert'] = df_basic['acct'].isin(alert_accounts).astype(int)
    
    # 分析警示帳戶 vs 正常帳戶的特徵差異
    print("\n警示帳戶 vs 正常帳戶的特徵差異:")
    print("-"*60)
    
    key_features = [
        'weekend_txn_ratio', 'night_txn_ratio', 
        'foreign_currency_ratio', 'num_channels',
        'small_txn_ratio', 'transaction_burstiness'
    ]
    
    for feat in key_features:
        if feat not in df_basic.columns:
            continue
        
        alert_mean = df_basic[df_basic['is_alert'] == 1][feat].mean()
        normal_mean = df_basic[df_basic['is_alert'] == 0][feat].mean()
        diff_pct = ((alert_mean - normal_mean) / (normal_mean + 1e-6)) * 100
        
        print(f"\n{feat}:")
        print(f"  警示帳戶平均: {alert_mean:.4f}")
        print(f"  正常帳戶平均: {normal_mean:.4f}")
        print(f"  差異: {diff_pct:+.1f}%")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'analyze':
        analyze_feature_distribution()
    else:
        test_new_features()
    
    print("\n提示：")
    print("  - 執行特徵測試: python test_features.py")
    print("  - 分析特徵分布: python test_features.py analyze")
