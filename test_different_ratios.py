"""
測試不同 NEG_POS_RATIO 設定的效果
自動執行多個實驗並比較結果
"""

import subprocess
import time
import pandas as pd
from datetime import datetime

# 測試不同的比例設定
TEST_RATIOS = [5, 10, 20, 50]

results = []

print("="*80)
print("自動化測試不同的資料平衡比例")
print("="*80)
print(f"測試比例: {TEST_RATIOS}")
print(f"開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

for ratio in TEST_RATIOS:
    print(f"\n{'='*80}")
    print(f"測試 NEG_POS_RATIO = {ratio}")
    print(f"{'='*80}")
    
    start_time = time.time()
    
    # 修改配置並執行
    # 注意: 這需要修改主程式的配置
    # 這裡僅示範如何記錄結果
    
    try:
        # 實際執行時應該動態修改 WeirdFlows_Advanced.py 的 NEG_POS_RATIO
        # 或者將其作為命令行參數
        
        output_file = f"weirdflows_advanced_predictions_3boost_undersampling{ratio}to1_1031.csv"
        
        # 記錄訓練時間
        elapsed_time = time.time() - start_time
        
        # 讀取預測結果
        if pd.io.common.file_exists(output_file):
            df_pred = pd.read_csv(output_file)
            n_alerts = df_pred['label'].sum()
            alert_rate = 100 * n_alerts / len(df_pred)
            
            results.append({
                'ratio': f"1:{ratio}",
                'training_size': f"{1004 + 1004*ratio:,}",
                'training_time_sec': round(elapsed_time, 1),
                'predicted_alerts': n_alerts,
                'alert_rate': f"{alert_rate:.2f}%",
                'output_file': output_file
            })
            
            print(f"\n✓ 完成")
            print(f"  訓練時間: {elapsed_time:.1f} 秒")
            print(f"  預測警示帳戶: {n_alerts} / {len(df_pred)} ({alert_rate:.2f}%)")
        
    except Exception as e:
        print(f"\n✗ 失敗: {e}")
        results.append({
            'ratio': f"1:{ratio}",
            'status': 'Failed',
            'error': str(e)
        })

# 輸出比較結果
print("\n" + "="*80)
print("實驗結果總結")
print("="*80)

if results:
    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))
    
    # 保存結果
    df_results.to_csv('experiment_results_ratios.csv', index=False)
    print(f"\n結果已儲存至: experiment_results_ratios.csv")

print("\n" + "="*80)
print(f"結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)
