"""
特徵重要性分析工具
用於分析哪些特徵對預測警示帳戶最有幫助
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analyze_feature_importance(model_dict, feature_names, output_dir='analysis'):
    """
    分析並視覺化特徵重要性
    
    Args:
        model_dict: 字典 {model_name: model_object}
        feature_names: 特徵名稱列表
        output_dir: 輸出目錄
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    print("\n" + "="*60)
    print("特徵重要性分析")
    print("="*60)
    
    all_importances = {}
    
    # 1. 提取每個模型的特徵重要性
    for model_name, model in model_dict.items():
        print(f"\n分析 {model_name}...")
        
        if hasattr(model, 'feature_importances_'):
            # Scikit-learn 風格 (RandomForest, etc.)
            importances = model.feature_importances_
        elif hasattr(model, 'get_booster'):
            # XGBoost
            try:
                importance_dict = model.get_booster().get_score(importance_type='weight')
                # 映射回特徵名稱
                importances = np.zeros(len(feature_names))
                for idx, fname in enumerate(feature_names):
                    key = f'f{idx}'
                    if key in importance_dict:
                        importances[idx] = importance_dict[key]
            except Exception as e:
                print(f"  警告: 無法提取 XGBoost 特徵重要性 - {e}")
                continue
        elif hasattr(model, 'get_feature_importance'):
            # CatBoost
            try:
                importances = model.get_feature_importance()
            except Exception as e:
                print(f"  警告: 無法提取 CatBoost 特徵重要性 - {e}")
                continue
        elif hasattr(model, 'feature_importances_'):
            # LightGBM
            importances = model.feature_importances_
        else:
            print(f"  警告: {model_name} 不支援特徵重要性提取")
            continue
        
        all_importances[model_name] = importances
    
    if not all_importances:
        print("\n⚠️  無法提取任何模型的特徵重要性")
        return
    
    # 2. 合併所有模型的特徵重要性
    importance_df = pd.DataFrame(all_importances, index=feature_names)
    importance_df['平均重要性'] = importance_df.mean(axis=1)
    importance_df['標準差'] = importance_df.std(axis=1)
    importance_df = importance_df.sort_values('平均重要性', ascending=False)
    
    # 3. 儲存完整報告
    importance_df.to_csv(f'{output_dir}/feature_importance_full.csv')
    print(f"\n✓ 完整報告已儲存: {output_dir}/feature_importance_full.csv")
    
    # 4. 列印 Top 30 特徵
    print("\n" + "="*60)
    print("Top 30 最重要特徵")
    print("="*60)
    print(importance_df[['平均重要性', '標準差']].head(30).to_string())
    
    # 5. 視覺化 - 總體特徵重要性
    plt.figure(figsize=(14, 10))
    top_n = 30
    top_features = importance_df.head(top_n)
    
    plt.barh(range(top_n), top_features['平均重要性'].values)
    plt.yticks(range(top_n), top_features.index)
    plt.xlabel('平均重要性', fontsize=12)
    plt.title(f'Top {top_n} 特徵重要性 (所有模型平均)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance_top{top_n}.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ 圖表已儲存: {output_dir}/feature_importance_top{top_n}.png")
    
    # 6. 視覺化 - 各模型特徵重要性熱圖
    plt.figure(figsize=(12, 16))
    top_n_heatmap = 40
    heatmap_data = importance_df.drop(['平均重要性', '標準差'], axis=1).head(top_n_heatmap)
    
    # 正規化到 0-1
    heatmap_data_norm = (heatmap_data - heatmap_data.min()) / (heatmap_data.max() - heatmap_data.min())
    
    sns.heatmap(heatmap_data_norm, annot=False, cmap='YlOrRd', cbar_kws={'label': '正規化重要性'})
    plt.title(f'Top {top_n_heatmap} 特徵在各模型的重要性', fontsize=14, fontweight='bold')
    plt.xlabel('模型', fontsize=12)
    plt.ylabel('特徵', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"✓ 熱圖已儲存: {output_dir}/feature_importance_heatmap.png")
    
    # 7. 特徵類別分析
    print("\n" + "="*60)
    print("特徵類別分析")
    print("="*60)
    
    feature_categories = {
        '時間模式': ['weekend_txn_ratio', 'night_txn_ratio', 'business_hours_ratio', 
                    'first_send_day', 'last_send_day', 'first_recv_day', 'last_recv_day',
                    'send_duration', 'recv_duration', 'txn_frequency_out', 'txn_frequency_in',
                    'txn_day_range', 'txn_day_std', 'transaction_burstiness'],
        '幣別通路': ['num_currencies_used', 'foreign_currency_ratio', 'num_channels', 'num_channels_out'],
        '交易分散度': ['coef_variation', 'mean_median_ratio', 'small_txn_ratio', 
                     'txn_concentration_out', 'txn_concentration_in'],
        '循環結構': ['cycle_neighbors', 'cycle_ratio', 'triangle_cycles', 'has_self_loop',
                    'symmetric_edges', 'symmetric_ratio', 'clustering_coef'],
        '社群特徵': ['community_size', 'alert_in_community', 'alert_ratio_in_community'],
        '警示距離': ['num_alert_neighbors', 'num_alert_2hop', 'min_distance_to_alert'],
        '流量特徵': ['direct_out_amt', 'direct_in_amt', 'two_hop_out_amt', 'two_hop_in_amt',
                    'indirect_out_ratio', 'indirect_in_ratio', 'total_out_flow', 'total_in_flow',
                    'flow_balance', 'flow_imbalance_ratio', 'indirect_flow_ratio'],
        '度數特徵': ['out_degree', 'in_degree', 'betweenness', 'total_neighbors', 'neighbor_overlap'],
        '基本統計': ['total_send', 'total_recv', 'num_send', 'num_recv', 'avg_send', 'avg_recv',
                    'max_send', 'max_recv', 'std_send', 'std_recv', 'unique_recipients', 'unique_senders',
                    'send_recv_ratio', 'recv_send_ratio', 'send_recv_diff', 'avg_txn_amt', 'network_size',
                    'is_only_receiver', 'is_only_sender', 'is_bidirectional']
    }
    
    category_importance = {}
    for category, features in feature_categories.items():
        # 計算該類別的平均重要性
        category_features = [f for f in features if f in importance_df.index]
        if category_features:
            avg_importance = importance_df.loc[category_features, '平均重要性'].mean()
            max_importance = importance_df.loc[category_features, '平均重要性'].max()
            category_importance[category] = {
                '平均重要性': avg_importance,
                '最大重要性': max_importance,
                '特徵數': len(category_features)
            }
    
    category_df = pd.DataFrame(category_importance).T.sort_values('平均重要性', ascending=False)
    print(category_df.to_string())
    
    # 8. 視覺化類別重要性
    plt.figure(figsize=(12, 6))
    categories = category_df.index
    avg_imp = category_df['平均重要性'].values
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(categories)))
    plt.bar(range(len(categories)), avg_imp, color=colors)
    plt.xticks(range(len(categories)), categories, rotation=45, ha='right')
    plt.ylabel('平均重要性', fontsize=12)
    plt.title('各特徵類別的平均重要性', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/category_importance.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ 類別重要性圖已儲存: {output_dir}/category_importance.png")
    
    # 9. 建議
    print("\n" + "="*60)
    print("💡 優化建議")
    print("="*60)
    
    # 找出低重要性特徵
    low_importance_threshold = importance_df['平均重要性'].quantile(0.25)
    low_importance_features = importance_df[importance_df['平均重要性'] < low_importance_threshold].head(20)
    
    print(f"\n可考慮移除的低重要性特徵 (重要性 < {low_importance_threshold:.4f}):")
    print(low_importance_features.index.tolist())
    
    # 找出高重要性特徵
    high_importance_features = importance_df.head(10)
    print(f"\n✨ Top 10 關鍵特徵:")
    for idx, (feat, row) in enumerate(high_importance_features.iterrows(), 1):
        print(f"  {idx}. {feat}: {row['平均重要性']:.4f}")
    
    print("\n" + "="*60)
    print("✓ 特徵分析完成！")
    print("="*60)
    
    return importance_df, category_df


def compare_predictions(pred_file1, pred_file2):
    """比較兩個預測結果的差異"""
    df1 = pd.read_csv(pred_file1)
    df2 = pd.read_csv(pred_file2)
    
    # 假設都有 'acct' 和 'label' 欄位
    merged = df1.merge(df2, on='acct', suffixes=('_v1', '_v2'))
    
    # 計算差異
    total = len(merged)
    same = (merged['label_v1'] == merged['label_v2']).sum()
    diff = total - same
    
    print(f"\n預測結果比較:")
    print(f"  總帳戶數: {total:,}")
    print(f"  相同預測: {same:,} ({100*same/total:.2f}%)")
    print(f"  不同預測: {diff:,} ({100*diff/total:.2f}%)")
    
    # 分析不同預測的帳戶
    diff_accounts = merged[merged['label_v1'] != merged['label_v2']]
    print(f"\n不同預測的帳戶:")
    print(f"  v1=1, v2=0: {((diff_accounts['label_v1']==1) & (diff_accounts['label_v2']==0)).sum():,}")
    print(f"  v1=0, v2=1: {((diff_accounts['label_v1']==0) & (diff_accounts['label_v2']==1)).sum():,}")
    
    return diff_accounts


if __name__ == "__main__":
    print("此腳本應由主程式呼叫，或手動分析已訓練的模型")
    print("\n範例用法:")
    print("="*60)
    print("""
# 在 WeirdFlows_Advanced_v3_4model.py 的 AdvancedModeling 函數中:
# 在返回前加入:

from analyze_features import analyze_feature_importance

model_dict = {
    'XGBoost': xgb_model,
    'LightGBM': lgb_model,
    'CatBoost': cat_model,
    'RandomForest': rf_model
}

# 注意：要傳入實際使用的特徵名稱
feature_names = feature_cols  # 在函數中定義的特徵列表

analyze_feature_importance(model_dict, feature_names)
    """)
    print("="*60)
