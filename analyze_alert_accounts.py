"""
提取警示帳戶的交易記錄分析工具
"""
import os
import pandas as pd
import numpy as np


def extract_alert_transactions(dir_path, output_path="alert_transactions_analysis.csv"):
    """
    提取所有警示帳戶的交易記錄，並進行基礎統計分析
    
    Args:
        dir_path: 資料夾路徑
        output_path: 輸出檔案路徑
    """
    print("="*70)
    print("警示帳戶交易記錄分析工具")
    print("="*70)
    
    # 1. 讀取資料
    print("\n[1/4] 讀取資料...")
    df_txn = pd.read_csv(os.path.join(dir_path, 'acct_transaction.csv'))
    df_alert = pd.read_csv(os.path.join(dir_path, 'acct_alert.csv'))
    
    print(f"  ✓ 交易資料: {len(df_txn):,} 筆")
    print(f"  ✓ 警示帳戶: {len(df_alert):,} 個")
    
    # 2. 提取警示帳戶的交易記錄
    print("\n[2/4] 提取警示帳戶交易記錄...")
    alert_accounts = set(df_alert['acct'].values)
    
    # 找出所有涉及警示帳戶的交易（作為發送方或接收方）
    alert_txns = df_txn[
        (df_txn['from_acct'].isin(alert_accounts)) | 
        (df_txn['to_acct'].isin(alert_accounts))
    ].copy()
    
    print(f"  ✓ 找到 {len(alert_txns):,} 筆涉及警示帳戶的交易")
    
    # 3. 標記交易類型
    print("\n[3/4] 分析交易類型...")
    alert_txns['is_from_alert'] = alert_txns['from_acct'].isin(alert_accounts)
    alert_txns['is_to_alert'] = alert_txns['to_acct'].isin(alert_accounts)
    
    # 標記交易方向
    def classify_transaction(row):
        if row['is_from_alert'] and row['is_to_alert']:
            return '警示對警示'
        elif row['is_from_alert']:
            return '警示發送'
        else:
            return '警示接收'
    
    alert_txns['transaction_type'] = alert_txns.apply(classify_transaction, axis=1)
    
    # 加入警示日期資訊
    alert_dict = dict(zip(df_alert['acct'], df_alert['event_date']))
    alert_txns['from_alert_date'] = alert_txns['from_acct'].map(alert_dict)
    alert_txns['to_alert_date'] = alert_txns['to_acct'].map(alert_dict)
    
    # 計算交易發生在警示前幾天
    alert_txns['days_before_from_alert'] = alert_txns['from_alert_date'] - alert_txns['txn_date']
    alert_txns['days_before_to_alert'] = alert_txns['to_alert_date'] - alert_txns['txn_date']
    
    print(f"  ✓ 交易類型分布:")
    print(alert_txns['transaction_type'].value_counts().to_string())
    
    # 4. 儲存結果
    print(f"\n[4/4] 儲存結果...")
    alert_txns.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"  ✓ 已儲存至: {output_path}")
    
    # 5. 輸出統計摘要
    print("\n" + "="*70)
    print("警示帳戶交易統計摘要")
    print("="*70)
    
    print(f"\n【交易數量統計】")
    print(f"  總交易筆數: {len(alert_txns):,}")
    print(f"  警示發送交易: {len(alert_txns[alert_txns['transaction_type']=='警示發送']):,}")
    print(f"  警示接收交易: {len(alert_txns[alert_txns['transaction_type']=='警示接收']):,}")
    print(f"  警示間交易: {len(alert_txns[alert_txns['transaction_type']=='警示對警示']):,}")
    
    print(f"\n【交易金額統計】")
    print(f"  總交易金額: ${alert_txns['txn_amt'].sum():,.0f}")
    print(f"  平均交易金額: ${alert_txns['txn_amt'].mean():,.0f}")
    print(f"  中位數交易金額: ${alert_txns['txn_amt'].median():,.0f}")
    print(f"  最大交易金額: ${alert_txns['txn_amt'].max():,.0f}")
    print(f"  最小交易金額: ${alert_txns['txn_amt'].min():,.0f}")
    
    print(f"\n【時間分布統計】")
    print(f"  交易日期範圍: Day {alert_txns['txn_date'].min()} ~ Day {alert_txns['txn_date'].max()}")
    print(f"  交易天數: {alert_txns['txn_date'].nunique()} 天")
    
    print(f"\n【通道類型分布】")
    channel_dist = alert_txns['channel_type'].value_counts()
    for channel, count in channel_dist.items():
        print(f"  {channel}: {count:,} 筆 ({count/len(alert_txns)*100:.1f}%)")
    
    print(f"\n【幣別分布】")
    currency_dist = alert_txns['currency_type'].value_counts()
    for currency, count in currency_dist.items():
        print(f"  {currency}: {count:,} 筆 ({count/len(alert_txns)*100:.1f}%)")
    
    return alert_txns


def generate_alert_account_summary(dir_path, output_path="alert_accounts_summary.csv"):
    """
    生成每個警示帳戶的統計摘要
    """
    print("\n" + "="*70)
    print("生成警示帳戶個別統計...")
    print("="*70)
    
    # 讀取資料
    df_txn = pd.read_csv(os.path.join(dir_path, 'acct_transaction.csv'))
    df_alert = pd.read_csv(os.path.join(dir_path, 'acct_alert.csv'))
    
    alert_accounts = df_alert['acct'].values
    summaries = []
    
    for acct in alert_accounts:
        # 發送交易
        send_txns = df_txn[df_txn['from_acct'] == acct]
        # 接收交易
        recv_txns = df_txn[df_txn['to_acct'] == acct]
        
        summary = {
            'acct': acct,
            'alert_date': df_alert[df_alert['acct'] == acct]['event_date'].values[0],
            
            # 發送統計
            'send_count': len(send_txns),
            'send_total_amt': send_txns['txn_amt'].sum(),
            'send_avg_amt': send_txns['txn_amt'].mean() if len(send_txns) > 0 else 0,
            'send_max_amt': send_txns['txn_amt'].max() if len(send_txns) > 0 else 0,
            'send_unique_to': send_txns['to_acct'].nunique(),
            'send_date_span': send_txns['txn_date'].max() - send_txns['txn_date'].min() + 1 if len(send_txns) > 0 else 0,
            'send_first_date': send_txns['txn_date'].min() if len(send_txns) > 0 else None,
            'send_last_date': send_txns['txn_date'].max() if len(send_txns) > 0 else None,
            
            # 接收統計
            'recv_count': len(recv_txns),
            'recv_total_amt': recv_txns['txn_amt'].sum(),
            'recv_avg_amt': recv_txns['txn_amt'].mean() if len(recv_txns) > 0 else 0,
            'recv_max_amt': recv_txns['txn_amt'].max() if len(recv_txns) > 0 else 0,
            'recv_unique_from': recv_txns['from_acct'].nunique(),
            'recv_date_span': recv_txns['txn_date'].max() - recv_txns['txn_date'].min() + 1 if len(recv_txns) > 0 else 0,
            'recv_first_date': recv_txns['txn_date'].min() if len(recv_txns) > 0 else None,
            'recv_last_date': recv_txns['txn_date'].max() if len(recv_txns) > 0 else None,
            
            # 綜合統計
            'total_transactions': len(send_txns) + len(recv_txns),
            'total_amt': send_txns['txn_amt'].sum() + recv_txns['txn_amt'].sum(),
            'send_recv_ratio': len(send_txns) / (len(recv_txns) + 1),
        }
        
        summaries.append(summary)
    
    # 轉換為 DataFrame
    df_summary = pd.DataFrame(summaries)
    df_summary = df_summary.sort_values('total_transactions', ascending=False)
    
    # 儲存
    df_summary.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✓ 警示帳戶個別統計已儲存至: {output_path}")
    
    # 輸出前10名最活躍的警示帳戶
    print("\n【最活躍的前10個警示帳戶】")
    print(df_summary[['acct', 'total_transactions', 'total_amt', 'recv_unique_from', 'send_unique_to']].head(10).to_string(index=False))
    
    return df_summary


def analyze_time_patterns(dir_path, output_path="alert_time_patterns.csv"):
    """
    分析警示帳戶的時間模式
    """
    print("\n" + "="*70)
    print("分析警示帳戶時間模式...")
    print("="*70)
    
    # 讀取資料
    df_txn = pd.read_csv(os.path.join(dir_path, 'acct_transaction.csv'))
    df_alert = pd.read_csv(os.path.join(dir_path, 'acct_alert.csv'))
    
    alert_accounts = set(df_alert['acct'].values)
    alert_txns = df_txn[
        (df_txn['from_acct'].isin(alert_accounts)) | 
        (df_txn['to_acct'].isin(alert_accounts))
    ].copy()
    
    # 提取時間特徵
    alert_txns['hour'] = pd.to_datetime(alert_txns['txn_time'], format='%H:%M:%S').dt.hour
    
    # 按小時統計
    hourly_stats = alert_txns.groupby('hour').agg({
        'txn_amt': ['count', 'sum', 'mean']
    }).reset_index()
    hourly_stats.columns = ['hour', 'transaction_count', 'total_amount', 'avg_amount']
    
    # 儲存
    hourly_stats.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✓ 時間模式分析已儲存至: {output_path}")
    
    print("\n【交易時段分布】")
    print(hourly_stats.sort_values('transaction_count', ascending=False).head(10).to_string(index=False))
    
    return hourly_stats


if __name__ == "__main__":
    dir_path = "/home/asri/esun-ai-competition-2025-tutorial/初賽資料/"
    
    print("\n🔍 警示帳戶交易記錄分析工具")
    print("此工具將生成三個分析檔案：")
    print("  1. alert_transactions_analysis.csv - 所有涉及警示帳戶的交易明細")
    print("  2. alert_accounts_summary.csv - 每個警示帳戶的統計摘要")
    print("  3. alert_time_patterns.csv - 時間模式分析")
    print()
    
    # 執行分析
    alert_txns = extract_alert_transactions(dir_path)
    alert_summary = generate_alert_account_summary(dir_path)
    time_patterns = analyze_time_patterns(dir_path)
    
    print("\n" + "="*70)
    print("✅ 所有分析完成！")
    print("="*70)
    print("\n生成的檔案:")
    print("  📄 alert_transactions_analysis.csv - 交易明細")
    print("  📊 alert_accounts_summary.csv - 帳戶統計")
    print("  ⏰ alert_time_patterns.csv - 時間分析")
    print("\n您可以使用 Excel 或 Python 進一步分析這些檔案！")
