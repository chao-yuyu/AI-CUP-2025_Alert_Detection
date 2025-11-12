"""
WeirdFlows Advanced Implementation with State-of-the-Art ML
針對有標註資料的監督式學習優化版本

根據論文，WeirdFlows 原本是無監督方法，但我們有標註資料，
所以使用更強的機器學習模型來提升效能。
"""

import os
import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')


class AdvancedFlowDetector:
    """
    結合 WeirdFlows 特徵與先進 ML 模型的偵測器
    """
    
    def __init__(self, max_path_length: int = 2):
        self.max_path_length = max_path_length
        self.G = None
        
    def build_transaction_network(self, df_txn: pd.DataFrame) -> nx.DiGraph:
        """建構交易網路"""
        print("Building transaction network...")
        G = nx.DiGraph()
        
        edge_weights = df_txn.groupby(['from_acct', 'to_acct'])['txn_amt'].agg([
            'sum', 'count', 'mean', 'max', 'min', 'std'
        ])
        
        for (from_acct, to_acct), stats in edge_weights.iterrows():
            if from_acct != to_acct:
                G.add_edge(
                    from_acct, to_acct,
                    weight=stats['sum'],
                    count=stats['count'],
                    mean=stats['mean'],
                    max=stats['max'],
                    min=stats['min'],
                    std=stats['std'] if not pd.isna(stats['std']) else 0
                )
        
        self.G = G
        print(f"  Network: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
        return G
    
    def compute_flow_features(self, account: str) -> Dict:
        """計算流量特徵（優化版）"""
        if self.G is None or account not in self.G.nodes():
            return self._default_features(account)
        
        features = {'acct': account}
        
        # ===== 直接鄰居特徵 =====
        out_neighbors = list(self.G.neighbors(account))
        in_neighbors = list(self.G.predecessors(account))
        
        features['out_degree'] = len(out_neighbors)
        features['in_degree'] = len(in_neighbors)
        
        # 直接流出
        if out_neighbors:
            out_weights = [self.G[account][n]['weight'] for n in out_neighbors]
            out_counts = [self.G[account][n]['count'] for n in out_neighbors]
            features['direct_out_amt'] = sum(out_weights)
            features['direct_out_count'] = sum(out_counts)
            features['max_out_amt'] = max(out_weights)
            features['min_out_amt'] = min(out_weights)
            features['avg_out_amt'] = np.mean(out_weights)
            features['std_out_amt'] = np.std(out_weights)
        else:
            features.update({
                'direct_out_amt': 0, 'direct_out_count': 0,
                'max_out_amt': 0, 'min_out_amt': 0,
                'avg_out_amt': 0, 'std_out_amt': 0
            })
        
        # 直接流入
        if in_neighbors:
            in_weights = [self.G[n][account]['weight'] for n in in_neighbors]
            in_counts = [self.G[n][account]['count'] for n in in_neighbors]
            features['direct_in_amt'] = sum(in_weights)
            features['direct_in_count'] = sum(in_counts)
            features['max_in_amt'] = max(in_weights)
            features['min_in_amt'] = min(in_weights)
            features['avg_in_amt'] = np.mean(in_weights)
            features['std_in_amt'] = np.std(in_weights)
        else:
            features.update({
                'direct_in_amt': 0, 'direct_in_count': 0,
                'max_in_amt': 0, 'min_in_amt': 0,
                'avg_in_amt': 0, 'std_in_amt': 0
            })
        
        # ===== 2-hop 流量特徵（WeirdFlows 核心）=====
        two_hop_out_flows = []
        two_hop_out_intermediaries = set()
        two_hop_destinations = set()
        
        for intermediate in out_neighbors:
            for destination in self.G.neighbors(intermediate):
                if destination != account and destination not in out_neighbors:
                    edge1_weight = self.G[account][intermediate]['weight']
                    edge2_weight = self.G[intermediate][destination]['weight']
                    # 流量受限於最小邊（bottleneck）
                    flow_capacity = min(edge1_weight, edge2_weight)
                    two_hop_out_flows.append(flow_capacity)
                    two_hop_out_intermediaries.add(intermediate)
                    two_hop_destinations.add(destination)
        
        features['two_hop_out_amt'] = sum(two_hop_out_flows)
        features['two_hop_out_count'] = len(two_hop_out_flows)
        features['two_hop_out_intermediaries'] = len(two_hop_out_intermediaries)
        features['two_hop_destinations'] = len(two_hop_destinations)
        features['max_two_hop_out'] = max(two_hop_out_flows) if two_hop_out_flows else 0
        features['avg_two_hop_out'] = np.mean(two_hop_out_flows) if two_hop_out_flows else 0
        
        # 2-hop 流入
        two_hop_in_flows = []
        two_hop_in_intermediaries = set()
        two_hop_sources = set()
        
        for intermediate in in_neighbors:
            for source in self.G.predecessors(intermediate):
                if source != account and source not in in_neighbors:
                    edge1_weight = self.G[source][intermediate]['weight']
                    edge2_weight = self.G[intermediate][account]['weight']
                    flow_capacity = min(edge1_weight, edge2_weight)
                    two_hop_in_flows.append(flow_capacity)
                    two_hop_in_intermediaries.add(intermediate)
                    two_hop_sources.add(source)
        
        features['two_hop_in_amt'] = sum(two_hop_in_flows)
        features['two_hop_in_count'] = len(two_hop_in_flows)
        features['two_hop_in_intermediaries'] = len(two_hop_in_intermediaries)
        features['two_hop_sources'] = len(two_hop_sources)
        features['max_two_hop_in'] = max(two_hop_in_flows) if two_hop_in_flows else 0
        features['avg_two_hop_in'] = np.mean(two_hop_in_flows) if two_hop_in_flows else 0
        
        # ===== 間接流量比例（關鍵特徵）=====
        features['indirect_out_ratio'] = features['two_hop_out_amt'] / max(features['direct_out_amt'], 1)
        features['indirect_in_ratio'] = features['two_hop_in_amt'] / max(features['direct_in_amt'], 1)
        
        # ===== 總流量 =====
        features['total_out_flow'] = features['direct_out_amt'] + features['two_hop_out_amt']
        features['total_in_flow'] = features['direct_in_amt'] + features['two_hop_in_amt']
        features['flow_balance'] = features['total_in_flow'] - features['total_out_flow']
        features['flow_imbalance_ratio'] = abs(features['flow_balance']) / max(features['total_in_flow'] + features['total_out_flow'], 1)
        
        # ===== 中心性指標 =====
        features['betweenness'] = len(in_neighbors) * len(out_neighbors)  # 簡化版中介中心性
        features['total_neighbors'] = len(set(in_neighbors + out_neighbors))
        features['neighbor_overlap'] = len(set(in_neighbors) & set(out_neighbors))
        
        # ===== 圖論特徵 =====
        # Clustering coefficient (local)
        neighbors_set = set(out_neighbors)
        if len(neighbors_set) > 1:
            possible_edges = len(neighbors_set) * (len(neighbors_set) - 1)
            actual_edges = sum(1 for n1 in neighbors_set for n2 in neighbors_set if n1 != n2 and self.G.has_edge(n1, n2))
            features['clustering_coef'] = actual_edges / possible_edges if possible_edges > 0 else 0
        else:
            features['clustering_coef'] = 0
        
        return features
    
    def _default_features(self, account: str) -> Dict:
        """預設特徵（無交易的帳戶）"""
        return {
            'acct': account,
            'out_degree': 0, 'in_degree': 0,
            'direct_out_amt': 0, 'direct_out_count': 0,
            'max_out_amt': 0, 'min_out_amt': 0, 'avg_out_amt': 0, 'std_out_amt': 0,
            'direct_in_amt': 0, 'direct_in_count': 0,
            'max_in_amt': 0, 'min_in_amt': 0, 'avg_in_amt': 0, 'std_in_amt': 0,
            'two_hop_out_amt': 0, 'two_hop_out_count': 0,
            'two_hop_out_intermediaries': 0, 'two_hop_destinations': 0,
            'max_two_hop_out': 0, 'avg_two_hop_out': 0,
            'two_hop_in_amt': 0, 'two_hop_in_count': 0,
            'two_hop_in_intermediaries': 0, 'two_hop_sources': 0,
            'max_two_hop_in': 0, 'avg_two_hop_in': 0,
            'indirect_out_ratio': 0, 'indirect_in_ratio': 0,
            'total_out_flow': 0, 'total_in_flow': 0,
            'flow_balance': 0, 'flow_imbalance_ratio': 0,
            'betweenness': 0, 'total_neighbors': 0, 'neighbor_overlap': 0,
            'clustering_coef': 0
        }
    
    def extract_features_batch(self, accounts: List[str]) -> pd.DataFrame:
        """批次提取特徵"""
        features_list = []
        total = len(accounts)
        
        print(f"Extracting flow features for {total:,} accounts...")
        for idx, acct in enumerate(accounts):
            if idx % 100000 == 0:
                print(f"  Progress: {idx:,}/{total:,} ({100*idx/total:.1f}%)")
            features = self.compute_flow_features(acct)
            features_list.append(features)
        
        return pd.DataFrame(features_list)


def LoadCSV(dir_path):
    """載入資料"""
    df_txn = pd.read_csv(os.path.join(dir_path, 'acct_transaction.csv'))
    df_alert = pd.read_csv(os.path.join(dir_path, 'acct_alert.csv'))
    df_test = pd.read_csv(os.path.join(dir_path, 'acct_predict.csv'))
    
    print("="*60)
    print("資料載入完成")
    print("="*60)
    print(f"  交易筆數: {len(df_txn):,}")
    print(f"  警示帳戶: {len(df_alert):,}")
    print(f"  待預測帳戶: {len(df_test):,}")
    
    return df_txn, df_alert, df_test


def ExtractDuplicateFeatures(df_txn: pd.DataFrame) -> pd.DataFrame:
    """
    提取重複交易特徵
    根據主辦方說明：相同欄位的交易代表在5分鐘內有多筆相同的交易發生
    這可能是洗錢帳戶的特徵之一
    """
    print("\n提取重複交易特徵...")
    
    # 定義重複：from_acct, to_acct, txn_amt, txn_date 完全相同
    duplicate_cols = ['from_acct', 'to_acct', 'txn_amt', 'txn_date']
    
    # 計算每筆交易的重複次數
    df_txn_temp = df_txn.copy()
    df_txn_temp['duplicate_count'] = df_txn_temp.groupby(duplicate_cols)['txn_amt'].transform('count')
    df_txn_temp['is_duplicate'] = (df_txn_temp['duplicate_count'] > 1).astype(int)
    
    # 發送方重複特徵
    out_dup_stats = df_txn_temp.groupby('from_acct').agg({
        'is_duplicate': ['sum', 'mean'],  # 重複筆數、重複比例
        'duplicate_count': 'max'  # 最大重複次數
    })
    out_dup_stats.columns = ['num_duplicate_out', 'duplicate_ratio_out', 'max_dup_count_out']
    
    # 重複交易總金額（發送）
    duplicate_amt_out = df_txn_temp[df_txn_temp['is_duplicate'] == 1].groupby('from_acct')['txn_amt'].sum()
    duplicate_amt_out.name = 'duplicate_amt_out'
    out_dup_stats = out_dup_stats.join(duplicate_amt_out, how='left').fillna(0)
    
    # 接收方重複特徵
    in_dup_stats = df_txn_temp.groupby('to_acct').agg({
        'is_duplicate': ['sum', 'mean'],
        'duplicate_count': 'max'
    })
    in_dup_stats.columns = ['num_duplicate_in', 'duplicate_ratio_in', 'max_dup_count_in']
    
    # 重複交易總金額（接收）
    duplicate_amt_in = df_txn_temp[df_txn_temp['is_duplicate'] == 1].groupby('to_acct')['txn_amt'].sum()
    duplicate_amt_in.name = 'duplicate_amt_in'
    in_dup_stats = in_dup_stats.join(duplicate_amt_in, how='left').fillna(0)
    
    # 交易唯一性（不重複的交易種類數 / 總交易數）
    unique_out = df_txn_temp.drop_duplicates(subset=duplicate_cols).groupby('from_acct').size()
    total_out = df_txn_temp.groupby('from_acct').size()
    unique_ratio_out = (unique_out / total_out).fillna(1.0)  # 沒有交易的帳戶設為1
    unique_ratio_out.name = 'unique_txn_ratio_out'
    
    unique_in = df_txn_temp.drop_duplicates(subset=duplicate_cols).groupby('to_acct').size()
    total_in = df_txn_temp.groupby('to_acct').size()
    unique_ratio_in = (unique_in / total_in).fillna(1.0)
    unique_ratio_in.name = 'unique_txn_ratio_in'
    
    # 合併所有帳戶
    all_accounts = pd.concat([df_txn_temp['from_acct'], df_txn_temp['to_acct']]).unique()
    df_dup_features = pd.DataFrame({'acct': all_accounts})
    
    # 合併發送方特徵
    df_dup_features = df_dup_features.merge(out_dup_stats, left_on='acct', right_index=True, how='left')
    df_dup_features = df_dup_features.merge(unique_ratio_out.to_frame(), left_on='acct', right_index=True, how='left')
    
    # 合併接收方特徵
    df_dup_features = df_dup_features.merge(in_dup_stats, left_on='acct', right_index=True, how='left')
    df_dup_features = df_dup_features.merge(unique_ratio_in.to_frame(), left_on='acct', right_index=True, how='left')
    
    # 計算重複金額佔比
    total_send = df_txn_temp.groupby('from_acct')['txn_amt'].sum()
    total_recv = df_txn_temp.groupby('to_acct')['txn_amt'].sum()
    
    df_dup_features = df_dup_features.merge(total_send.to_frame(name='total_send_tmp'), 
                                             left_on='acct', right_index=True, how='left')
    df_dup_features = df_dup_features.merge(total_recv.to_frame(name='total_recv_tmp'), 
                                             left_on='acct', right_index=True, how='left')
    
    df_dup_features['duplicate_amt_ratio_out'] = df_dup_features['duplicate_amt_out'] / (df_dup_features['total_send_tmp'] + 1)
    df_dup_features['duplicate_amt_ratio_in'] = df_dup_features['duplicate_amt_in'] / (df_dup_features['total_recv_tmp'] + 1)
    
    # 清理暫存欄位
    df_dup_features = df_dup_features.drop(['total_send_tmp', 'total_recv_tmp', 'duplicate_amt_out', 'duplicate_amt_in'], axis=1)
    df_dup_features = df_dup_features.fillna(0)
    
    print(f"  完成：{len(df_dup_features):,} 個帳戶，10 個重複交易特徵")
    return df_dup_features


def ExtractBasicFeatures(df_txn: pd.DataFrame) -> pd.DataFrame:
    """提取基本統計特徵"""
    print("\n提取基本統計特徵...")
    
    # 轉換日期為數值（交易天數）
    df_txn['txn_date_num'] = pd.to_datetime(df_txn['txn_date'], errors='coerce')
    min_date = df_txn['txn_date_num'].min()
    df_txn['txn_day'] = (df_txn['txn_date_num'] - min_date).dt.days
    
    # 發送交易統計
    out_agg = df_txn.groupby('from_acct').agg({
        'txn_amt': ['sum', 'mean', 'max', 'min', 'std', 'count'],
        'to_acct': 'nunique',
        'txn_day': ['min', 'max'],
        'channel_type': 'nunique'
    })
    out_agg.columns = ['_'.join(col).strip() for col in out_agg.columns.values]
    out_agg.columns = ['total_send', 'avg_send', 'max_send', 'min_send', 'std_send',
                       'num_send', 'unique_recipients', 'first_send_day', 'last_send_day', 'num_channels_out']
    
    # 接收交易統計
    in_agg = df_txn.groupby('to_acct').agg({
        'txn_amt': ['sum', 'mean', 'max', 'min', 'std', 'count'],
        'from_acct': 'nunique',
        'txn_day': ['min', 'max']
    })
    in_agg.columns = ['_'.join(col).strip() for col in in_agg.columns.values]
    in_agg.columns = ['total_recv', 'avg_recv', 'max_recv', 'min_recv', 'std_recv',
                      'num_recv', 'unique_senders', 'first_recv_day', 'last_recv_day']
    
    # 合併所有帳戶
    all_accounts = pd.concat([df_txn['from_acct'], df_txn['to_acct']]).unique()
    df_features = pd.DataFrame({'acct': all_accounts})
    
    df_features = df_features.merge(out_agg, left_on='acct', right_index=True, how='left')
    df_features = df_features.merge(in_agg, left_on='acct', right_index=True, how='left')
    
    # 填補缺失值
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns
    df_features[numeric_cols] = df_features[numeric_cols].fillna(0)
    
    # 帳戶類型（用於資料驗證，不作為模型特徵）
    # 註：由於警示帳戶和待預測帳戶都是玉山帳戶，此特徵在訓練/測試集中無變異性
    acct_types_from = df_txn[['from_acct', 'from_acct_type']].drop_duplicates()
    acct_types_from.columns = ['acct', 'acct_type']
    
    acct_types_to = df_txn[['to_acct', 'to_acct_type']].drop_duplicates()
    acct_types_to.columns = ['acct', 'acct_type']
    
    # 合併兩者（任一角色是玉山就算玉山帳戶）
    acct_types = pd.concat([acct_types_from, acct_types_to]).drop_duplicates()
    acct_types = acct_types.groupby('acct')['acct_type'].max().reset_index()  # 取最大值（1 > 0）
    
    df_features = df_features.merge(acct_types, on='acct', how='left')
    df_features['acct_type'] = df_features['acct_type'].fillna(2).astype(int)  # 2=其他銀行
    
    # 不使用 is_esun 作為特徵，因為在訓練/測試集中全是常數
    # 但保留 acct_type 用於後續分析和驗證
    
    # 衍生特徵（加強「只接收」帳戶的判別）
    df_features['send_recv_ratio'] = df_features['total_send'] / (df_features['total_recv'] + 1)
    # df_features['recv_send_ratio'] = df_features['total_recv'] / (df_features['total_send'] + 1)  # 反向比例
    df_features['send_recv_diff'] = abs(df_features['total_send'] - df_features['total_recv'])
    df_features['avg_txn_amt'] = (df_features['total_send'] + df_features['total_recv']) / (df_features['num_send'] + df_features['num_recv'] + 1)
    df_features['network_size'] = df_features['unique_recipients'] + df_features['unique_senders']
    df_features['txn_concentration_out'] = df_features['max_send'] / (df_features['total_send'] + 1)
    df_features['txn_concentration_in'] = df_features['max_recv'] / (df_features['total_recv'] + 1)
    
    # 帳戶行為類型標記
    df_features['is_only_receiver'] = ((df_features['num_send'] == 0) & (df_features['num_recv'] > 0)).astype(int)
    df_features['is_only_sender'] = ((df_features['num_recv'] == 0) & (df_features['num_send'] > 0)).astype(int)
    df_features['is_bidirectional'] = ((df_features['num_send'] > 0) & (df_features['num_recv'] > 0)).astype(int)
    
    # 時間範圍特徵
    df_features['send_duration'] = df_features['last_send_day'] - df_features['first_send_day']
    df_features['recv_duration'] = df_features['last_recv_day'] - df_features['first_recv_day']
    df_features['txn_frequency_out'] = df_features['num_send'] / (df_features['send_duration'] + 1)
    df_features['txn_frequency_in'] = df_features['num_recv'] / (df_features['recv_duration'] + 1)
    
    # 移除無用特徵
    # acct_type 保留供分析用，但不會進入模型（後續會在 PreProcessing 中處理）
    
    print(f"  完成：{len(df_features):,} 個帳戶，{len(df_features.columns)-2} 個有效特徵")
    print(f"        (acct 和 acct_type 不作為模型輸入)")
    return df_features


def PreProcessing(df_txn, df_alert, df_test):
    """完整前處理流程"""
    print("\n" + "="*60)
    print("開始特徵工程")
    print("="*60)
    
    # 基本特徵
    df_basic = ExtractBasicFeatures(df_txn)
    
    # 🆕 重複交易特徵
    df_duplicate = ExtractDuplicateFeatures(df_txn)
    
    # WeirdFlows 流量特徵
    print("\n提取 WeirdFlows 流量特徵...")
    detector = AdvancedFlowDetector(max_path_length=2)
    detector.build_transaction_network(df_txn)
    
    all_accounts = df_basic['acct'].tolist()
    df_flow = detector.extract_features_batch(all_accounts)
    
    # 合併特徵
    df_features = pd.merge(df_basic, df_duplicate, on='acct', how='outer')
    df_features = pd.merge(df_features, df_flow, on='acct', how='outer')
    df_features = df_features.fillna(0)
    
    # 切分訓練/測試集（修正版：確保使用全部警示帳戶）
    # 方案 1: 考慮作為匯款方或收款方的玉山帳戶
    esun_from = set(df_txn[df_txn['from_acct_type'] == 1]['from_acct'].unique())
    esun_to = set(df_txn[df_txn['to_acct_type'] == 1]['to_acct'].unique())
    esun_accounts = esun_from | esun_to  # 聯集：所有玉山帳戶
    
    # 排除待預測帳戶
    train_accounts = esun_accounts - set(df_test['acct'])
    
    # 方案 2: 強制加入所有警示帳戶（確保 100% 覆蓋）
    train_accounts = train_accounts | set(df_alert['acct'])
    
    X_train = df_features[df_features['acct'].isin(train_accounts)].copy()
    y_train = X_train['acct'].isin(df_alert['acct']).astype(int)
    
    X_test = df_features[df_features['acct'].isin(df_test['acct'])].copy()
    
    # 驗證警示帳戶使用情況
    alert_in_train = set(df_alert['acct']) & set(X_train['acct'])
    alert_not_in_train = set(df_alert['acct']) - set(X_train['acct'])
    
    print("\n" + "="*60)
    print("特徵工程完成")
    print("="*60)
    print(f"  訓練集: {len(X_train):,} 個帳戶")
    print(f"    - 警示帳戶: {y_train.sum():,} ({100*y_train.sum()/len(y_train):.2f}%)")
    print(f"    - 正常帳戶: {(~y_train.astype(bool)).sum():,}")
    print(f"  測試集: {len(X_test):,} 個帳戶")
    print(f"  總特徵數: {len(df_features.columns)-1:,}")
    
    print(f"\n警示帳戶使用情況:")
    print(f"  總警示帳戶: {len(df_alert):,}")
    print(f"  訓練集中: {len(alert_in_train):,} ({100*len(alert_in_train)/len(df_alert):.1f}%)")
    if alert_not_in_train:
        print(f"  ⚠️  未使用: {len(alert_not_in_train):,}")
    else:
        print(f"  ✓ 全部警示帳戶都已用於訓練")
    
    # ===== 類別不平衡分析 =====
    print("\n" + "="*60)
    print("⚠️  類別不平衡分析")
    print("="*60)
    n_positive = y_train.sum()
    n_negative = len(y_train) - n_positive
    imbalance_ratio = n_negative / n_positive
    
    print(f"  正類（警示）: {n_positive:,} ({100*n_positive/len(y_train):.3f}%)")
    print(f"  負類（正常）: {n_negative:,} ({100*n_negative/len(y_train):.3f}%)")
    print(f"  不平衡比例: 1:{imbalance_ratio:.1f}")
    
    if imbalance_ratio > 100:
        print(f"\n  ⚠️  嚴重不平衡！建議使用以下策略:")
        print(f"     1. 類別權重調整（已啟用）")
        print(f"     2. 調整決策閾值（threshold < 0.5）")
        print(f"     3. 使用 PR-AUC 作為評估指標")
        print(f"     4. 考慮 Undersampling（可選，見 apply_undersampling 函數）")
    elif imbalance_ratio > 10:
        print(f"\n  ⚠️  中度不平衡，建議使用類別權重和閾值調整")
    else:
        print(f"\n  ✓ 類別分佈尚可接受")
    
    return X_train, X_test, y_train


def apply_undersampling(X_train, y_train, ratio=10):
    """
    應用 Undersampling 來平衡訓練集
    
    Args:
        X_train: 訓練特徵
        y_train: 訓練標籤
        ratio: 負類/正類比例（例如 10 表示 10:1）
    
    Returns:
        X_resampled, y_resampled: 重採樣後的資料
    """
    from sklearn.utils import resample
    
    # 分離正負類
    positive_idx = y_train[y_train == 1].index
    negative_idx = y_train[y_train == 0].index
    
    n_positive = len(positive_idx)
    n_negative_target = int(n_positive * ratio)
    
    print(f"\n應用 Undersampling (比例 {ratio}:1):")
    print(f"  正類保留: {n_positive:,}")
    print(f"  負類採樣: {len(negative_idx):,} → {n_negative_target:,}")
    
    # 隨機採樣負類
    negative_sampled = resample(negative_idx, 
                                n_samples=n_negative_target, 
                                random_state=42, 
                                replace=False)
    
    # 合併
    balanced_idx = positive_idx.union(negative_sampled)
    X_resampled = X_train.loc[balanced_idx]
    y_resampled = y_train.loc[balanced_idx]
    
    print(f"  重採樣後: {len(y_resampled):,} 樣本 ({y_resampled.sum():,} 正類, {(~y_resampled.astype(bool)).sum():,} 負類)")
    
    return X_resampled, y_resampled


def AdvancedModeling(X_train, y_train, X_test, use_gpu=True, ensemble_method='weighted', 
                     use_undersampling=False, undersampling_ratio=150):
    """
    使用四種先進模型的 Ensemble
    
    根據文獻，以下模型在金融異常偵測表現優異：
    1. XGBoost / LightGBM - 梯度提升樹 (支援 GPU)
    2. Random Forest - 隨機森林
    3. CatBoost - 類別特徵優化 (支援 GPU)
    
    Args:
        X_train: 訓練特徵
        y_train: 訓練標籤
        X_test: 測試特徵
        use_gpu: 是否使用 GPU 加速 (預設 True)
        ensemble_method: 'weighted' 或 'voting' (預設 'weighted')
        use_undersampling: 是否使用 Undersampling (預設 False)
        undersampling_ratio: 負類/正類比例 (預設 10:1)
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    
    print("\n" + "="*60)
    print("開始訓練模型")
    print("="*60)
    
    # 可選：應用 Undersampling
    if use_undersampling:
        X_train, y_train = apply_undersampling(X_train, y_train, ratio=undersampling_ratio)
    
    # 檢測 GPU 可用性
    gpu_available = False
    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                gpu_available = True
                print(f"\n🚀 GPU 偵測成功！")
                print(f"   裝置: {torch.cuda.get_device_name(0)}")
                print(f"   記憶體: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            else:
                print("\n⚠️  未偵測到 CUDA GPU，使用 CPU 訓練")
        except ImportError:
            print("\n⚠️  PyTorch 未安裝，無法檢測 GPU")
    else:
        print("\n使用 CPU 訓練模式")
    
    print("="*60)
    
    # 準備特徵（排除無用欄位）
    exclude_cols = ['acct', 'acct_type']  # acct_type 在訓練/測試集中是常數，無學習價值
    feature_cols = [col for col in X_train.columns if col not in exclude_cols]
    X_train_features = X_train[feature_cols].copy()
    X_test_features = X_test[feature_cols].copy()
    
    print(f"\n特徵選擇:")
    print(f"  總欄位數: {len(X_train.columns)}")
    print(f"  排除: {exclude_cols}")
    print(f"  實際使用特徵: {len(feature_cols)}")
    
    # 驗證 acct_type 是否真的是常數
    if 'acct_type' in X_train.columns:
        train_types = X_train['acct_type'].unique()
        test_types = X_test['acct_type'].unique()
        print(f"  訓練集 acct_type 取值: {train_types}")
        print(f"  測試集 acct_type 取值: {test_types}")
        if len(train_types) == 1 and len(test_types) == 1:
            print(f"  ✓ 確認 acct_type 為常數特徵，已正確排除")
    
    # 確保所有欄位都是數值型態
    for col in feature_cols:
        if X_train_features[col].dtype == 'object':
            print(f"⚠️  警告: 欄位 '{col}' 是字串型態，嘗試轉換為數值")
            X_train_features[col] = pd.to_numeric(X_train_features[col], errors='coerce')
            X_test_features[col] = pd.to_numeric(X_test_features[col], errors='coerce')
    
    # 處理無效值
    X_train_features = X_train_features.replace([np.inf, -np.inf], 0).fillna(0)
    X_test_features = X_test_features.replace([np.inf, -np.inf], 0).fillna(0)
    
    # 標準化 (用於 Random Forest)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    X_test_scaled = scaler.transform(X_test_features)
    
    predictions = []
    
    # ===== Model 1: XGBoost =====
    try:
        import xgboost as xgb
        print("\n1. 訓練 XGBoost...")
        
        # 計算類別權重
        scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
        print(f"   類別權重: scale_pos_weight = {scale_pos_weight:.2f}")
        
        # GPU 設定 (XGBoost 3.1+ 使用 device 參數)
        xgb_params = {
            'n_estimators': 500,
            'max_depth': 8,
            'learning_rate': 0.03,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'random_state': 42,
            'n_jobs': -1,
            'tree_method': 'hist'
        }
        
        if gpu_available and use_gpu:
            print("   🚀 使用 GPU 加速")
            # XGBoost 3.1+ 使用 device='cuda' 或 device='cuda:0'
            xgb_version = tuple(map(int, xgb.__version__.split('.')[:2]))
            if xgb_version >= (3, 1):
                xgb_params['device'] = 'cuda:0'
            else:
                xgb_params['tree_method'] = 'gpu_hist'
                xgb_params['predictor'] = 'gpu_predictor'
        
        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(X_train_features, y_train)
        xgb_pred = xgb_model.predict_proba(X_test_features)[:, 1]
        predictions.append(('XGBoost', xgb_pred, 0.35, xgb_model))
        print("   ✓ 完成")
    except ImportError:
        print("   ⚠ XGBoost 未安裝，跳過")
    except Exception as e:
        print(f"   ⚠ XGBoost 訓練錯誤: {e}")
        print("   嘗試使用 CPU 模式...")
    
    # ===== Model 2: LightGBM =====
    try:
        import lightgbm as lgb
        print("\n2. 訓練 LightGBM...")
        
        # GPU 設定
        lgb_params = {
            'n_estimators': 500,
            'max_depth': 10,
            'learning_rate': 0.03,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1
        }
        
        if gpu_available and use_gpu:
            print("   🚀 使用 GPU 加速")
            lgb_params['device'] = 'gpu'
            lgb_params['gpu_platform_id'] = 0
            lgb_params['gpu_device_id'] = 0
        
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(X_train_features, y_train)
        lgb_pred = lgb_model.predict_proba(X_test_features)[:, 1]
        predictions.append(('LightGBM', lgb_pred, 0.30, lgb_model))
        print("   ✓ 完成")
    except ImportError:
        print("   ⚠ LightGBM 未安裝，跳過")
    except Exception as e:
        print(f"   ⚠ LightGBM GPU 訓練錯誤: {e}")
        print("   嘗試使用 CPU 模式...")
        try:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=500, max_depth=10, learning_rate=0.03,
                num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                class_weight='balanced', random_state=42, n_jobs=-1
            )
            lgb_model.fit(X_train_features, y_train)
            lgb_pred = lgb_model.predict_proba(X_test_features)[:, 1]
            predictions.append(('LightGBM', lgb_pred, 0.30, lgb_model))
            print("   ✓ CPU 模式完成")
        except Exception as e2:
            print(f"   ✗ LightGBM 完全失敗: {e2}")
    
    # ===== Model 3: CatBoost =====
    try:
        from catboost import CatBoostClassifier
        print("\n3. 訓練 CatBoost...")
        
        # GPU 設定
        cat_params = {
            'iterations': 500,
            'depth': 8,
            'learning_rate': 0.03,
            'auto_class_weights': 'Balanced',
            'random_state': 42,
            'verbose': False
        }
        
        if gpu_available and use_gpu:
            print("   🚀 使用 GPU 加速")
            cat_params['task_type'] = 'GPU'
            cat_params['devices'] = '0'
        
        cat_model = CatBoostClassifier(**cat_params)
        cat_model.fit(X_train_features, y_train)
        cat_pred = cat_model.predict_proba(X_test_features)[:, 1]
        predictions.append(('CatBoost', cat_pred, 0.25, cat_model))
        print("   ✓ 完成")
    except ImportError:
        print("   ⚠ CatBoost 未安裝，跳過")
    except Exception as e:
        print(f"   ⚠ CatBoost GPU 訓練錯誤: {e}")
        print("   嘗試使用 CPU 模式...")
        try:
            cat_model = CatBoostClassifier(
                iterations=500, depth=8, learning_rate=0.03,
                auto_class_weights='Balanced', random_state=42, verbose=False
            )
            cat_model.fit(X_train_features, y_train)
            cat_pred = cat_model.predict_proba(X_test_features)[:, 1]
            predictions.append(('CatBoost', cat_pred, 0.25, cat_model))
            print("   ✓ CPU 模式完成")
        except Exception as e2:
            print(f"   ✗ CatBoost 完全失敗: {e2}")
    
    # ===== Model 4: Random Forest (always available) =====
    print("\n4. 訓練 Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict_proba(X_test_scaled)[:, 1]
    predictions.append(('Random Forest', rf_pred, 0.10, rf_model))
    print("   ✓ 完成")
    
    # ===== Ensemble =====
    print("\n" + "="*60)
    print("組合模型預測")
    print("="*60)
    
    if len(predictions) == 0:
        raise RuntimeError("沒有可用的模型！")
    
    # 根據論文建議使用兩種 Ensemble 方法
    if ensemble_method == 'voting':
        # ===== Voting Ensemble (論文方法) =====
        print("\n使用 Voting Ensemble (論文推薦方法)")
        print("  策略: 多數表決 (Majority Voting)")
        
        # 獲取每個模型的二元預測
        voting_preds = []
        for name, pred, _, _ in predictions:
            binary_pred = (pred > 0.45).astype(int)
            voting_preds.append(binary_pred)
            print(f"  {name}: {binary_pred.sum()} 個警示帳戶")
        
        # 多數表決
        voting_array = np.array(voting_preds)
        y_pred = (voting_array.sum(axis=0) >= 3).astype(int)  # 至少3個模型同意 (4個模型的多數)
        
        print(f"\n最終預測 (至少3個模型同意):")
        print(f"  警示帳戶: {y_pred.sum():,} / {len(y_pred):,} ({100*y_pred.sum()/len(y_pred):.2f}%)")
        
    else:
        # ===== Weighted Ensemble =====
        print("\n使用 Weighted Ensemble")
        
        # 正規化權重
        total_weight = sum(w for _, _, w, _ in predictions)
        normalized_weights = [w / total_weight for _, _, w, _ in predictions]
        
        # 加權平均
        ensemble_pred = np.zeros(len(X_test))
        for i, (name, pred, _, _) in enumerate(predictions):
            weight = normalized_weights[i]
            ensemble_pred += weight * pred
            print(f"  {name}: 權重 {weight:.3f}")
        
        # 轉換為二元預測
        y_pred = (ensemble_pred > 0.44).astype(int)
        
        print(f"\n最終預測 (加權平均):")
        print(f"  警示帳戶: {y_pred.sum():,} / {len(y_pred):,} ({100*y_pred.sum()/len(y_pred):.2f}%)")
    
    # ===== 輸出機率值 (用於後續分析) =====
    if ensemble_method == 'weighted':
        # 計算加權平均機率
        ensemble_proba = np.zeros(len(X_test))
        for i, (name, pred, _, _) in enumerate(predictions):
            weight = normalized_weights[i]
            ensemble_proba += weight * pred
    else:
        # Voting 方法：使用投票比例作為機率
        ensemble_proba = voting_array.mean(axis=0)
    
    # 保存機率值供進階分析
    df_proba = pd.DataFrame({
        'acct': X_test['acct'].values,
        'probability': ensemble_proba,
        'label': y_pred
    })
    df_proba.to_csv('predictions_with_probability.csv', index=False)
    print(f"\n📊 機率值已儲存至: predictions_with_probability.csv")
    
    return y_pred


def OutputCSV(path, df_test, X_test, y_pred):
    """輸出預測結果"""
    df_pred = pd.DataFrame({
        'acct': X_test['acct'].values,
        'label': y_pred
    })
    
    df_out = df_test[['acct']].merge(df_pred, on='acct', how='left')
    df_out['label'] = df_out['label'].fillna(0).astype(int)
    df_out.to_csv(path, index=False)
    
    print(f"\n預測結果已儲存至: {path}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("WeirdFlows Advanced - 進階實作版本")
    print("結合論文方法 + 先進 ML 模型")
    print("="*60)
    
    # 設定
    dir_path = "初賽資料/"
    output_path = "weirdflows_advanced_predictions_4boost_v3_1111_th0.44_new_features78-2.csv"
    
    # 執行
    df_txn, df_alert, df_test = LoadCSV(dir_path)
    X_train, X_test, y_train = PreProcessing(df_txn, df_alert, df_test)
    
    # 使用 GPU 訓練 (如果可用)
    # ensemble_method 可選: 'weighted' 或 'voting' (論文推薦)
    y_pred = AdvancedModeling(X_train, y_train, X_test, use_gpu=True, ensemble_method='weighted')
    
    OutputCSV(output_path, df_test, X_test, y_pred)
    
    print("\n" + "="*60)
    print("✓ 完成！")
    print("="*60)
