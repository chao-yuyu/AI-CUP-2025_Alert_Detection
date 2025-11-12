"""
GPU 檢測與環境檢查腳本
檢查您的系統是否支援 GPU 加速訓練
"""

import sys

def check_gpu_support():
    """檢查 GPU 支援狀態"""
    
    print("="*60)
    print("GPU 環境檢測")
    print("="*60)
    
    results = {
        'pytorch': False,
        'cuda': False,
        'xgboost': False,
        'lightgbm': False,
        'catboost': False
    }
    
    # 檢查 PyTorch 和 CUDA
    print("\n1. 檢查 PyTorch 和 CUDA...")
    try:
        import torch
        results['pytorch'] = True
        print("   ✓ PyTorch 已安裝")
        print(f"     版本: {torch.__version__}")
        
        if torch.cuda.is_available():
            results['cuda'] = True
            print("   ✓ CUDA 可用")
            print(f"     裝置數量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"     GPU {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"       記憶體: {props.total_memory / 1e9:.2f} GB")
                print(f"       計算能力: {props.major}.{props.minor}")
        else:
            print("   ⚠ CUDA 不可用 (CPU 模式)")
    except ImportError:
        print("   ✗ PyTorch 未安裝")
        print("     安裝: pip install torch")
    
    # 檢查 XGBoost
    print("\n2. 檢查 XGBoost...")
    try:
        import xgboost as xgb
        results['xgboost'] = True
        print("   ✓ XGBoost 已安裝")
        print(f"     版本: {xgb.__version__}")
        
        # 測試 GPU 支援
        if results['cuda']:
            try:
                import numpy as np
                X = np.random.rand(100, 10)
                y = np.random.randint(0, 2, 100)
                dtrain = xgb.DMatrix(X, label=y)
                
                # XGBoost 3.1+ 使用 device 參數而非 gpu_id
                xgb_version = tuple(map(int, xgb.__version__.split('.')[:2]))
                if xgb_version >= (3, 1):
                    params = {'tree_method': 'hist', 'device': 'cuda:0'}
                else:
                    params = {'tree_method': 'gpu_hist', 'gpu_id': 0}
                
                xgb.train(params, dtrain, num_boost_round=1, verbose_eval=False)
                print("   ✓ XGBoost GPU 支援正常")
            except Exception as e:
                print(f"   ⚠ XGBoost GPU 不可用: {str(e)[:100]}")
    except ImportError:
        print("   ✗ XGBoost 未安裝")
        print("     安裝: pip install xgboost")
    
    # 檢查 LightGBM
    print("\n3. 檢查 LightGBM...")
    try:
        import lightgbm as lgb
        results['lightgbm'] = True
        print("   ✓ LightGBM 已安裝")
        print(f"     版本: {lgb.__version__}")
        
        # 檢查 GPU 支援
        if results['cuda']:
            try:
                import numpy as np
                X = np.random.rand(100, 10)
                y = np.random.randint(0, 2, 100)
                train_data = lgb.Dataset(X, label=y)
                params = {'device': 'gpu', 'gpu_platform_id': 0, 'gpu_device_id': 0}
                lgb.train(params, train_data, num_boost_round=1, verbose_eval=False)
                print("   ✓ LightGBM GPU 支援正常")
            except Exception as e:
                print(f"   ⚠ LightGBM GPU 不可用: {e}")
                print("     重新安裝 GPU 版本:")
                print("     pip install lightgbm --config-settings=cmake.define.USE_GPU=ON")
    except ImportError:
        print("   ✗ LightGBM 未安裝")
        print("     安裝: pip install lightgbm")
    
    # 檢查 CatBoost
    print("\n4. 檢查 CatBoost...")
    try:
        from catboost import CatBoostClassifier
        results['catboost'] = True
        print("   ✓ CatBoost 已安裝")
        import catboost
        print(f"     版本: {catboost.__version__}")
        
        # 測試 GPU 支援
        if results['cuda']:
            try:
                import numpy as np
                X = np.random.rand(100, 10)
                y = np.random.randint(0, 2, 100)
                model = CatBoostClassifier(
                    iterations=1,
                    task_type='GPU',
                    devices='0',
                    verbose=False
                )
                model.fit(X, y)
                print("   ✓ CatBoost GPU 支援正常")
            except Exception as e:
                print(f"   ⚠ CatBoost GPU 不可用: {e}")
    except ImportError:
        print("   ✗ CatBoost 未安裝")
        print("     安裝: pip install catboost")
    
    # 總結
    print("\n" + "="*60)
    print("檢測總結")
    print("="*60)
    
    if results['cuda']:
        print("✓ 您的系統支援 GPU 加速！")
        print("\n可用的 GPU 加速模型:")
        if results['xgboost']:
            print("  ✓ XGBoost")
        if results['lightgbm']:
            print("  ✓ LightGBM")
        if results['catboost']:
            print("  ✓ CatBoost")
        
        print("\n執行訓練:")
        print("  python WeirdFlows_Advanced.py")
        print("\n預期加速: 3-8 倍")
    else:
        print("⚠ 未偵測到 GPU，將使用 CPU 訓練")
        print("\n如果您有 NVIDIA GPU:")
        print("  1. 確認已安裝 NVIDIA 驅動")
        print("  2. 安裝 CUDA Toolkit")
        print("  3. 安裝 PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cu118")
        print("  4. 重新運行此腳本")
        
    print("\n詳細說明請參考: GPU_TRAINING_GUIDE.md")
    print("="*60)
    
    return results


def check_system_info():
    """檢查系統資訊"""
    print("\n系統資訊:")
    print("-"*60)
    
    import platform
    print(f"作業系統: {platform.system()} {platform.release()}")
    print(f"Python 版本: {sys.version}")
    
    try:
        import psutil
        print(f"CPU 核心數: {psutil.cpu_count(logical=False)} 實體 / {psutil.cpu_count(logical=True)} 邏輯")
        print(f"記憶體: {psutil.virtual_memory().total / 1e9:.2f} GB")
    except ImportError:
        print("(安裝 psutil 以顯示更多資訊: pip install psutil)")
    
    print("-"*60)


def main():
    """主程式"""
    check_system_info()
    results = check_gpu_support()
    
    # 返回狀態碼
    if results['cuda']:
        return 0  # 有 GPU
    else:
        return 1  # 無 GPU


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
