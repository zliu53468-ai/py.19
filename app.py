from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import xgboost as xgb
import json
from datetime import datetime, timedelta
import random

app = Flask(__name__)
CORS(app)  # 允許前端跨域請求

# 全域變數儲存模型
models = {}
prediction_cache = {}

# 載入所有模型
def load_models():
    try:
        # 載入XGBoost模型
        models['xgb'] = xgb.Booster()
        models['xgb'].load_model('models/xgboost_model.json')
        
        # 載入隨機森林模型
        with open('models/random_forest.pkl', 'rb') as f:
            models['rf'] = pickle.load(f)
            
        # 載入LSTM模型
        models['lstm'] = load_model('models/lstm_model.h5')
        
        # 載入CNN模型
        models['cnn'] = load_model('models/cnn_model.h5')
        
        print("所有模型載入完成")
    except Exception as e:
        print(f"模型載入錯誤: {str(e)}")

# 檢測鬼打牆模式
def detect_stuck_pattern(history, min_history=8):
    """檢測是否陷入重複下注同一邊的模式"""
    if len(history) < min_history:
        return False, None
    
    recent = history[-min_history:]
    
    # 檢查是否全部都是同一邊
    if all(x == 'B' for x in recent):
        return True, 'B'
    if all(x == 'P' for x in recent):
        return True, 'P'
    
    # 檢查是否極度不平衡 (7/8 或 6/8)
    b_count = recent.count('B')
    p_count = recent.count('P')
    
    if b_count >= 6:  # 6/8 以上算鬼打牆
        return True, 'B'
    if p_count >= 6:
        return True, 'P'
    
    return False, None

# 序列轉換函數
def sequence_to_lstm_input(history, time_steps=10):
    """將歷史數據轉換為LSTM輸入格式"""
    seq = []
    for result in history[-time_steps:]:
        if result == 'B': 
            seq.append([1.0, 0.0, 0.0])  # B: [1,0,0]
        elif result == 'P': 
            seq.append([0.0, 1.0, 0.0])  # P: [0,1,0]
        else: 
            seq.append([0.0, 0.0, 1.0])  # T: [0,0,1]
    
    # 填充不足的時間步長
    while len(seq) < time_steps:
        seq.insert(0, [0.0, 0.0, 0.0])  # 用零向量填充
    
    return np.array(seq)

def sequence_to_cnn_input(history, length=20):
    """將歷史數據轉換為CNN輸入格式"""
    seq = []
    for result in history[-length:]:
        if result == 'B': 
            seq.append([1.0])  # B: 1
        elif result == 'P': 
            seq.append([0.0])  # P: 0
        else: 
            seq.append([0.5])  # T: 0.5
    
    # 填充不足的長度
    while len(seq) < length:
        seq.insert(0, [0.0])  # 用0填充
    
    return np.array(seq)

# 正確的牌路特徵提取函數
def extract_features(history):
    """多時間尺度特徵提取，正確解讀牌路"""
    if len(history) < 5:
        return get_default_features()
    
    # 多時間尺度分析
    last_3 = history[-3:] if len(history) >= 3 else history
    last_5 = history[-5:] if len(history) >= 5 else history
    last_10 = history[-10:] if len(history) >= 10 else history
    last_20 = history[-20:] if len(history) >= 20 else history
    
    features = []
    
    # 1. 多時間尺度概率特徵
    for period in [last_3, last_5, last_10, last_20]:
        b_prob = period.count('B') / len(period) if period else 0.33
        p_prob = period.count('P') / len(period) if period else 0.33
        t_prob = period.count('T') / len(period) if period else 0.34
        features.extend([b_prob, p_prob, t_prob])
    
    # 2. 模式識別特徵
    features.extend([
        detect_alternating_pattern(history),  # 莊閒交替強度
        detect_streak_pattern(history),       # 長龍強度
        detect_tie_cluster(history),          # 和局聚集
        get_recent_trend(history),            # 近期趨勢
        calculate_volatility(history)         # 波動率
    ])
    
    # 3. 統計特徵
    features.extend([
        len(history) / 100.0,                # 數據量標準化
        random.uniform(0.45, 0.55)           # 隨機性注入
    ])
    
    return features

def get_default_features():
    """默認特徵值"""
    return [0.33, 0.33, 0.34] * 4 + [0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5]

def detect_alternating_pattern(history):
    """檢測莊閒交替模式強度"""
    if len(history) < 4:
        return 0.5
    
    alternations = 0
    for i in range(1, min(8, len(history))):
        if (history[-i] in ['B','P'] and 
            history[-(i+1)] in ['B','P'] and 
            history[-i] != history[-(i+1)]):
            alternations += 1
    
    return alternations / min(7, len(history)-1)

def detect_streak_pattern(history):
    """檢測長龍模式強度"""
    if len(history) < 3:
        return 0.5
    
    current_streak = 1
    current_side = history[-1]
    
    for i in range(2, min(6, len(history)+1)):
        if history[-i] == current_side:
            current_streak += 1
        else:
            break
    
    return current_streak / 5.0  # 標準化到0-1

def detect_tie_cluster(history):
    """檢測和局聚集現象"""
    if len(history) < 5:
        return 0.0
    
    recent_ties = 0
    for i in range(1, min(6, len(history))):
        if history[-i] == 'T':
            recent_ties += 1
    
    return recent_ties / 5.0

def get_recent_trend(history):
    """獲取近期趨勢"""
    if len(history) < 4:
        return 0.5
    
    # 計算最近4手的趨勢
    recent = history[-4:]
    b_count = recent.count('B')
    p_count = recent.count('P')
    
    if b_count > p_count:
        return 0.8  # 莊家趨勢
    elif p_count > b_count:
        return 0.2  # 閒家趨勢
    else:
        return 0.5  # 平衡

def calculate_volatility(history):
    """計算波動率"""
    if len(history) < 3:
        return 0.5
    
    changes = 0
    for i in range(1, min(10, len(history))):
        if history[-i] != history[-(i+1)]:
            changes += 1
    
    return changes / min(9, len(history)-1)

# 預測結果處理函數 - 加入防鬼打牆機制
def process_xgb_prediction(prediction, history):
    """處理XGBoost預測結果並避免鬼打牆"""
    # 原始預測處理
    if isinstance(prediction, np.ndarray):
        if prediction.size == 3:
            probs = prediction[0] if prediction.ndim > 1 else prediction
        else:
            probs = np.exp(prediction) / np.sum(np.exp(prediction))
    else:
        prob_b = float(prediction)
        prob_p = 1.0 - prob_b
        prob_t = 0.0
        raw_result = {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}
    
    # 確保概率總和為1
    if 'probs' in locals():
        prob_b = float(probs[0]) if len(probs) > 0 else 0.33
        prob_p = float(probs[1]) if len(probs) > 1 else 0.33
        prob_t = float(probs[2]) if len(probs) > 2 else 0.34
        
        total = prob_b + prob_p + prob_t
        if total > 0:
            prob_b /= total
            prob_p /= total
            prob_t /= total
        
        raw_result = {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}
    
    # 防鬼打牆處理
    return avoid_stuck_prediction(raw_result, history)

def process_rf_prediction(prediction, history):
    """處理隨機森林預測結果"""
    if hasattr(prediction, 'shape') and prediction.shape[0] == 1:
        probs = prediction[0]
    else:
        probs = prediction
    
    prob_b = float(probs[0]) if len(probs) > 0 else 0.33
    prob_p = float(probs[1]) if len(probs) > 1 else 0.33
    prob_t = float(probs[2]) if len(probs) > 2 else 0.34
    
    raw_result = {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}
    return avoid_stuck_prediction(raw_result, history)

def process_lstm_prediction(prediction, history):
    """處理LSTM預測結果"""
    probs = prediction[0] if prediction.ndim > 1 else prediction
    
    prob_b = float(probs[0]) if len(probs) > 0 else 0.33
    prob_p = float(probs[1]) if len(probs) > 1 else 0.33
    prob_t = float(probs[2]) if len(probs) > 2 else 0.34
    
    exp_probs = np.exp([prob_b, prob_p, prob_t])
    total = np.sum(exp_probs)
    
    raw_result = {
        'probB': float(exp_probs[0] / total),
        'probP': float(exp_probs[1] / total),
        'probT': float(exp_probs[2] / total)
    }
    
    return avoid_stuck_prediction(raw_result, history)

def process_cnn_prediction(prediction, history):
    """處理CNN預測結果"""
    return process_lstm_prediction(prediction, history)

# 防鬼打牆核心函數
def avoid_stuck_prediction(raw_prediction, history):
    """避免預測結果陷入鬼打牆模式"""
    if len(history) < 8:  # 至少需要8手歷史才能檢測模式
        return raw_prediction
    
    is_stuck, stuck_side = detect_stuck_pattern(history)
    
    if not is_stuck:
        return raw_prediction
    
    # 如果檢測到鬼打牆，強制調整預測
    prob_b = raw_prediction['probB']
    prob_p = raw_prediction['probP']
    prob_t = raw_prediction['probT']
    
    if stuck_side == 'B' and prob_b > 0.6:
        # 莊家鬼打牆，降低莊家概率，提高閒家概率
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = max(0.4, prob_b - adjustment)
        new_prob_p = min(0.55, prob_p + adjustment * 0.8)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
        
    elif stuck_side == 'P' and prob_p > 0.6:
        # 閒家鬼打牆，降低閒家概率，提高莊家概率
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = min(0.55, prob_b + adjustment * 0.8)
        new_prob_p = max(0.4, prob_p - adjustment)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    
    else:
        return raw_prediction
    
    # 重新正規化
    total = new_prob_b + new_prob_p + new_prob_t
    return {
        'probB': new_prob_b / total,
        'probP': new_prob_p / total,
        'probT': new_prob_t / total
    }

# 處理不同模型的輸入格式
def prepare_input_data(history, model_type):
    """準備模型輸入數據"""
    if not history:
        if model_type in ['xgb', 'rf']:
            return xgb.DMatrix(np.array([get_default_features()]))
        else:
            return np.array([[[0.0, 0.0, 0.0]]])
    
    history = history[-100:]  # 只使用最近100條記錄
    
    if model_type == 'xgb':
        features = extract_features(history)
        return xgb.DMatrix(np.array([features]))
    
    elif model_type == 'rf':
        features = extract_features(history)
        return np.array([features])
    
    elif model_type == 'lstm':
        seq = sequence_to_lstm_input(history, time_steps=10)
        return seq.reshape(1, seq.shape[0], seq.shape[1])
    
    elif model_type == 'cnn':
        seq = sequence_to_cnn_input(history, length=20)
        return seq.reshape(1, seq.shape[0], seq.shape[1], 1)
    
    return None

# API路由 - 獲取預測
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        history = data.get('history', [])
        model_type = data.get('model_type', 'xgb')
        
        # 檢查快取
        cache_key = f"{model_type}_{'_'.join(history[-10:])}"
        if cache_key in prediction_cache:
            cached = prediction_cache[cache_key]
            if datetime.now() < cached['expiry']:
                return jsonify(cached['prediction'])
        
        # 準備輸入數據
        input_data = prepare_input_data(history, model_type)
        
        if input_data is None:
            return jsonify({'error': '無法準備輸入數據'})
        
        # 根據模型類型進行預測
        result = None
        if model_type == 'xgb' and 'xgb' in models:
            prediction = models['xgb'].predict(input_data)
            result = process_xgb_prediction(prediction, history)
        
        elif model_type == 'rf' and 'rf' in models:
            prediction = models['rf'].predict_proba(input_data)
            result = process_rf_prediction(prediction, history)
        
        elif model_type == 'lstm' and 'lstm' in models:
            prediction = models['lstm'].predict(input_data)
            result = process_lstm_prediction(prediction, history)
        
        elif model_type == 'cnn' and 'cnn' in models:
            prediction = models['cnn'].predict(input_data)
            result = process_cnn_prediction(prediction, history)
        
        else:
            return jsonify({'error': '模型未找到或未載入'})
        
        # 儲存到快取 (5分鐘過期)
        prediction_cache[cache_key] = {
            'prediction': result,
            'expiry': datetime.now() + timedelta(minutes=5)
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"預測錯誤: {str(e)}")
        return jsonify({'error': str(e)})

# 健康檢查路由
@app.route('/health', methods=['GET'])
def health_check():
    status = {
        'status': 'healthy', 
        'models_loaded': list(models.keys()),
        'timestamp': datetime.now().isoformat(),
        'anti_stuck': 'enabled',
        'feature_engineering': 'multi-scale'
    }
    return jsonify(status)

# 測試路由
@app.route('/test-features', methods=['POST'])
def test_features():
    """測試特徵提取功能"""
    try:
        data = request.json
        history = data.get('history', ['B','P','B','P','B','P','B','P'])
        features = extract_features(history)
        
        return jsonify({
            'history': history,
            'features': features,
            'feature_count': len(features),
            'alternating_pattern': detect_alternating_pattern(history),
            'streak_pattern': detect_streak_pattern(history),
            'tie_cluster': detect_tie_cluster(history),
            'trend': get_recent_trend(history),
            'volatility': calculate_volatility(history)
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("正在載入模型...")
    load_models()
    print("啟動Flask伺服器（多尺度特徵分析 + 防鬼打牆模式）...")
    app.run(host='0.0.0.0', port=5000, debug=True)