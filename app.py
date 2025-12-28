"""
Flask Web应用 - 表情识别系统
"""
import os
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import traceback

import config
from src.emotion_predictor import EmotionPredictor

# 创建Flask应用
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = config.UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大16MB

# 初始化预测器
predictor = None


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS


def generate_emotion_report(result, image_filename):
    """
    生成情绪分析报告
    
    Args:
        result: 预测结果
        image_filename: 图像文件名
        
    Returns:
        report: 报告字典
    """
    emotion = result['emotion_cn']
    confidence = result['confidence']
    
    # 情绪描述
    emotion_descriptions = {
        '愤怒': '您当前可能处于愤怒状态。建议深呼吸，冷静思考，避免冲动决策。',
        '厌恶': '您表现出厌恶的情绪。可能遇到了不愉快的事情，建议转移注意力。',
        '恐惧': '您似乎感到恐惧或焦虑。建议寻求支持，分享您的感受。',
        '开心': '您看起来很开心！保持这种积极的心态，继续享受美好时光。',
        '悲伤': '您可能感到悲伤。允许自己感受情绪，必要时寻求朋友或专业人士的帮助。',
        '惊讶': '您表现出惊讶的表情。这可能是遇到了意外的事情。',
        '中性': '您的表情比较平静中性。保持内心的平和也是一种很好的状态。'
    }
    
    # 情绪建议
    emotion_suggestions = {
        '愤怒': ['深呼吸放松', '暂时离开现场', '进行体育运动', '与信任的人交谈'],
        '厌恶': ['转移注意力', '做喜欢的事情', '听音乐放松', '改变环境'],
        '恐惧': ['正视恐惧源', '寻求支持', '练习放松技巧', '逐步面对'],
        '开心': ['分享快乐', '记录美好时刻', '感恩当下', '保持积极心态'],
        '悲伤': ['允许情绪释放', '寻求倾诉', '适度运动', '关注自我照顾'],
        '惊讶': ['理清思绪', '分析情况', '保持冷静', '适应变化'],
        '中性': ['保持平和', '观察内心', '享受当下', '适度放松']
    }
    
    # 获取前三个最可能的情绪
    sorted_emotions = sorted(
        result['probabilities_cn'].items(), 
        key=lambda x: x[1], 
        reverse=True
    )[:3]
    
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'image_filename': image_filename,
        'primary_emotion': emotion,
        'confidence': f"{confidence:.2%}",
        'description': emotion_descriptions.get(emotion, '无法识别情绪'),
        'suggestions': emotion_suggestions.get(emotion, []),
        'top_emotions': [
            {
                'emotion': em,
                'probability': f"{prob:.2%}"
            }
            for em, prob in sorted_emotions
        ],
        'all_probabilities': result['probabilities_cn'],
        'face_detected': result['face_detected']
    }
    
    return report


@app.route('/')
def index():
    """首页"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """预测接口"""
    global predictor
    
    # 检查是否有文件
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400
    
    file = request.files['file']
    
    # 检查文件名
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    # 检查文件类型
    if not allowed_file(file.filename):
        return jsonify({'error': '不支持的文件类型'}), 400
    
    try:
        # 保存文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 初始化预测器（如果还没有初始化）
        if predictor is None:
            if not os.path.exists(config.MODEL_PATH):
                return jsonify({
                    'error': '模型文件不存在，请先训练模型'
                }), 500
            predictor = EmotionPredictor()
        
        # 预测
        result = predictor.predict(filepath)
        
        # 生成报告
        report = generate_emotion_report(result, filename)
        
        # 返回结果
        return jsonify({
            'success': True,
            'result': result,
            'report': report,
            'image_url': f'/uploads/{filename}'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """返回上传的文件"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/model_info')
def model_info():
    """获取模型信息"""
    info = {
        'model_exists': os.path.exists(config.MODEL_PATH),
        'model_path': config.MODEL_PATH,
        'emotions': config.EMOTIONS_CN,
        'num_classes': config.NUM_CLASSES
    }
    
    # 如果存在训练历史，读取
    if os.path.exists(config.HISTORY_PATH):
        with open(config.HISTORY_PATH, 'r') as f:
            history = json.load(f)
            info['training_history'] = {
                'final_accuracy': history['accuracy'][-1],
                'final_val_accuracy': history['val_accuracy'][-1],
                'epochs': len(history['accuracy'])
            }
    
    return jsonify(info)


@app.errorhandler(413)
def request_entity_too_large(error):
    """文件过大错误处理"""
    return jsonify({'error': '文件太大，最大支持16MB'}), 413


@app.errorhandler(500)
def internal_error(error):
    """服务器错误处理"""
    return jsonify({'error': '服务器内部错误'}), 500


def main():
    """主函数"""
    print("=" * 60)
    print("表情识别系统 Web 应用")
    print("=" * 60)
    
    # 检查模型是否存在
    if not os.path.exists(config.MODEL_PATH):
        print("\n警告: 模型文件不存在!")
        print(f"模型路径: {config.MODEL_PATH}")
        print("请先运行以下命令训练模型:")
        print("  1. python src/data_preprocessing.py")
        print("  2. python src/model_training.py")
        print("\n系统将启动，但预测功能将不可用。")
    else:
        print(f"\n模型文件: {config.MODEL_PATH} ✓")
    
    print(f"\n启动 Web 服务器...")
    print(f"访问地址: http://localhost:{config.FLASK_PORT}")
    print(f"上传目录: {config.UPLOAD_DIR}")
    print("\n按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    # 启动应用
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG
    )

if __name__ == '__main__':
    main()
