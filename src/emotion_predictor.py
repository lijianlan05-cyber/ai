"""
表情预测器模块
"""
import os
import sys
import numpy as np
import cv2
from tensorflow import keras
from PIL import Image

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class EmotionPredictor:
    """表情预测器类"""
    
    def __init__(self, model_path=None):
        """
        初始化预测器
        
        Args:
            model_path: 模型路径，默认使用配置文件中的路径
        """
        if model_path is None:
            model_path = config.MODEL_PATH
        
        self.model_path = model_path
        self.model = None
        self.face_cascade = None
        
        # 加载模型
        self.load_model()
        
        # 加载人脸检测器
        self.load_face_detector()
    
    def load_model(self):
        """加载训练好的模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"找不到模型文件: {self.model_path}")
        
        print(f"正在加载模型: {self.model_path}")
        self.model = keras.models.load_model(self.model_path, compile=False)
        print("模型加载成功!")
    
    def load_face_detector(self):
        """加载人脸检测器"""
        # 使用OpenCV的Haar级联分类器
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("警告: 人脸检测器加载失败，将跳过人脸检测")
    
    def preprocess_image(self, image_path):
        """
        预处理图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            preprocessed_image: 预处理后的图像
            original_image: 原始图像（用于显示）
        """
        # 读取图像
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"无法读取图像: {image_path}")
        else:
            # 如果是PIL Image对象
            image = cv2.cvtColor(np.array(image_path), cv2.COLOR_RGB2BGR)
        
        original_image = image.copy()
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 检测人脸
        faces = []
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30)
            )
        
        # 如果检测到人脸，使用第一个人脸区域
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
        else:
            # 如果没有检测到人脸，使用整个图像
            face_roi = gray
        
        # 调整大小到48x48
        face_resized = cv2.resize(face_roi, (config.IMG_SIZE, config.IMG_SIZE))
        
        # 归一化
        face_normalized = face_resized / 255.0
        
        # 添加批次和通道维度
        face_processed = face_normalized.reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
        
        return face_processed, original_image, faces
    
    def predict(self, image_path):
        """
        预测图像的表情
        
        Args:
            image_path: 图像路径或PIL Image对象
            
        Returns:
            result: 预测结果字典
        """
        # 预处理图像
        processed_image, original_image, faces = self.preprocess_image(image_path)
        
        # 预测
        predictions = self.model.predict(processed_image, verbose=0)
        probabilities = predictions[0]
        
        # 获取预测类别
        predicted_class = np.argmax(probabilities)
        predicted_emotion = config.EMOTIONS[predicted_class]
        predicted_emotion_cn = config.EMOTIONS_CN[predicted_class]
        confidence = float(probabilities[predicted_class])
        
        # 构建结果
        result = {
            'emotion': predicted_emotion,
            'emotion_cn': predicted_emotion_cn,
            'confidence': confidence,
            'probabilities': {
                config.EMOTIONS[i]: float(probabilities[i]) 
                for i in range(config.NUM_CLASSES)
            },
            'probabilities_cn': {
                config.EMOTIONS_CN[i]: float(probabilities[i]) 
                for i in range(config.NUM_CLASSES)
            },
            'face_detected': len(faces) > 0,
            'num_faces': len(faces)
        }
        
        return result
    
    def predict_batch(self, image_paths):
        """
        批量预测
        
        Args:
            image_paths: 图像路径列表
            
        Returns:
            results: 预测结果列表
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results.append(result)
            except Exception as e:
                print(f"预测失败 {image_path}: {str(e)}")
                results.append(None)
        
        return results
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        可视化预测结果
        
        Args:
            image_path: 图像路径
            save_path: 保存路径
        """
        import matplotlib.pyplot as plt
        
        # 预测
        result = self.predict(image_path)
        
        # 读取原始图像
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = np.array(image_path)
        
        # 创建图表
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 显示图像
        axes[0].imshow(image)
        axes[0].axis('off')
        axes[0].set_title(
            f"预测: {result['emotion_cn']} ({result['emotion']})\n"
            f"置信度: {result['confidence']:.2%}",
            fontproperties='SimHei',
            fontsize=12
        )
        
        # 显示概率分布
        emotions = list(result['probabilities_cn'].keys())
        probs = list(result['probabilities_cn'].values())
        
        colors = ['red' if i == np.argmax(probs) else 'skyblue' 
                 for i in range(len(probs))]
        
        axes[1].barh(emotions, probs, color=colors)
        axes[1].set_xlabel('概率', fontproperties='SimHei')
        axes[1].set_title('表情概率分布', fontproperties='SimHei', fontsize=12)
        axes[1].set_xlim([0, 1])
        
        # 设置中文字体
        for label in axes[1].get_yticklabels():
            label.set_fontproperties('SimHei')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到: {save_path}")
        
        plt.show()


def main():
    """主函数 - 测试预测器"""
    print("=" * 60)
    print("表情预测器测试")
    print("=" * 60)
    
    # 创建预测器
    try:
        predictor = EmotionPredictor()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 model_training.py 训练模型")
        return
    
    # 测试预测（需要提供测试图像）
    test_image = input("\n请输入测试图像路径（或按Enter跳过）: ").strip()
    
    if test_image and os.path.exists(test_image):
        print(f"\n正在预测: {test_image}")
        result = predictor.predict(test_image)
        
        print("\n预测结果:")
        print(f"表情: {result['emotion_cn']} ({result['emotion']})")
        print(f"置信度: {result['confidence']:.2%}")
        print(f"检测到人脸: {'是' if result['face_detected'] else '否'}")
        
        print("\n所有表情的概率:")
        for emotion, prob in result['probabilities_cn'].items():
            print(f"  {emotion}: {prob:.2%}")
        
        # 可视化
        predictor.visualize_prediction(test_image)
    else:
        print("\n未提供测试图像，跳过预测测试")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
