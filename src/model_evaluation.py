"""
模型评估模块
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.data_preprocessing_v2 import load_processed_data


def load_model(model_path):
    """
    加载训练好的模型
    
    Args:
        model_path: 模型路径
        
    Returns:
        model: Keras模型
    """
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        print("请先运行 model_training.py 训练模型")
        return None
    
    print(f"正在加载模型: {model_path}")
    model = keras.models.load_model(model_path)
    print("模型加载成功!")
    
    return model


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        save_path: 保存路径
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=list(config.EMOTIONS_CN.values()),
        yticklabels=list(config.EMOTIONS_CN.values())
    )
    plt.title('混淆矩阵', fontsize=16, fontproperties='SimHei')
    plt.ylabel('真实标签', fontsize=12, fontproperties='SimHei')
    plt.xlabel('预测标签', fontsize=12, fontproperties='SimHei')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")
    
    plt.show()


def plot_emotion_distribution(y_true, y_pred, save_path=None):
    """
    绘制表情分布对比图
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 真实分布
    unique, counts = np.unique(y_true, return_counts=True)
    axes[0].bar(range(len(unique)), counts, color='skyblue')
    axes[0].set_xticks(range(len(unique)))
    axes[0].set_xticklabels([config.EMOTIONS_CN[i] for i in unique], 
                            fontproperties='SimHei')
    axes[0].set_title('真实表情分布', fontsize=14, fontproperties='SimHei')
    axes[0].set_ylabel('数量', fontproperties='SimHei')
    axes[0].grid(axis='y', alpha=0.3)
    
    # 预测分布
    unique, counts = np.unique(y_pred, return_counts=True)
    axes[1].bar(range(len(unique)), counts, color='lightcoral')
    axes[1].set_xticks(range(len(unique)))
    axes[1].set_xticklabels([config.EMOTIONS_CN[i] for i in unique], 
                            fontproperties='SimHei')
    axes[1].set_title('预测表情分布', fontsize=14, fontproperties='SimHei')
    axes[1].set_ylabel('数量', fontproperties='SimHei')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"表情分布图已保存到: {save_path}")
    
    plt.show()


def plot_sample_predictions(X_test, y_true, y_pred, num_samples=16):
    """
    绘制样本预测结果
    
    Args:
        X_test: 测试图像
        y_true: 真实标签
        y_pred: 预测标签
        num_samples: 显示样本数量
    """
    # 随机选择样本
    indices = np.random.choice(len(X_test), num_samples, replace=False)
    
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        image = X_test[idx].reshape(config.IMG_SIZE, config.IMG_SIZE)
        true_label = config.EMOTIONS_CN[y_true[idx]]
        pred_label = config.EMOTIONS_CN[y_pred[idx]]
        
        axes[i].imshow(image, cmap='gray')
        axes[i].axis('off')
        
        # 设置标题颜色（正确为绿色，错误为红色）
        color = 'green' if y_true[idx] == y_pred[idx] else 'red'
        axes[i].set_title(f'真实: {true_label}\n预测: {pred_label}', 
                         fontproperties='SimHei', color=color, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.MODEL_DIR, 'sample_predictions.png'), 
                dpi=300, bbox_inches='tight')
    print(f"样本预测图已保存")
    plt.show()


def evaluate_model():
    """评估模型"""
    print("=" * 60)
    print("模型评估")
    print("=" * 60)
    
    # 加载模型
    model = load_model(config.MODEL_PATH)
    if model is None:
        return
    
    # 加载测试数据
    print("\n正在加载测试数据...")
    _, _, _, _, X_test, y_test = load_processed_data()
    
    # 转换标签
    y_test_cat = to_categorical(y_test, config.NUM_CLASSES)
    
    # 评估模型
    print("\n正在评估模型...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f}")
    
    # 预测
    print("\n正在进行预测...")
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # 分类报告
    print("\n分类报告:")
    print("=" * 60)
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=list(config.EMOTIONS.values()),
        digits=4
    )
    print(report)
    
    # 保存分类报告
    report_path = os.path.join(config.MODEL_DIR, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("分类报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"测试集损失: {test_loss:.4f}\n")
        f.write(f"测试集准确率: {test_accuracy:.4f}\n\n")
        f.write(report)
    print(f"\n分类报告已保存到: {report_path}")
    
    # 绘制混淆矩阵
    print("\n正在绘制混淆矩阵...")
    cm_path = os.path.join(config.MODEL_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, cm_path)
    
    # 绘制表情分布
    print("\n正在绘制表情分布...")
    dist_path = os.path.join(config.MODEL_DIR, 'emotion_distribution.png')
    plot_emotion_distribution(y_test, y_pred, dist_path)
    
    # 绘制样本预测
    print("\n正在绘制样本预测...")
    plot_sample_predictions(X_test, y_test, y_pred)
    
    # 计算每个类别的准确率
    print("\n每个表情类别的准确率:")
    print("=" * 60)
    for i in range(config.NUM_CLASSES):
        mask = y_test == i
        if mask.sum() > 0:
            acc = (y_pred[mask] == y_test[mask]).mean()
            print(f"{config.EMOTIONS_CN[i]:6s}: {acc:.4f} ({mask.sum()} 个样本)")
    
    print("\n" + "=" * 60)
    print("模型评估完成!")
    print("=" * 60)


def main():
    """主函数"""
    evaluate_model()


if __name__ == '__main__':
    main()
