"""
数据预处理模块 V2
适配已分割的FER-2013数据集（train/test/val文件夹格式）
"""
import os
import sys
import numpy as np
import pandas as pd
import cv2
from PIL import Image

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_images_from_folder(folder_path, emotion_label=None):
    """
    从文件夹加载图像
    
    Args:
        folder_path: 文件夹路径
        emotion_label: 表情标签（如果是按表情分类的文件夹）
        
    Returns:
        images: 图像数组
        labels: 标签数组
    """
    images = []
    labels = []
    
    if not os.path.exists(folder_path):
        print(f"警告: 文件夹不存在 {folder_path}")
        return np.array([]), np.array([])
    
    # 检查是否有子文件夹（按表情分类）
    subdirs = [d for d in os.listdir(folder_path) 
               if os.path.isdir(os.path.join(folder_path, d))]
    
    if subdirs:
        # 有子文件夹，按表情分类
        print(f"检测到表情子文件夹: {subdirs}")
        
        # 表情名称到标签的映射
        emotion_map = {
            'angry': 0,
            'disgust': 1,
            'fear': 2,
            'happy': 3,
            'sad': 4,
            'surprise': 5,
            'neutral': 6
        }
        
        for subdir in subdirs:
            subdir_path = os.path.join(folder_path, subdir)
            emotion_name = subdir.lower()
            
            if emotion_name in emotion_map:
                label = emotion_map[emotion_name]
                print(f"加载 {emotion_name} 表情...")
                
                for img_file in os.listdir(subdir_path):
                    img_path = os.path.join(subdir_path, img_file)
                    
                    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            # 读取图像
                            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                            
                            if img is not None:
                                # 调整大小到48x48
                                img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
                                images.append(img)
                                labels.append(label)
                        except Exception as e:
                            print(f"读取图像失败 {img_path}: {e}")
    else:
        # 没有子文件夹，直接读取图像
        print(f"直接从文件夹加载图像...")
        
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)
            
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    
                    if img is not None:
                        img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
                        images.append(img)
                        
                        if emotion_label is not None:
                            labels.append(emotion_label)
                except Exception as e:
                    print(f"读取图像失败 {img_path}: {e}")
    
    return np.array(images), np.array(labels)


def load_from_csv(csv_path):
    """
    从CSV文件加载数据
    
    Args:
        csv_path: CSV文件路径
        
    Returns:
        images: 图像数组
        labels: 标签数组
    """
    if not os.path.exists(csv_path):
        print(f"警告: CSV文件不存在 {csv_path}")
        return np.array([]), np.array([])
    
    print(f"从CSV加载数据: {csv_path}")
    df = pd.read_csv(csv_path)
    
    images = []
    labels = []
    
    # 检查CSV格式
    if 'pixels' in df.columns and 'emotion' in df.columns:
        # 原始FER-2013格式（像素字符串）
        print("检测到原始FER-2013格式（像素字符串）")
        
        for index, row in df.iterrows():
            if index % 1000 == 0:
                print(f"处理进度: {index}/{len(df)}")
            
            try:
                # 解析像素数据
                pixels = np.array(row['pixels'].split(), dtype='float32')
                image = pixels.reshape(config.IMG_SIZE, config.IMG_SIZE)
                
                images.append(image)
                labels.append(row['emotion'])
            except Exception as e:
                print(f"处理第{index}行失败: {e}")
    
    elif 'emotion' in df.columns and 'image' in df.columns:
        # 图像路径格式
        print("检测到图像路径格式")
        
        base_dir = os.path.dirname(csv_path)
        
        for index, row in df.iterrows():
            if index % 1000 == 0:
                print(f"处理进度: {index}/{len(df)}")
            
            try:
                img_path = os.path.join(base_dir, row['image'])
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is not None:
                    img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
                    images.append(img)
                    labels.append(row['emotion'])
            except Exception as e:
                print(f"处理第{index}行失败: {e}")
    
    return np.array(images), np.array(labels)


def load_fer2013_split_dataset(data_dir):
    """
    加载已分割的FER-2013数据集
    
    Args:
        data_dir: 数据目录路径
        
    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
    print("=" * 60)
    print("加载已分割的FER-2013数据集")
    print("=" * 60)
    
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    val_dir = os.path.join(data_dir, 'val')
    
    train_csv = os.path.join(data_dir, 'train.csv')
    test_csv = os.path.join(data_dir, 'test.csv')
    val_csv = os.path.join(data_dir, 'val.csv')
    
    # 优先尝试从文件夹加载
    print("\n1. 尝试从文件夹加载数据...")
    
    # 加载训练集
    print("\n加载训练集...")
    X_train, y_train = load_images_from_folder(train_dir)
    
    # 加载测试集
    print("\n加载测试集...")
    X_test, y_test = load_images_from_folder(test_dir)
    
    # 加载验证集
    print("\n加载验证集...")
    X_val, y_val = load_images_from_folder(val_dir)
    
    # 如果文件夹加载失败，尝试从CSV加载
    if len(X_train) == 0 and os.path.exists(train_csv):
        print("\n2. 文件夹为空，尝试从CSV加载...")
        X_train, y_train = load_from_csv(train_csv)
        X_test, y_test = load_from_csv(test_csv)
        X_val, y_val = load_from_csv(val_csv)
    
    # 检查数据
    if len(X_train) == 0:
        print("\n错误: 无法加载数据！")
        print("请确保数据目录包含以下之一：")
        print("  1. train/test/val 文件夹（包含按表情分类的子文件夹）")
        print("  2. train.csv/test.csv/val.csv 文件")
        return None, None, None, None, None, None
    
    print("\n" + "=" * 60)
    print("数据加载完成！")
    print("=" * 60)
    print(f"训练集: {len(X_train)} 张图像")
    print(f"验证集: {len(X_val)} 张图像")
    print(f"测试集: {len(X_test)} 张图像")
    print(f"总计: {len(X_train) + len(X_val) + len(X_test)} 张图像")
    
    # 归一化
    print("\n归一化图像数据...")
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    X_val = X_val.astype('float32') / 255.0
    
    # 添加通道维度
    X_train = X_train.reshape(X_train.shape[0], config.IMG_SIZE, config.IMG_SIZE, 1)
    X_test = X_test.reshape(X_test.shape[0], config.IMG_SIZE, config.IMG_SIZE, 1)
    X_val = X_val.reshape(X_val.shape[0], config.IMG_SIZE, config.IMG_SIZE, 1)
    
    print(f"\n最终数据形状:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
    
    # 显示标签分布
    print("\n训练集标签分布:")
    unique, counts = np.unique(y_train, return_counts=True)
    for label, count in zip(unique, counts):
        emotion_name = config.EMOTIONS_CN.get(label, f"未知({label})")
        print(f"  {emotion_name}: {count} 张")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    保存处理后的数据
    """
    print("\n正在保存处理后的数据...")
    
    np.save(os.path.join(config.DATA_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(config.DATA_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(config.DATA_DIR, 'X_val.npy'), X_val)
    np.save(os.path.join(config.DATA_DIR, 'y_val.npy'), y_val)
    np.save(os.path.join(config.DATA_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(config.DATA_DIR, 'y_test.npy'), y_test)
    
    print("数据保存完成!")
    print(f"保存位置: {config.DATA_DIR}")


def load_processed_data():
    """加载已处理的数据"""
    print("正在加载已处理的数据...")

    X_train = np.load(os.path.join(config.DATA_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(config.DATA_DIR, 'y_train.npy'))
    X_val = np.load(os.path.join(config.DATA_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(config.DATA_DIR, 'y_val.npy'))
    X_test = np.load(os.path.join(config.DATA_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(config.DATA_DIR, 'y_test.npy'))

    print(f"训练集: {X_train.shape}, {y_train.shape}")
    print(f"验证集: {X_val.shape}, {y_val.shape}")
    print(f"测试集: {X_test.shape}, {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    """主函数"""
    print("=" * 60)
    print("FER-2013 数据预处理 V2")
    print("适配已分割的数据集格式")
    print("=" * 60)
    
    # 加载数据
    result = load_fer2013_split_dataset(config.DATA_DIR)
    
    if result[0] is None:
        return
    
    X_train, y_train, X_val, y_val, X_test, y_test = result
    
    # 保存处理后的数据
    save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test)
    
    print("\n" + "=" * 60)
    print("数据预处理完成!")
    print("=" * 60)
    print("\n下一步: 运行模型训练")
    print("命令: python src/model_training_v2.py")


if __name__ == '__main__':
    main()
