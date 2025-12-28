"""
CNN模型训练模块 V2
适配已分割的数据集（包含独立的验证集）
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.utils import to_categorical

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_processed_data():
    """
    加载已处理的数据
    
    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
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


def build_cnn_model():
    """
    构建CNN模型
    
    Returns:
        model: Keras模型
    """
    print("正在构建CNN模型...")
    
    model = models.Sequential([
        # 第一个卷积块
        layers.Conv2D(64, (3, 3), padding='same', input_shape=(config.IMG_SIZE, config.IMG_SIZE, 1)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # 第二个卷积块
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # 第三个卷积块
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # 第四个卷积块
        layers.Conv2D(512, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # 全连接层
        layers.Flatten(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # 输出层
        layers.Dense(config.NUM_CLASSES, activation='softmax')
    ])
    
    # 编译模型
    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n模型架构:")
    model.summary()
    
    return model


def plot_training_history(history, save_path=None):
    """
    绘制训练历史
    
    Args:
        history: 训练历史对象
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 绘制准确率
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # 绘制损失
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"训练历史图表已保存到: {save_path}")
    
    plt.show()


def save_training_history(history, filepath):
    """
    保存训练历史到JSON文件
    
    Args:
        history: 训练历史对象
        filepath: 保存路径
    """
    history_dict = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }
    
    with open(filepath, 'w') as f:
        json.dump(history_dict, f, indent=4)
    
    print(f"训练历史已保存到: {filepath}")


def train_model():
    """训练模型"""
    print("=" * 60)
    print("开始训练CNN模型")
    print("=" * 60)

    model_path = os.path.join(config.MODEL_DIR, 'emotion_model_v2.h5')
    history_path = os.path.join(config.MODEL_DIR, 'emotion_model_v2_history.json')
    
    # 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    
    print(f"\n数据集大小:")
    print(f"训练集: {X_train.shape}")
    print(f"验证集: {X_val.shape}")
    print(f"测试集: {X_test.shape}")
    
    # 转换标签为one-hot编码
    y_train_cat = to_categorical(y_train, config.NUM_CLASSES)
    y_val_cat = to_categorical(y_val, config.NUM_CLASSES)
    y_test_cat = to_categorical(y_test, config.NUM_CLASSES)
    
    # 构建模型
    model = build_cnn_model()
    
    # 设置回调函数
    callback_list = [
        # 保存最佳模型
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        
        # 早停
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # 学习率衰减
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # 训练模型
    print("\n开始训练...")
    history = model.fit(
        X_train, y_train_cat,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_val, y_val_cat),
        callbacks=callback_list,
        verbose=1
    )
    
    # 评估模型
    print("\n在测试集上评估模型...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f}")
    
    # 保存训练历史
    save_training_history(history, history_path)
    
    # 绘制训练历史
    plot_path = os.path.join(config.MODEL_DIR, 'training_history_v2.png')
    plot_training_history(history, plot_path)
    
    print("\n" + "=" * 60)
    print("模型训练完成!")
    print(f"模型已保存到: {model_path}")
    print("=" * 60)
    
    return model, history


def main():
    """主函数"""
    # 检查是否存在处理后的数据
    required_files = ['X_train.npy', 'X_val.npy', 'X_test.npy', 
                     'y_train.npy', 'y_val.npy', 'y_test.npy']
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(config.DATA_DIR, file)):
            missing_files.append(file)
    
    if missing_files:
        print("错误: 找不到以下数据文件:")
        for file in missing_files:
            print(f"  - {file}")
        print("\n请先运行数据预处理:")
        print("  python src/data_preprocessing_v2.py")
        return
    
    # 训练模型
    train_model()


if __name__ == '__main__':
    main()
