"""
CNN模型训练模块 V2 - 改进版
包含数据增强、GAP层和正则化以防止过拟合
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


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


def build_cnn_model():
    """
    构建改进后的CNN模型
    改动点：加入L2正则化，使用GlobalAveragePooling代替Flatten
    """
    print("正在构建CNN模型 (改进版)...")
    
    # 定义L2正则化力度
    reg_l2 = regularizers.l2(1e-4)
    
    model = models.Sequential([
        # --- 第一个卷积块 ---
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=reg_l2, input_shape=(config.IMG_SIZE, config.IMG_SIZE, 1)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=reg_l2), # 增加深度
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.2), # 浅层Dropout较小
        
        # --- 第二个卷积块 ---
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.3),
        
        # --- 第三个卷积块 ---
        layers.Conv2D(256, (3, 3), padding='same', kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same', kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.4),
        
        # --- 第四个卷积块 ---
        layers.Conv2D(512, (3, 3), padding='same', kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.4),
        
        # --- 全局平均池化 (替代 Flatten) ---
        # GAP将每个特征图(512个)取平均值，直接将维度降为 (Batch, 512)
        # 极大减少了参数量，防止过拟合
        layers.GlobalAveragePooling2D(),
        
        # --- 全连接层 ---
        layers.Dense(512, kernel_regularizer=reg_l2),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        
        # --- 输出层 ---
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
    """绘制训练历史"""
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
    """保存训练历史到JSON文件"""
    history_dict = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }
    
    with open(filepath, 'w') as f:
        json.dump(history_dict, f, indent=4)


def train_model():
    """训练模型"""
    print("=" * 60)
    print("开始训练CNN模型 (数据增强版)")
    print("=" * 60)

    model_path = os.path.join(config.MODEL_DIR, 'emotion_model_v4_aggressive.h5')
    history_path = os.path.join(config.MODEL_DIR, 'emotion_model_v4_aggressive_history.json')
    
    # 1. 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    
    # 2. 转换标签为one-hot编码
    y_train_cat = to_categorical(y_train, config.NUM_CLASSES)
    y_val_cat = to_categorical(y_val, config.NUM_CLASSES)
    y_test_cat = to_categorical(y_test, config.NUM_CLASSES)
    
    # 3. 定义数据增强生成器 (关键改进点)
    # 这将在训练时实时产生变体图片，让训练集变相"无限大"
    datagen = ImageDataGenerator(
        rotation_range=20,      # 随机旋转 ±20度
        width_shift_range=0.1,  # 水平位移
        height_shift_range=0.1, # 垂直位移
        shear_range=0.1,        # 剪切变换
        zoom_range=0.1,         # 随机缩放
        horizontal_flip=True,   # 水平翻转
        fill_mode='nearest'     # 填充像素策略
    )
    
    # 注意：验证集不应进行增强，只用来评估
    
    # 4. 构建模型
    model = build_cnn_model()
    
    # 5. 设置回调函数
    callback_list = [
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # 增加早停的耐心值，因为加入了Dropout和增强，收敛会变慢
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # 6. 训练模型 (使用 flow 替代 fit)
    print("\n开始训练 (使用实时数据增强)...")
    # 计算 steps_per_epoch
    steps_per_epoch = len(X_train) // config.BATCH_SIZE
    
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=config.BATCH_SIZE),
        epochs=config.EPOCHS, # 建议在config中适当增加EPOCHS，比如增加到50
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val_cat),
        callbacks=callback_list,
        verbose=1
    )
    
    # 7. 评估模型
    print("\n在测试集上评估模型...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f}")
    
    # 8. 保存结果
    save_training_history(history, history_path)
    plot_path = os.path.join(config.MODEL_DIR, 'training_history_v4_aggressive.png')
    plot_training_history(history, plot_path)
    
    print("\n" + "=" * 60)
    print("模型训练完成!")
    print(f"模型已保存到: {model_path}")
    print("=" * 60)
    
    return model, history


def main():
    """主函数"""
    required_files = ['X_train.npy', 'X_val.npy', 'X_test.npy', 
                     'y_train.npy', 'y_val.npy', 'y_test.npy']
    
    for file in required_files:
        if not os.path.exists(os.path.join(config.DATA_DIR, file)):
            print(f"错误: 找不到文件 {file}，请先运行数据预处理。")
            return
    
    train_model()


if __name__ == '__main__':
    main()