"""
CNN模型训练模块 V6 - 最终优化版
基于 V7 架构改进：
1. 混合架构：标准卷积(保留纹理) + 深度可分离卷积 + 注意力机制
2. 修正数据增强：开启水平翻转
3. 优化的正则化策略
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.utils import class_weight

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


def channel_attention(input_tensor, ratio=8):
    """通道注意力机制 (辅助函数)"""
    channel = input_tensor.shape[-1]
    shared_layer_one = layers.Dense(channel // ratio, activation='relu', kernel_initializer='he_normal', use_bias=True, bias_initializer='zeros')
    shared_layer_two = layers.Dense(channel, kernel_initializer='he_normal', use_bias=True, bias_initializer='zeros')
    
    avg_pool = layers.GlobalAveragePooling2D()(input_tensor)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)
    
    max_pool = layers.GlobalMaxPooling2D()(input_tensor)
    max_pool = layers.Reshape((1, 1, channel))(max_pool)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)
    
    cbam_feature = layers.Add()([avg_pool, max_pool])
    cbam_feature = layers.Activation('sigmoid')(cbam_feature)
    
    return layers.multiply([input_tensor, cbam_feature])


def spatial_attention(input_tensor):
    """空间注意力机制 (辅助函数)"""
    avg_pool = layers.Lambda(lambda x: tf.reduce_mean(x, axis=3, keepdims=True))(input_tensor)
    max_pool = layers.Lambda(lambda x: tf.reduce_max(x, axis=3, keepdims=True))(input_tensor)
    concat = layers.Concatenate(axis=3)([avg_pool, max_pool])
    cbam_feature = layers.Conv2D(1, (7, 7), padding='same', activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(concat)
    
    return layers.multiply([input_tensor, cbam_feature])


def build_cnn_model():
    """
    构建CNN模型 - V6 (基于V7架构优化)
    策略：Standard Conv + Attention + Separable Conv
    """
    print("正在构建CNN模型 (V6 最终优化版)...")
    
    # 适度的正则化
    reg_l2 = regularizers.l2(1e-5)
    init = 'he_normal'
    
    # 显式定义输入层
    inputs = layers.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 1))
    
    # --- Block 1: 强特征提取 (Standard Conv) ---
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=reg_l2, kernel_initializer=init)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x) # 浅层用ReLU保持边缘特征
    
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=reg_l2, kernel_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # --- Block 2: 特征加深 + 通道注意力 (Standard Conv) ---
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=reg_l2, kernel_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=reg_l2, kernel_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    # 引入通道注意力：筛选重要的特征图
    x = channel_attention(x)
    x = layers.Dropout(0.3)(x)
    
    # --- Block 3: 高效计算 + 空间注意力 (Separable Conv) ---
    # 中层使用 SeparableConv 减少参数，防止过拟合
    x = layers.SeparableConv2D(256, (3, 3), padding='same', depthwise_initializer=init, pointwise_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('elu')(x) # 深层使用ELU，梯度传导更好
    
    x = layers.SeparableConv2D(256, (3, 3), padding='same', depthwise_initializer=init, pointwise_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('elu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    # 引入空间注意力：聚焦人脸五官关键区域
    x = spatial_attention(x)
    x = layers.Dropout(0.35)(x)
    
    # --- Block 4: 高维特征整合 (Standard Conv) ---
    x = layers.Conv2D(512, (3, 3), padding='same', kernel_regularizer=reg_l2, kernel_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.4)(x)
    
    # --- 全局池化与输出 ---
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(256, kernel_regularizer=reg_l2, kernel_initializer=init)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(config.NUM_CLASSES, activation='softmax', kernel_initializer=init)(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    
    # 编译模型：使用 Label Smoothing 防止过分自信
    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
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
    print("开始训练CNN模型 (V6 最终优化版)")
    print("=" * 60)

    # 文件路径设置为 V6
    model_path = os.path.join(config.MODEL_DIR, 'emotion_model_v6.h5')
    history_path = os.path.join(config.MODEL_DIR, 'emotion_model_v6_history.json')
    
    # 1. 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    
    # 2. 计算类别权重 (带有截断机制，防止少数类权重过大)
    print("正在计算类别权重...")
    y_train_flat = y_train.flatten() if y_train.ndim > 1 else y_train
    class_weights_array = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_flat),
        y=y_train_flat
    )
    # 限制最大权重为3.0，防止模型过度关注异常样本
    class_weights_array = np.clip(class_weights_array, 0.5, 3.0)
    class_weights_dict = dict(enumerate(class_weights_array))
    print(f"类别权重 (已优化): {class_weights_dict}")

    # 3. 转换标签
    y_train_cat = to_categorical(y_train, config.NUM_CLASSES)
    y_val_cat = to_categorical(y_val, config.NUM_CLASSES)
    y_test_cat = to_categorical(y_test, config.NUM_CLASSES)
    
    # 4. 数据增强 (修正了 V7 的问题，开启了 horizontal_flip)
    datagen = ImageDataGenerator(
        rotation_range=10,        # 适度旋转
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,     # 开启水平翻转！
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # 5. 构建模型
    model = build_cnn_model()
    
    # 6. 回调函数
    callback_list = [
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # 增加耐心值，让模型有时间跳出局部最优
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15, 
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # 7. 训练模型
    print("\n开始训练...")
    steps_per_epoch = len(X_train) // config.BATCH_SIZE
    
    # 建议至少 50-60 Epochs
    train_epochs = 60 
    
    history = model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=config.BATCH_SIZE),
        epochs=train_epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=(X_val, y_val_cat),
        class_weight=class_weights_dict,  # 传入权重
        callbacks=callback_list,
        verbose=1
    )
    
    # 8. 评估模型
    print("\n在测试集上评估模型...")
    model.load_weights(model_path) # 重新加载最佳权重
    test_loss, test_accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f}")
    
    # 9. 保存结果 (命名为 V6)
    save_training_history(history, history_path)
    plot_path = os.path.join(config.MODEL_DIR, 'training_history_v6.png')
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
    
    # 确保模型目录存在
    if not os.path.exists(config.MODEL_DIR):
        os.makedirs(config.MODEL_DIR)
        
    train_model()


if __name__ == '__main__':
    main()