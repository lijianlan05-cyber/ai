# 基于CNN的人脸表情识别情绪分析系统

## 项目简介

本项目基于FER-2013表情数据集，使用Keras搭建CNN模型，实现对人脸表情的识别和分类。系统能够识别7种常见表情：愤怒(Angry)、厌恶(Disgust)、恐惧(Fear)、开心(Happy)、悲伤(Sad)、惊讶(Surprise)、中性(Neutral)。

## 功能特点

- ✅ CNN深度学习模型训练
- ✅ 实时表情识别
- ✅ 图片上传识别
- ✅ 情绪分析报告生成
- ✅ 可视化训练过程
- ✅ Web界面交互

## 项目结构

```
   

CNN/
├── data/                      # 数据目录
│   ├── fer2013.csv           # FER-2013数据集
│   ├── train/                # 训练集
│   ├── test/                 # 测试集
│   └── validation/           # 验证集
├── models/                    # 模型保存目录
│   ├── emotion_model_v2.h5                 # 训练好的模型（V2）
│   ├── emotion_model_v2_history.json       # 训练历史（V2）
│   ├── emotion_model_v4_aggressive.h5      # 训练好的模型（V4 aggressive）
│   └── emotion_model_v4_aggressive_history.json # 训练历史（V4 aggressive）
├── uploads/                   # 用户上传图片目录
├── static/                    # 静态文件
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── main.js
├── templates/                 # HTML模板
│   └── index.html
├── src/                       # 源代码
│   ├── data_preprocessing_v2.py # 数据预处理（V2：适配已分割数据集）
│   ├── model_training_v2.py     # 模型训练（V2）
│   ├── model_training_v4_aggressive.py # 模型训练（V4 aggressive）
│   ├── model_evaluation.py   # 模型评估
│   └── emotion_predictor.py  # 表情预测器
├── app.py                     # Flask Web应用
├── config.py                  # 配置文件
├── requirements.txt           # 依赖包
└── README.md                  # 项目说明
```

## 安装步骤

### 1. 克隆项目

```bash
cd d:/course_work/artificial-intelligenceAI/CNN
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载FER-2013数据集

从Kaggle下载FER-2013数据集：
https://www.kaggle.com/datasets/msambare/fer2013

将`fer2013.csv`文件放入`data/`目录

## 使用方法

### 1. 数据预处理

```bash
python src/data_preprocessing_v2.py
```

这将处理FER-2013数据集并生成训练、验证和测试集。

### 2. 训练模型

```bash
python src/model_training_v2.py
```

训练过程会保存最佳模型到`models/emotion_model_v2.h5`

如需训练 V4 aggressive 版本：

```bash
python src/model_training_v4_aggressive.py
```

训练过程会保存最佳模型到`models/emotion_model_v4_aggressive.h5`

训练v6
python src/model_training_v6.py

运行时切换模型：
在 `config.py` 中修改 `MODEL_FILENAME` 即可（无需改其他代码）。

### 3. 评估模型

```bash
python src/model_evaluation.py
```

查看模型在测试集上的表现，生成混淆矩阵和分类报告。

### 4. 启动Web应用

```bash
python app.py
```

访问 http://localhost:5000 使用Web界面进行表情识别。

## 模型架构

- **输入层**: 48x48灰度图像
- **卷积层**: 4个卷积块，每块包含卷积、批归一化、激活和池化
- **全连接层**: 2个全连接层，使用Dropout防止过拟合
- **输出层**: 7个类别的Softmax分类

## 表情类别

0. Angry (愤怒)
1. Disgust (厌恶)
2. Fear (恐惧)
3. Happy (开心)
4. Sad (悲伤)
5. Surprise (惊讶)
6. Neutral (中性)

## 技术栈

- **深度学习框架**: TensorFlow 2.15 + Keras
- **Web框架**: Flask
- **前端**: HTML5 + CSS3 + JavaScript
- **数据处理**: NumPy, Pandas
- **图像处理**: OpenCV, Pillow
- **可视化**: Matplotlib, Seaborn

## 性能指标

训练完成后，模型在测试集上的预期性能：
- 准确率: ~65-70%
- 训练时间: 约30-60分钟（取决于硬件）

## 注意事项

1. 首次运行需要下载FER-2013数据集
2. 建议使用GPU加速训练
3. 模型训练需要较长时间，请耐心等待
4. 上传的图片最好是正面清晰的人脸照片

## 许可证

MIT License

## 作者

AI Course Project

## 更新日志

- v1.0.0 (2024-12): 初始版本发布
