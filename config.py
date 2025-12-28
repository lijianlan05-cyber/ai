"""
配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据目录
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
FER2013_CSV = os.path.join(DATA_DIR, 'fer2013.csv')

# 模型目录
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_FILENAME = 'emotion_model_v6.h5'
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)
HISTORY_PATH = os.path.join(
    MODEL_DIR,
    f"{os.path.splitext(MODEL_FILENAME)[0]}_history.json"
)

# 上传目录
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')

# 图像参数
IMG_SIZE = 48
IMG_CHANNELS = 1  # 灰度图

# 表情类别
EMOTIONS = {
    0: 'Angry',      # 愤怒
    1: 'Disgust',    # 厌恶
    2: 'Fear',       # 恐惧
    3: 'Happy',      # 开心
    4: 'Sad',        # 悲伤
    5: 'Surprise',   # 惊讶
    6: 'Neutral'     # 中性
}

EMOTIONS_CN = {
    0: '愤怒',
    1: '厌恶',
    2: '恐惧',
    3: '开心',
    4: '悲伤',
    5: '惊讶',
    6: '中性'
}

NUM_CLASSES = len(EMOTIONS)

# 训练参数
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Flask配置
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# 创建必要的目录
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)
