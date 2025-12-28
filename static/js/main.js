// 全局变量
let currentFile = null;
let currentResult = null;

// 情绪图标映射
const emotionIcons = {
    '愤怒': '😠',
    '厌恶': '🤢',
    '恐惧': '😨',
    '开心': '😊',
    '悲伤': '😢',
    '惊讶': '😲',
    '中性': '😐'
};

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

// 初始化应用
function initializeApp() {
    // 文件选择事件
    const fileInput = document.getElementById('fileInput');
    fileInput.addEventListener('change', handleFileSelect);
    
    // 拖放上传
    const uploadBox = document.getElementById('uploadBox');
    uploadBox.addEventListener('dragover', handleDragOver);
    uploadBox.addEventListener('drop', handleDrop);
    
    // 获取模型信息
    fetchModelInfo();
}

// 获取模型信息
async function fetchModelInfo() {
    try {
        const response = await fetch('/api/model_info');
        const info = await response.json();
        
        if (!info.model_exists) {
            showError('模型文件不存在，请先训练模型');
        }
    } catch (error) {
        console.error('获取模型信息失败:', error);
    }
}

// 处理文件选择
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        processFile(file);
    }
}

// 处理拖放
function handleDragOver(event) {
    event.preventDefault();
    event.stopPropagation();
}

function handleDrop(event) {
    event.preventDefault();
    event.stopPropagation();
    
    const file = event.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        processFile(file);
    } else {
        showError('请上传图片文件');
    }
}

// 处理文件
function processFile(file) {
    // 检查文件大小（16MB）
    if (file.size > 16 * 1024 * 1024) {
        showError('文件太大，最大支持16MB');
        return;
    }
    
    // 检查文件类型
    if (!file.type.startsWith('image/')) {
        showError('请上传图片文件');
        return;
    }
    
    currentFile = file;
    
    // 显示预览
    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById('previewImage').src = e.target.result;
        document.getElementById('uploadBox').style.display = 'none';
        document.getElementById('previewSection').style.display = 'block';
        hideError();
    };
    reader.readAsDataURL(file);
}

// 分析情绪
async function analyzeEmotion() {
    if (!currentFile) {
        showError('请先选择图片');
        return;
    }
    
    // 显示加载动画
    document.getElementById('previewSection').style.display = 'none';
    document.getElementById('loading').style.display = 'block';
    document.getElementById('resultSection').style.display = 'none';
    hideError();
    
    // 创建表单数据
    const formData = new FormData();
    formData.append('file', currentFile);
    
    try {
        // 发送请求
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            currentResult = data;
            displayResult(data);
        } else {
            showError(data.error || '分析失败，请重试');
            document.getElementById('loading').style.display = 'none';
            document.getElementById('previewSection').style.display = 'block';
        }
    } catch (error) {
        console.error('分析失败:', error);
        showError('网络错误，请检查服务器是否运行');
        document.getElementById('loading').style.display = 'none';
        document.getElementById('previewSection').style.display = 'block';
    }
}

// 显示结果
function displayResult(data) {
    const { result, report } = data;
    
    // 隐藏加载动画
    document.getElementById('loading').style.display = 'none';
    
    // 显示结果区域
    document.getElementById('resultSection').style.display = 'block';
    
    // 显示主要情绪
    const emotionIcon = emotionIcons[result.emotion_cn] || '😊';
    document.getElementById('emotionIcon').textContent = emotionIcon;
    document.getElementById('emotionName').textContent = result.emotion_cn;
    document.getElementById('confidence').textContent = report.confidence;
    
    // 显示报告信息
    document.getElementById('reportTime').textContent = report.timestamp;
    document.getElementById('reportEmotion').textContent = report.primary_emotion;
    document.getElementById('reportDescription').textContent = report.description;
    document.getElementById('faceDetected').textContent = report.face_detected ? '✓ 检测到人脸' : '✗ 未检测到人脸';
    
    // 显示概率分布
    displayProbabilities(report.all_probabilities);
    
    // 显示建议
    displaySuggestions(report.suggestions);
    
    // 滚动到结果区域
    document.getElementById('resultSection').scrollIntoView({ behavior: 'smooth' });
}

// 显示概率分布
function displayProbabilities(probabilities) {
    const container = document.getElementById('probabilityBars');
    container.innerHTML = '';
    
    // 按概率排序
    const sorted = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    
    sorted.forEach(([emotion, probability]) => {
        const percentage = (probability * 100).toFixed(1);
        
        const barDiv = document.createElement('div');
        barDiv.className = 'probability-bar';
        
        barDiv.innerHTML = `
            <div class="probability-label">
                <span class="probability-label-name">${emotion}</span>
                <span class="probability-label-value">${percentage}%</span>
            </div>
            <div class="probability-bar-container">
                <div class="probability-bar-fill" style="width: ${percentage}%"></div>
            </div>
        `;
        
        container.appendChild(barDiv);
    });
}

// 显示建议
function displaySuggestions(suggestions) {
    const list = document.getElementById('suggestionsList');
    list.innerHTML = '';
    
    suggestions.forEach(suggestion => {
        const li = document.createElement('li');
        li.textContent = suggestion;
        list.appendChild(li);
    });
}

// 重置上传
function resetUpload() {
    currentFile = null;
    currentResult = null;
    
    document.getElementById('fileInput').value = '';
    document.getElementById('uploadBox').style.display = 'block';
    document.getElementById('previewSection').style.display = 'none';
    document.getElementById('resultSection').style.display = 'none';
    document.getElementById('loading').style.display = 'none';
    hideError();
    
    // 滚动到顶部
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// 下载报告
function downloadReport() {
    if (!currentResult) {
        showError('没有可下载的报告');
        return;
    }
    
    const { report } = currentResult;
    
    // 生成报告文本
    let reportText = '=' .repeat(60) + '\n';
    reportText += '人脸表情识别情绪分析报告\n';
    reportText += '=' .repeat(60) + '\n\n';
    reportText += `分析时间: ${report.timestamp}\n`;
    reportText += `图片文件: ${report.image_filename}\n\n`;
    reportText += `主要情绪: ${report.primary_emotion}\n`;
    reportText += `置信度: ${report.confidence}\n`;
    reportText += `人脸检测: ${report.face_detected ? '是' : '否'}\n\n`;
    reportText += `情绪描述:\n${report.description}\n\n`;
    reportText += `情绪调节建议:\n`;
    report.suggestions.forEach((suggestion, index) => {
        reportText += `${index + 1}. ${suggestion}\n`;
    });
    reportText += `\n表情概率分布:\n`;
    reportText += '-'.repeat(60) + '\n';
    Object.entries(report.all_probabilities).forEach(([emotion, prob]) => {
        const percentage = (prob * 100).toFixed(2);
        const bar = '█'.repeat(Math.round(prob * 50));
        reportText += `${emotion.padEnd(10)} ${percentage.padStart(6)}% ${bar}\n`;
    });
    reportText += '-'.repeat(60) + '\n\n';
    reportText += '=' .repeat(60) + '\n';
    reportText += '报告生成完成\n';
    reportText += '基于 FER-2013 数据集 | CNN 深度学习模型\n';
    reportText += '=' .repeat(60) + '\n';
    
    // 创建下载链接
    const blob = new Blob([reportText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `emotion_report_${report.timestamp.replace(/[:\s]/g, '_')}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// 显示错误
function showError(message) {
    const errorDiv = document.getElementById('errorMessage');
    const errorText = document.getElementById('errorText');
    errorText.textContent = message;
    errorDiv.style.display = 'block';
    
    // 3秒后自动隐藏
    setTimeout(hideError, 5000);
}

// 隐藏错误
function hideError() {
    document.getElementById('errorMessage').style.display = 'none';
}
