# VAD 音频流录制系统

一个基于 Silero VAD 的实时音频流录制系统，支持语音活动检测、延迟统计和 WAV 文件保存。

## 功能特性

- **实时语音活动检测 (VAD)**: 使用 Silero VAD 模型自动检测语音片段
- **WebSocket 通信**: 低延迟的音频数据传输
- **延迟统计**: 实时计算和展示延迟数据（均值、标准差、P50/P95/P99 等）
- **按语音段保存**: 每次检测到 `SPEECH_END` 时保存为独立的 WAV 文件
- **浏览器端 VAD**: 在前端执行 VAD，减少不必要的网络传输

## 项目结构

```
vad3/
├── main.py              # FastAPI 主服务
├── audio_recorder.py    # 音频录制模块（WAV 转换）
├── latency_stats.py     # 延迟统计模块
├── download_model.py    # VAD 模型下载脚本
├── requirements.txt     # Python 依赖
├── static/
│   ├── index.html       # 前端 HTML 页面
│   ├── app.js           # 前端 JavaScript（包含 VAD 逻辑）
│   └── silero_vad.onnx  # Silero VAD ONNX 模型（需下载）
└── output/              # 录音输出目录（自动创建）
```

## 环境要求

- **服务器**: Ubuntu 22.04
- **Python**: 3.10+
- **浏览器**: Chrome/Edge/Firefox（支持 WebAudio API 和 WebSocket）

## 安装步骤

### 1. 克隆项目并安装依赖

```bash
cd vad3
pip install -r requirements.txt
```

### 2. 下载 Silero VAD 模型

运行下载脚本：

```bash
python download_model.py
```

或者手动从 GitHub 下载：
- 模型地址: https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
- 保存到: `static/silero_vad.onnx`

### 3. 启动服务

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

或者使用 Python 直接运行：

```bash
python main.py
```

## 使用方法

### 1. 打开前端页面

在浏览器中访问: `http://localhost:8000`

### 2. 开始录音

1. 点击 **"开始"** 按钮
2. 浏览器会请求麦克风权限，点击 **"允许"**
3. 系统自动初始化 VAD 模型并建立 WebSocket 连接
4. 状态面板显示当前连接和录音状态

### 3. 语音检测

- 当检测到语音时，**"语音检测"** 状态变为黄色并闪烁
- 自动创建新的语音片段
- 音频数据实时发送到后端

### 4. 停止录音

点击 **"停止"** 按钮：
- 发送 `stop` 消息到后端
- 结束当前录音片段（如果有）
- 显示最终延迟统计数据

### 5. 查看输出

录音文件保存在 `output/{session_id}/` 目录下：
- 命名格式: `segment_{序号}_{时间戳}.wav`
- 延迟统计可通过 API 导出

## API 接口

### WebSocket 接口 (`/ws`)

**客户端发送消息:**

```json
// 开始录音
{ "type": "start" }

// 发送音频数据
{
    "type": "audio",
    "audioData": "base64编码的PCM数据",
    "timestamp": 1713500000000.0  // 发送时间戳（毫秒）
}

// 语音开始
{ "type": "speech_start" }

// 语音结束
{ "type": "speech_end" }

// 停止录音
{ "type": "stop" }
```

**服务端响应消息:**

```json
// 连接成功
{
    "type": "connected",
    "session_id": "uuid-string"
}

// 延迟反馈
{
    "type": "latency",
    "latency_ms": 23.5,
    "send_timestamp": 1713500000000.0,
    "receive_timestamp": 1713500000023.5
}

// 停止时返回统计
{
    "type": "stopped",
    "statistics": {
        "session_id": "uuid-string",
        "segment_count": 5,
        "latency": {
            "mean": 25.3,
            "std": 8.2,
            "max": 89.5,
            "min": 12.1,
            "p50": 23.4,
            "p95": 45.6,
            "p99": 78.9,
            "count": 1250
        }
    }
}
```

### HTTP 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 前端页面 |
| `/api/sessions/{session_id}/stats` | GET | 获取会话统计 |
| `/api/sessions/{session_id}/latency-export` | GET | 导出延迟数据为 CSV |

## 延迟统计说明

系统计算以下延迟指标：

| 指标 | 说明 |
|------|------|
| 当前延迟 | 最新音频包的单程延迟 |
| 平均延迟 | 所有包的延迟平均值 |
| 最大/最小 | 延迟的极端值 |
| P50/P95/P99 | 延迟百分位值（50%/95%/99% 的包延迟低于此值） |
| 样本数 | 已统计的音频包数量 |

延迟计算公式:
```
单包延迟 = 接收时间戳 - 发送时间戳（毫秒）
```

## 配置参数

### 前端 VAD 参数 (`static/app.js`)

```javascript
// 语音检测阈值
speechThreshold = 0.5;      // 超过此值认为是语音
silenceThreshold = 0.15;    // 低于此值认为是静音
maxSilenceFrames = 10;       // 连续静音帧数后结束语音段
```

### 音频参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 采样率 | 16 kHz | VAD 要求 |
| 通道数 | 1 (单声道) | - |
| 位深度 | 16-bit | PCM 格式 |
| 帧大小 | 512 样本 | 约 32ms |

## 常见问题

### Q1: 浏览器无法访问麦克风？

确保：
- 使用 HTTPS 或 localhost
- 浏览器权限设置允许麦克风访问
- 系统麦克风正常工作

### Q2: 延迟很高？

可能原因：
- 网络延迟高
- 服务器负载高
- 浏览器后台运行被限制

### Q3: 模型加载失败？

检查：
- `silero_vad.onnx` 文件是否在 `static/` 目录
- 文件是否完整（约 5MB）
- 浏览器是否支持 ONNX Runtime Web

### Q4: 录音没有保存？

检查：
- `output/` 目录权限
- 后端日志是否有错误
- 是否检测到了语音活动

## 注意事项

1. **浏览器兼容性**: 需要支持 WebAudio API 和 WebSocket 的现代浏览器
2. **安全考虑**: 生产环境建议使用 HTTPS + WSS
3. **资源占用**: VAD 推理在浏览器端执行，对 CPU 有一定要求
4. **网络稳定性**: WebSocket 断开会导致当前会话结束

## 开发说明

### 运行开发服务器（带热重载）

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 调试日志

前端日志在浏览器控制台查看
后端日志在终端查看

### 扩展功能

可以在以下位置扩展：
- `latency_stats.py`: 添加更多统计指标
- `audio_recorder.py`: 支持其他音频格式
- `main.py`: 添加认证、多会话管理等

## 许可证

Silero VAD 模型遵循其原许可证，本代码仅供学习和研究使用。
