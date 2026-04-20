class SileroVAD {
    constructor() {
        this.session = null;
        this.sampleRate = 16000;
        this.frameSize = 512;
        this.h = new Float32Array(2 * 1 * 64);
        this.c = new Float32Array(2 * 1 * 64);
        this.isLoaded = false;
        this.loadError = null;
    }

    async load(modelUrl = 'static/silero_vad.onnx') {
        try {
            console.log('========================================');
            console.log('正在加载 Silero VAD 模型...');
            console.log('模型URL:', modelUrl);
            console.log('========================================');

            if (typeof ort === 'undefined') {
                throw new Error('ONNX Runtime 未加载，请检查 ort.min.js 是否正确引入');
            }

            console.log('ONNX Runtime 已加载');

            this.session = await ort.InferenceSession.create(modelUrl);
            
            console.log('✓ 模型加载成功!');
            console.log('模型输入名称:', this.session.inputNames);
            console.log('模型输出名称:', this.session.outputNames);
            
            this.resetState();
            this.isLoaded = true;
            this.loadError = null;
            
            console.log('Silero VAD 初始化完成');
            console.log('========================================');
            
            return true;
        } catch (error) {
            console.error('✗ Silero VAD 模型加载失败:', error);
            this.loadError = error.message;
            this.isLoaded = false;
            return false;
        }
    }

    resetState() {
        this.h = new Float32Array(2 * 1 * 64);
        this.c = new Float32Array(2 * 1 * 64);
        console.log('VAD 状态已重置');
    }

    async process(audioBuffer) {
        if (!this.isLoaded) {
            console.warn('VAD 未加载，跳过推理');
            return 0;
        }

        if (audioBuffer.length !== this.frameSize) {
            return 0;
        }

        try {
            const input = new ort.Tensor('float32', audioBuffer, [1, this.frameSize]);
            const sr = new ort.Tensor('int64', BigInt64Array.from([BigInt(this.sampleRate)]), [1]);
            const h = new ort.Tensor('float32', this.h, [2, 1, 64]);
            const c = new ort.Tensor('float32', this.c, [2, 1, 64]);

            const inputName = this.session.inputNames[0] || 'input';
            const srName = this.session.inputNames.find(n => n.toLowerCase().includes('sr') || n.toLowerCase().includes('sample')) || 'sr';
            const hName = this.session.inputNames.find(n => n.toLowerCase().includes('h') || n.toLowerCase().includes('hidden')) || 'h';
            const cName = this.session.inputNames.find(n => n.toLowerCase().includes('c') || n.toLowerCase().includes('cell')) || 'c';

            const feeds = {};
            feeds[inputName] = input;
            feeds[srName] = sr;
            feeds[hName] = h;
            feeds[cName] = c;

            const results = await this.session.run(feeds);
            
            const hnName = this.session.outputNames.find(n => n.toLowerCase().includes('hn') || n.toLowerCase().includes('h')) || 'hn';
            const cnName = this.session.outputNames.find(n => n.toLowerCase().includes('cn') || n.toLowerCase().includes('c')) || 'cn';
            const outputName = this.session.outputNames.find(n => n.toLowerCase().includes('output') || n.toLowerCase().includes('prob')) || 'output';

            if (results[hnName]) this.h = results[hnName].data;
            if (results[cnName]) this.c = results[cnName].data;
            
            const output = results[outputName] ? results[outputName].data[0] : 0;
            return output;
            
        } catch (error) {
            console.error('VAD 推理错误:', error);
            return 0;
        }
    }
}


class AudioStreamer {
    constructor() {
        this.vad = new SileroVAD();
        this.ws = null;
        this.audioContext = null;
        this.mediaStream = null;
        this.source = null;
        this.processor = null;
        this.isRecording = false;
        this.isSpeaking = false;
        this.speechThreshold = 0.25;
        this.silenceThreshold = 0.08;
        this.silenceFrames = 0;
        this.maxSilenceFrames = 20;
        this.sessionId = null;
        this.wsUrl = 'ws://localhost:8000/ws';
        
        this.latencies = [];
        this.segmentCount = 0;
        
        this.audioQueue = [];
        this.isProcessingQueue = false;
        this.maxQueueSize = 100;
        
        this.audioCallbackCount = 0;
        this.vadInferenceCount = 0;
        
        this.onStateChange = null;
        this.onLatencyUpdate = null;
        this.onLog = null;
        this.onVADConfidence = null;
        this.onDebug = null;
    }

    async init() {
        this.log('正在初始化 Silero VAD 模型...', 'info');
        this.debug('开始 VAD 初始化');
        
        const vadLoaded = await this.vad.load();
        
        if (!vadLoaded) {
            this.log('VAD 模型加载失败', 'error');
            if (this.vad.loadError) {
                this.log(`错误信息: ${this.vad.loadError}`, 'error');
            }
            return false;
        }
        
        this.log('VAD 模型初始化完成', 'success');
        this.debug('VAD 初始化成功');
        return true;
    }

    log(message, type = 'info') {
        console.log(`[${type.toUpperCase()}] ${message}`);
        if (this.onLog) {
            this.onLog(message, type);
        }
    }

    debug(message) {
        console.log(`[DEBUG] ${message}`);
        if (this.onDebug) {
            this.onDebug(message);
        }
    }

    updateState() {
        if (this.onStateChange) {
            this.onStateChange({
                connected: this.ws && this.ws.readyState === WebSocket.OPEN,
                recording: this.isRecording,
                speaking: this.isSpeaking,
                sessionId: this.sessionId,
                segmentCount: this.segmentCount
            });
        }
    }

    async connectWebSocket() {
        return new Promise((resolve, reject) => {
            this.log('正在连接 WebSocket...', 'info');
            this.debug(`WebSocket URL: ${this.wsUrl}`);
            
            this.ws = new WebSocket(this.wsUrl);
            
            this.ws.onopen = () => {
                this.log('WebSocket 连接成功', 'success');
                this.debug('WebSocket onopen 触发');
            };
            
            this.ws.onmessage = async (event) => {
                try {
                    const message = JSON.parse(event.data);
                    this.handleMessage(message);
                } catch (error) {
                    console.error('消息解析失败:', error);
                }
            };
            
            this.ws.onclose = (event) => {
                this.log(`WebSocket 连接关闭 (code: ${event.code})`, 'warn');
                this.debug(`WebSocket 关闭, code=${event.code}, reason=${event.reason}`);
                this.ws = null;
                this.updateState();
                
                if (this.isRecording) {
                    this.log('连接意外断开，正在停止录音...', 'warn');
                    this.stop();
                }
            };
            
            this.ws.onerror = (error) => {
                this.log('WebSocket 连接错误', 'error');
                console.error('WebSocket 错误详情:', error);
                reject(error);
            };
            
            const checkConnection = setInterval(() => {
                if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                    clearInterval(checkConnection);
                    resolve(true);
                }
            }, 100);
            
            setTimeout(() => {
                clearInterval(checkConnection);
                if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
                    reject(new Error('WebSocket 连接超时'));
                }
            }, 10000);
        });
    }

    handleMessage(message) {
        const type = message.type;
        this.debug(`收到 WebSocket 消息: type=${type}`);
        
        switch (type) {
            case 'connected':
                this.sessionId = message.session_id;
                this.log(`会话已创建: ${this.sessionId}`, 'info');
                this.updateState();
                break;
                
            case 'started':
                this.log('录音已开始', 'success');
                break;
                
            case 'speech_started':
                this.log(`语音片段 #${message.segment_id} 开始`, 'info');
                break;
                
            case 'speech_ended':
                this.segmentCount++;
                this.log(`语音片段已保存: ${message.segment_info.filename}`, 'success');
                this.updateState();
                break;
                
            case 'stopped':
                this.log('录音已停止', 'info');
                this.displayFinalStats(message.statistics);
                break;
                
            case 'latency':
                this.recordLatency(message.latency_ms);
                break;
                
            case 'pong':
                break;
        }
    }

    recordLatency(latencyMs) {
        this.latencies.push(latencyMs);
        
        if (this.onLatencyUpdate) {
            this.onLatencyUpdate(latencyMs, this.calculateLatencyStats());
        }
    }

    calculateLatencyStats() {
        if (this.latencies.length === 0) {
            return {
                current: 0,
                avg: 0,
                max: 0,
                min: 0,
                p50: 0,
                p95: 0,
                p99: 0,
                count: 0
            };
        }
        
        const sorted = [...this.latencies].sort((a, b) => a - b);
        const count = sorted.length;
        
        const sum = sorted.reduce((a, b) => a + b, 0);
        const avg = sum / count;
        
        const current = this.latencies[this.latencies.length - 1];
        const max = sorted[count - 1];
        const min = sorted[0];
        
        const p50 = this.percentile(sorted, 0.5);
        const p95 = this.percentile(sorted, 0.95);
        const p99 = this.percentile(sorted, 0.99);
        
        return {
            current: Math.round(current),
            avg: Math.round(avg),
            max: Math.round(max),
            min: Math.round(min),
            p50: Math.round(p50),
            p95: Math.round(p95),
            p99: Math.round(p99),
            count: count
        };
    }

    percentile(sortedArray, p) {
        const index = (sortedArray.length - 1) * p;
        const lower = Math.floor(index);
        const upper = Math.ceil(index);
        
        if (lower === upper) {
            return sortedArray[lower];
        }
        
        const weight = index - lower;
        return sortedArray[lower] * (1 - weight) + sortedArray[upper] * weight;
    }

    displayFinalStats(stats) {
        const latency = stats.latency;
        this.log(`=== 最终统计 ===`, 'info');
        this.log(`片段数: ${stats.segment_count}`, 'info');
        this.log(`延迟统计:`, 'info');
        this.log(`  平均: ${latency.mean.toFixed(2)}ms`, 'info');
        this.log(`  标准差: ${latency.std.toFixed(2)}ms`, 'info');
        this.log(`  最大: ${latency.max.toFixed(2)}ms`, 'info');
        this.log(`  最小: ${latency.min.toFixed(2)}ms`, 'info');
        this.log(`  P50: ${latency.p50.toFixed(2)}ms`, 'info');
        this.log(`  P95: ${latency.p95.toFixed(2)}ms`, 'info');
        this.log(`  P99: ${latency.p99.toFixed(2)}ms`, 'info');
    }

    async start() {
        if (this.isRecording) {
            this.log('已经在录音中', 'warn');
            return false;
        }

        this.debug('=== 开始录音流程 ===');

        if (!this.vad.isLoaded) {
            this.log('错误: VAD 模型未加载，无法开始录音', 'error');
            this.log('请确保 static/silero_vad.onnx 文件存在', 'error');
            return false;
        }

        try {
            this.debug('步骤1: 连接 WebSocket');
            await this.connectWebSocket();
            
            this.debug('步骤2: 请求麦克风权限');
            this.log('请求麦克风权限...', 'info');
            this.mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: 48000,
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true
                }
            });
            this.log('麦克风权限已获取', 'success');
            this.debug('麦克风权限获取成功');

            this.debug('步骤3: 创建/恢复 AudioContext');
            
            if (this.audioContext) {
                if (this.audioContext.state === 'suspended') {
                    this.debug('AudioContext 处于 suspended 状态，尝试恢复...');
                    await this.audioContext.resume();
                }
                if (this.audioContext.state === 'closed') {
                    this.audioContext = null;
                }
            }
            
            if (!this.audioContext) {
                this.audioContext = new (window.AudioContext || window.webkitAudioContext)({
                    sampleRate: 48000
                });
            }
            
            if (this.audioContext.state === 'suspended') {
                this.debug('AudioContext 仍然 suspended，尝试用户交互后恢复...');
                await this.audioContext.resume();
            }
            
            this.debug(`AudioContext 状态: ${this.audioContext.state}, sampleRate=${this.audioContext.sampleRate}`);

            this.debug('步骤4: 创建音频节点');
            this.source = this.audioContext.createMediaStreamSource(this.mediaStream);
            this.debug(`MediaStreamSource 创建成功`);
            
            const bufferSize = 2048;
            this.processor = this.audioContext.createScriptProcessor(bufferSize, 1, 1);
            this.debug(`ScriptProcessor 创建成功, bufferSize=${bufferSize}`);
            
            this.resampler = new AudioResampler(48000, 16000);
            this.debug('重采样器创建成功');

            this.audioCallbackCount = 0;
            this.vadInferenceCount = 0;
            
            this.debug('步骤5: 设置音频回调');
            
            const self = this;
            this.processor.onaudioprocess = function(event) {
                self.audioCallbackCount++;
                
                if (self.audioCallbackCount % 50 === 1) {
                    self.debug(`音频回调触发 #${self.audioCallbackCount}`);
                }
                
                if (!self.isRecording) {
                    self.debug('录音未激活，跳过处理');
                    return;
                }
                
                const inputData = event.inputBuffer.getChannelData(0);
                
                let sum = 0;
                for (let i = 0; i < inputData.length; i++) {
                    sum += inputData[i] * inputData[i];
                }
                const rms = Math.sqrt(sum / inputData.length);
                
                if (self.audioCallbackCount % 50 === 1) {
                    self.debug(`音频能量 RMS: ${rms.toFixed(6)}`);
                }
                
                if (rms === 0 && self.audioCallbackCount % 50 === 1) {
                    self.debug('警告: 音频能量为 0，可能麦克风没有输入');
                }
                
                const resampledData = self.resampler.resample(inputData);
                
                if (self.audioCallbackCount % 50 === 1) {
                    self.debug(`重采样后数据长度: ${resampledData.length}`);
                }
                
                self.queueAudioChunks(resampledData);
            };

            this.debug('步骤6: 连接音频节点');
            this.source.connect(this.processor);
            this.processor.connect(this.audioContext.destination);
            this.debug('音频节点连接完成');
            this.debug(`source.connected=${this.source.numberOfOutputs > 0}`);
            this.debug(`processor.connected=${this.processor.numberOfInputs > 0}`);

            this.audioQueue = [];
            this.isProcessingQueue = false;
            this.isRecording = true;
            this.latencies = [];
            this.segmentCount = 0;
            this.vad.resetState();
            this.silenceFrames = 0;
            this.isSpeaking = false;
            this.updateState();

            this.debug('步骤7: 启动队列处理');
            this.startProcessingQueue();

            this.debug('步骤8: 发送 start 消息');
            this.sendMessage({
                type: 'start'
            });

            this.log('录音系统已启动，请开始说话...', 'info');
            this.log('调试信息:', 'info');
            this.log(`  - VAD 已加载: ${this.vad.isLoaded}`, 'info');
            this.log(`  - 语音开始阈值: ${this.speechThreshold * 100}%`, 'info');
            this.log(`  - 语音结束阈值: ${this.silenceThreshold * 100}%`, 'info');
            this.log(`  - AudioContext 状态: ${this.audioContext.state}`, 'info');
            this.log(`  - AudioContext 采样率: ${this.audioContext.sampleRate}`, 'info');
            this.log('请对着麦克风说话，观察控制台输出...', 'info');
            this.log('=== 重要 ===', 'warn');
            this.log('请打开浏览器开发者工具 (F12) → Console 标签', 'warn');
            this.log('观察是否有 [DEBUG] 音频回调触发 的日志', 'warn');
            this.log('=============', 'warn');

            return true;

        } catch (error) {
            this.log(`启动失败: ${error.message}`, 'error');
            console.error('启动错误详情:', error);
            this.debug(`启动错误: ${error.message}`);
            this.cleanup();
            return false;
        }
    }

    queueAudioChunks(audioData) {
        const frameSize = 512;
        
        for (let i = 0; i < audioData.length; i += frameSize) {
            const chunk = audioData.slice(i, i + frameSize);
            
            if (chunk.length === frameSize) {
                if (this.audioQueue.length < this.maxQueueSize) {
                    this.audioQueue.push(chunk);
                } else {
                    if (this.audioQueue.length % 50 === 0) {
                        this.debug('警告: 音频队列已满，丢弃帧');
                    }
                }
            } else {
                const padded = new Float32Array(frameSize);
                padded.set(chunk);
                if (this.audioQueue.length < this.maxQueueSize) {
                    this.audioQueue.push(padded);
                }
            }
        }
    }

    async startProcessingQueue() {
        if (this.isProcessingQueue) {
            this.debug('队列处理已在运行中');
            return;
        }
        
        this.isProcessingQueue = true;
        this.debug('队列处理循环启动');
        
        const self = this;
        
        const processLoop = async () => {
            while (self.isProcessingQueue && self.isRecording) {
                if (self.audioQueue.length > 0) {
                    const chunk = self.audioQueue.shift();
                    await self.processAudioChunk(chunk);
                } else {
                    await new Promise(resolve => setTimeout(resolve, 5));
                }
            }
            self.debug('队列处理循环结束');
        };
        
        processLoop();
    }

    async processAudioChunk(audioChunk) {
        let sum = 0;
        for (let i = 0; i < audioChunk.length; i++) {
            sum += audioChunk[i] * audioChunk[i];
        }
        const rms = Math.sqrt(sum / audioChunk.length);
        
        this.vadInferenceCount++;
        
        if (this.vadInferenceCount % 50 === 1) {
            this.debug(`VAD 推理 #${this.vadInferenceCount}, RMS=${rms.toFixed(6)}`);
        }
        
        const confidence = await this.vad.process(audioChunk);
        
        if (this.vadInferenceCount % 50 === 1 || confidence > 0.1) {
            this.debug(`VAD 置信度: ${(confidence * 100).toFixed(1)}%, RMS: ${rms.toFixed(6)}`);
        }
        
        if (this.onVADConfidence) {
            this.onVADConfidence(confidence, rms);
        }
        
        this.handleVADResult(confidence, audioChunk);
    }

    handleVADResult(confidence, audioChunk) {
        if (confidence >= this.speechThreshold) {
            this.silenceFrames = 0;
            
            if (!this.isSpeaking) {
                this.isSpeaking = true;
                this.log(`检测到语音开始 (置信度: ${(confidence * 100).toFixed(1)}%)`, 'info');
                this.updateState();
                this.sendMessage({
                    type: 'speech_start'
                });
            }
            
            this.sendAudioChunk(audioChunk);
            
        } else if (confidence <= this.silenceThreshold && this.isSpeaking) {
            this.silenceFrames++;
            
            this.sendAudioChunk(audioChunk);
            
            if (this.silenceFrames >= this.maxSilenceFrames) {
                this.isSpeaking = false;
                this.silenceFrames = 0;
                this.log('检测到语音结束', 'info');
                this.updateState();
                this.sendMessage({
                    type: 'speech_end'
                });
            }
        } else if (this.isSpeaking) {
            this.sendAudioChunk(audioChunk);
        }
    }

    sendAudioChunk(audioChunk) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        
        const int16Data = this.float32ToInt16(audioChunk);
        const base64Data = btoa(String.fromCharCode(...new Uint8Array(int16Data.buffer)));
        const timestamp = performance.timeOrigin + performance.now();
        
        this.sendMessage({
            type: 'audio',
            audioData: base64Data,
            timestamp: timestamp
        });
    }

    float32ToInt16(float32Array) {
        const int16Array = new Int16Array(float32Array.length);
        
        for (let i = 0; i < float32Array.length; i++) {
            let sample = float32Array[i];
            sample = Math.max(-1, Math.min(1, sample));
            int16Array[i] = sample >= 0 ? sample * 32767 : sample * 32768;
        }
        
        return int16Array;
    }

    sendMessage(message) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(message));
        }
    }

    stop() {
        if (!this.isRecording) {
            this.log('没有正在进行的录音', 'warn');
            return;
        }

        this.debug('=== 停止录音流程 ===');
        this.isProcessingQueue = false;

        if (this.isSpeaking) {
            this.sendMessage({
                type: 'speech_end'
            });
            this.isSpeaking = false;
        }

        this.sendMessage({
            type: 'stop'
        });

        this.isRecording = false;
        this.audioQueue = [];
        this.updateState();

        this.cleanup();
        this.debug('录音已停止');
    }

    cleanup() {
        if (this.processor) {
            this.processor.disconnect();
            this.processor = null;
        }
        
        if (this.source) {
            this.source.disconnect();
            this.source = null;
        }
        
        if (this.mediaStream) {
            this.mediaStream.getTracks().forEach(track => track.stop());
            this.mediaStream = null;
        }
        
        if (this.audioContext && this.audioContext.state !== 'closed') {
            this.audioContext.close();
            this.audioContext = null;
        }
    }
}


class AudioResampler {
    constructor(inputSampleRate, outputSampleRate) {
        this.inputSampleRate = inputSampleRate;
        this.outputSampleRate = outputSampleRate;
        this.ratio = outputSampleRate / inputSampleRate;
    }

    resample(inputBuffer) {
        const outputLength = Math.floor(inputBuffer.length * this.ratio);
        const outputBuffer = new Float32Array(outputLength);
        
        const phaseStep = this.inputSampleRate / this.outputSampleRate;
        
        for (let i = 0; i < outputLength; i++) {
            const inputIndex = i * phaseStep;
            const indexFloor = Math.floor(inputIndex);
            const indexCeil = Math.min(indexFloor + 1, inputBuffer.length - 1);
            const fraction = inputIndex - indexFloor;
            
            const sample0 = inputBuffer[indexFloor] || 0;
            const sample1 = inputBuffer[indexCeil] || 0;
            
            outputBuffer[i] = sample0 + (sample1 - sample0) * fraction;
        }
        
        return outputBuffer;
    }
}


document.addEventListener('DOMContentLoaded', async () => {
    const startBtn = document.getElementById('startBtn');
    const stopBtn = document.getElementById('stopBtn');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const loadingText = document.getElementById('loadingText');
    
    const connectionIndicator = document.getElementById('connectionIndicator');
    const recordingIndicator = document.getElementById('recordingIndicator');
    const speechIndicator = document.getElementById('speechIndicator');
    
    const connectionStatus = document.getElementById('connectionStatus');
    const recordingStatus = document.getElementById('recordingStatus');
    const speechStatus = document.getElementById('speechStatus');
    const sessionId = document.getElementById('sessionId');
    const segmentCount = document.getElementById('segmentCount');
    
    const logPanel = document.getElementById('logPanel');
    
    const streamer = new AudioStreamer();
    
    function updateIndicator(element, isActive, type = 'active') {
        element.classList.remove('indicator-idle', 'indicator-active', 'indicator-speaking');
        
        if (isActive) {
            element.classList.add(type === 'speaking' ? 'indicator-speaking' : 'indicator-active');
        } else {
            element.classList.add('indicator-idle');
        }
    }
    
    function addLog(message, type = 'info') {
        const time = new Date().toLocaleTimeString();
        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.innerHTML = `
            <span class="log-time">[${time}]</span>
            <span class="log-${type}">${message}</span>
        `;
        logPanel.appendChild(entry);
        logPanel.scrollTop = logPanel.scrollHeight;
    }
    
    function updateLatencyDisplay(stats) {
        document.getElementById('currentLatency').textContent = stats.current;
        document.getElementById('avgLatency').textContent = stats.avg;
        document.getElementById('maxLatency').textContent = stats.max;
        document.getElementById('minLatency').textContent = stats.min;
        document.getElementById('p50Latency').textContent = stats.p50;
        document.getElementById('p95Latency').textContent = stats.p95;
        document.getElementById('p99Latency').textContent = stats.p99;
        document.getElementById('sampleCount').textContent = stats.count;
    }
    
    streamer.onLog = addLog;
    
    streamer.onDebug = (message) => {
        console.log('[DEBUG]', message);
    };
    
    streamer.onStateChange = (state) => {
        updateIndicator(connectionIndicator, state.connected);
        connectionStatus.textContent = state.connected ? '已连接' : '未连接';
        
        updateIndicator(recordingIndicator, state.recording);
        recordingStatus.textContent = state.recording ? '录音中' : '未启动';
        
        updateIndicator(speechIndicator, state.speaking, 'speaking');
        speechStatus.textContent = state.speaking ? '检测到语音' : '静音';
        
        sessionId.textContent = state.sessionId || '-';
        segmentCount.textContent = state.segmentCount;
        
        startBtn.disabled = state.recording;
        stopBtn.disabled = !state.recording;
    };
    
    streamer.onLatencyUpdate = (current, stats) => {
        updateLatencyDisplay(stats);
    };
    
    streamer.onVADConfidence = (confidence, rms) => {
        console.log(`[VAD] 置信度: ${(confidence * 100).toFixed(1)}%, 音频能量: ${rms.toFixed(6)}`);
    };
    
    console.log('========================================');
    console.log('VAD 音频流录制系统');
    console.log('========================================');
    console.log('请打开浏览器开发者工具 (F12) → Console 标签观察调试信息');
    console.log('========================================');
    
    try {
        console.log('检查 ONNX Runtime...');
        if (typeof ort === 'undefined') {
            console.error('错误: ONNX Runtime (ort) 未定义');
            loadingText.textContent = '错误: ONNX Runtime 未加载';
            addLog('错误: ONNX Runtime 未加载', 'error');
        } else {
            console.log('ONNX Runtime 已加载');
        }
        
        loadingText.textContent = '正在初始化 Silero VAD 模型...';
        const initSuccess = await streamer.init();
        
        if (initSuccess) {
            loadingOverlay.classList.add('hidden');
            startBtn.disabled = false;
            addLog('系统初始化完成，可以开始录音', 'success');
            addLog(`VAD阈值设置: 语音开始=${streamer.speechThreshold * 100}%, 语音结束=${streamer.silenceThreshold * 100}%`, 'info');
            addLog('=== 重要 ===', 'warn');
            addLog('请打开浏览器开发者工具 (F12) → Console 标签', 'warn');
            addLog('观察是否有 [DEBUG] 音频回调触发 的日志', 'warn');
            addLog('如果没有看到调试日志，说明音频回调没有被触发', 'warn');
            addLog('=============', 'warn');
        } else {
            loadingText.textContent = 'VAD 模型加载失败，请检查模型文件';
            addLog('VAD 模型加载失败', 'error');
            addLog('请确保 static/silero_vad.onnx 文件存在', 'error');
            addLog('运行 python download_model.py 下载模型', 'error');
            startBtn.disabled = false;
        }
    } catch (error) {
        loadingText.textContent = '初始化失败: ' + error.message;
        addLog('初始化失败: ' + error.message, 'error');
        console.error(error);
    }
    
    startBtn.addEventListener('click', async () => {
        console.log('=== 用户点击开始按钮 ===');
        
        if (streamer.audioContext && streamer.audioContext.state === 'suspended') {
            console.log('尝试恢复 AudioContext...');
            try {
                await streamer.audioContext.resume();
                console.log('AudioContext 已恢复');
            } catch (e) {
                console.error('恢复 AudioContext 失败:', e);
            }
        }
        
        startBtn.disabled = true;
        const started = await streamer.start();
        if (!started) {
            startBtn.disabled = false;
        }
    });
    
    stopBtn.addEventListener('click', () => {
        console.log('=== 用户点击停止按钮 ===');
        stopBtn.disabled = true;
        streamer.stop();
    });
});
