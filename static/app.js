class SileroVAD {
    constructor() {
        this.session = null;
        this.sampleRate = 16000;
        this.frameSize = 512;
        this.h = new Float32Array(2 * 1 * 64);
        this.c = new Float32Array(2 * 1 * 64);
        this.isLoaded = false;
    }

    async load(modelUrl = 'static/silero_vad.onnx') {
        try {
            console.log('正在加载 Silero VAD 模型:', modelUrl);
            this.session = await ort.InferenceSession.create(modelUrl);
            
            console.log('模型输入名称:', this.session.inputNames);
            console.log('模型输出名称:', this.session.outputNames);
            
            this.resetState();
            this.isLoaded = true;
            console.log('Silero VAD 模型加载成功');
            return true;
        } catch (error) {
            console.error('Silero VAD 模型加载失败:', error);
            return false;
        }
    }

    resetState() {
        this.h = new Float32Array(2 * 1 * 64);
        this.c = new Float32Array(2 * 1 * 64);
    }

    async process(audioBuffer) {
        if (!this.isLoaded) {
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
        this.scriptProcessor = null;
        this.isRecording = false;
        this.isSpeaking = false;
        this.speechThreshold = 0.3;
        this.silenceThreshold = 0.1;
        this.silenceFrames = 0;
        this.maxSilenceFrames = 15;
        this.sessionId = null;
        this.wsUrl = 'ws://localhost:8000/ws';
        
        this.latencies = [];
        this.segmentCount = 0;
        
        this.audioQueue = [];
        this.isProcessingQueue = false;
        this.maxQueueSize = 50;
        
        this.onStateChange = null;
        this.onLatencyUpdate = null;
        this.onLog = null;
        this.onVADConfidence = null;
    }

    async init() {
        this.log('正在初始化 Silero VAD 模型...', 'info');
        const vadLoaded = await this.vad.load();
        
        if (!vadLoaded) {
            this.log('VAD 模型加载失败', 'error');
            return false;
        }
        
        this.log('VAD 模型初始化完成', 'success');
        return true;
    }

    log(message, type = 'info') {
        console.log(`[${type.toUpperCase()}] ${message}`);
        if (this.onLog) {
            this.onLog(message, type);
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
            
            this.ws = new WebSocket(this.wsUrl);
            
            this.ws.onopen = () => {
                this.log('WebSocket 连接成功', 'success');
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
                this.ws = null;
                this.updateState();
                
                if (this.isRecording) {
                    this.log('连接意外断开，正在停止录音...', 'warn');
                    this.stop();
                }
            };
            
            this.ws.onerror = (error) => {
                this.log('WebSocket 连接错误', 'error');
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

        try {
            await this.connectWebSocket();
            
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

            if (this.audioContext && this.audioContext.state === 'suspended') {
                await this.audioContext.resume();
            }

            this.audioContext = new (window.AudioContext || window.webkitAudioContext)({
                sampleRate: 48000
            });

            const source = this.audioContext.createMediaStreamSource(this.mediaStream);
            
            const bufferSize = 4096;
            this.scriptProcessor = this.audioContext.createScriptProcessor(bufferSize, 1, 1);
            
            this.resampler = new AudioResampler(48000, 16000);

            this.scriptProcessor.onaudioprocess = (event) => {
                if (!this.isRecording) return;
                
                const inputData = event.inputBuffer.getChannelData(0);
                
                let sum = 0;
                for (let i = 0; i < inputData.length; i++) {
                    sum += inputData[i] * inputData[i];
                }
                const rms = Math.sqrt(sum / inputData.length);
                
                const resampledData = this.resampler.resample(inputData);
                
                this.queueAudioChunks(resampledData);
            };

            source.connect(this.scriptProcessor);
            this.scriptProcessor.connect(this.audioContext.destination);

            this.audioQueue = [];
            this.isProcessingQueue = false;
            this.isRecording = true;
            this.latencies = [];
            this.segmentCount = 0;
            this.vad.resetState();
            this.silenceFrames = 0;
            this.isSpeaking = false;
            this.updateState();

            this.startProcessingQueue();

            this.sendMessage({
                type: 'start'
            });

            this.log('录音系统已启动，请开始说话...', 'info');

            return true;

        } catch (error) {
            this.log(`启动失败: ${error.message}`, 'error');
            console.error(error);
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
        this.isProcessingQueue = true;
        
        const processLoop = async () => {
            while (this.isProcessingQueue && this.isRecording) {
                if (this.audioQueue.length > 0) {
                    const chunk = this.audioQueue.shift();
                    await this.processAudioChunk(chunk);
                } else {
                    await new Promise(resolve => setTimeout(resolve, 10));
                }
            }
        };
        
        processLoop();
    }

    async processAudioChunk(audioChunk) {
        let sum = 0;
        for (let i = 0; i < audioChunk.length; i++) {
            sum += audioChunk[i] * audioChunk[i];
        }
        const rms = Math.sqrt(sum / audioChunk.length);
        
        const confidence = await this.vad.process(audioChunk);
        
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
    }

    cleanup() {
        if (this.scriptProcessor) {
            this.scriptProcessor.disconnect();
            this.scriptProcessor = null;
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
        console.log(`VAD置信度: ${(confidence * 100).toFixed(1)}%, 音频能量: ${rms.toFixed(4)}`);
    };
    
    try {
        loadingText.textContent = '正在初始化 Silero VAD 模型...';
        const initSuccess = await streamer.init();
        
        if (initSuccess) {
            loadingOverlay.classList.add('hidden');
            startBtn.disabled = false;
            addLog('系统初始化完成，可以开始录音', 'success');
            addLog('VAD阈值设置: 语音开始=30%, 语音结束=10%', 'info');
        } else {
            loadingText.textContent = 'VAD 模型加载失败，请刷新页面重试';
            addLog('VAD 模型加载失败', 'error');
        }
    } catch (error) {
        loadingText.textContent = '初始化失败: ' + error.message;
        addLog('初始化失败: ' + error.message, 'error');
        console.error(error);
    }
    
    startBtn.addEventListener('click', async () => {
        startBtn.disabled = true;
        const started = await streamer.start();
        if (!started) {
            startBtn.disabled = false;
        }
    });
    
    stopBtn.addEventListener('click', () => {
        stopBtn.disabled = true;
        streamer.stop();
    });
});
