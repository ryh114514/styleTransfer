import { getWsBaseUrl, getServerConfig, setServerConfig } from './api';
import { WSReadyMessage, WSErrorMessage, StyleMode } from '../types';

// ==================== WebSocket 视频帧流服务 ====================

type FrameCallback = (base64: string) => void;
type StatusCallback = (status: 'connecting' | 'connected' | 'disconnected' | 'error', message?: string) => void;
type FpsCallback = (fps: number) => void;

class StyleStreamService {
    private ws: WebSocket | null = null;
    private onFrame: FrameCallback | null = null;
    private onStatus: StatusCallback | null = null;
    private onFps: FpsCallback | null = null;

    private mode: StyleMode = 'adain';
    private modelId: string | null = null;
    private stylePath: string | null = null;
    private isConnected = false;

    // FPS 统计
    private frameCount = 0;
    private fpsTimer: number = 0;

    connect(
        mode: StyleMode,
        options: {
            modelId?: string;
            stylePath?: string;
            resolution?: number;
            alpha?: number;
        } = {}
    ) {
        this.disconnect();
        this.mode = mode;
        this.modelId = options.modelId || null;
        this.stylePath = options.stylePath || null;

        const config = getServerConfig();
        const resolution = options.resolution || config.resolution;
        const alpha = options.alpha || config.alpha;

        // 构建 WebSocket URL
        const params = new URLSearchParams();
        params.set('mode', mode);
        if (mode === 'mobilestyle' && options.modelId) {
            params.set('model_id', options.modelId);
        }
        if (mode === 'adain' && options.stylePath) {
            params.set('style_path', options.stylePath);
        }
        params.set('resolution', String(resolution));
        params.set('alpha', String(alpha));

        const wsUrl = `${getWsBaseUrl()}/ws/style-transfer?${params.toString()}`;

        this.emitStatus('connecting');
        console.log(`[StyleStream] Connecting: ${wsUrl}`);

        try {
            this.ws = new WebSocket(wsUrl);
            this.ws.binaryType = 'arraybuffer';

            this.ws.onopen = () => {
                this.isConnected = true;
                this.frameCount = 0;
                this.fpsTimer = Date.now();
                this.emitStatus('connected');
                console.log('[StyleStream] Connected');
            };

            this.ws.onmessage = (event) => {
                // 二进制帧（JPEG）
                if (event.data instanceof ArrayBuffer) {
                    const base64 = this.arrayBufferToBase64(event.data);
                    if (this.onFrame) {
                        this.onFrame(base64);
                    }
                    // FPS 统计
                    this.frameCount++;
                    const now = Date.now();
                    if (now - this.fpsTimer >= 2000) {
                        const fps = this.frameCount / ((now - this.fpsTimer) / 1000);
                        if (this.onFps) {
                            this.onFps(Math.round(fps));
                        }
                        this.frameCount = 0;
                        this.fpsTimer = now;
                    }
                    return;
                }

                // JSON 消息
                try {
                    const msg = JSON.parse(event.data);
                    if (msg.type === 'ready') {
                        const readyMsg = msg as WSReadyMessage;
                        console.log(`[StyleStream] Ready: mode=${readyMsg.mode}, resolution=${readyMsg.resolution}`);
                    } else if (msg.type === 'error') {
                        const errMsg = msg as WSErrorMessage;
                        console.error(`[StyleStream] Error: ${errMsg.message}`);
                        this.emitStatus('error', errMsg.message);
                    }
                } catch {
                    // 非JSON文本消息，忽略
                }
            };

            this.ws.onerror = (error) => {
                console.error('[StyleStream] WebSocket error:', error);
                this.emitStatus('error', 'Connection failed');
            };

            this.ws.onclose = () => {
                this.isConnected = false;
                this.emitStatus('disconnected');
                console.log('[StyleStream] Disconnected');
            };
        } catch (error) {
            console.error('[StyleStream] Failed to create WebSocket:', error);
            this.emitStatus('error', 'Failed to connect');
        }
    }

    disconnect() {
        if (this.ws) {
            this.ws.onclose = null; // 防止触发 onclose 回调
            this.ws.close();
            this.ws = null;
        }
        this.isConnected = false;
    }

    /**
     * 发送一帧到服务器
     * @param base64Image JPEG 图片 base64 字符串（不含 data URI 前缀）
     */
    sendFrame(base64Image: string) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            return;
        }
        try {
            const binary = this.base64ToArrayBuffer(base64Image);
            this.ws.send(binary);
        } catch (error) {
            console.error('[StyleStream] Failed to send frame:', error);
        }
    }

    /**
     * 发送控制消息
     */
    sendControl(msg: { type: string;[key: string]: any }) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
            return;
        }
        this.ws.send(JSON.stringify(msg));
    }

    setAlpha(alpha: number) {
        this.sendControl({ type: 'set_alpha', alpha });
    }

    setResolution(resolution: number) {
        this.sendControl({ type: 'set_resolution', resolution });
        // 同步更新本地配置
        setServerConfig({ resolution });
    }

    setFrameCallback(callback: FrameCallback | null) {
        this.onFrame = callback;
    }

    setStatusCallback(callback: StatusCallback | null) {
        this.onStatus = callback;
    }

    setFpsCallback(callback: FpsCallback | null) {
        this.onFps = callback;
    }

    getIsConnected(): boolean {
        return this.isConnected;
    }

    private emitStatus(status: 'connecting' | 'connected' | 'disconnected' | 'error', message?: string) {
        if (this.onStatus) {
            this.onStatus(status, message);
        }
    }

    private arrayBufferToBase64(buffer: ArrayBuffer): string {
        const bytes = new Uint8Array(buffer);
        let binary = '';
        for (let i = 0; i < bytes.byteLength; i++) {
            binary += String.fromCharCode(bytes[i]);
        }
        return btoa(binary);
    }

    private base64ToArrayBuffer(base64: string): ArrayBuffer {
        const binary = atob(base64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
            bytes[i] = binary.charCodeAt(i);
        }
        return bytes.buffer;
    }
}

// ==================== 全局单例 ====================
export const styleStreamService = new StyleStreamService();
export default styleStreamService;