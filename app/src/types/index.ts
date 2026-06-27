// ==================== 模型相关 ====================

export interface ModelInfo {
    id: string;
    name: string;
    style_preview: string;
    style_weight: number;
    content_weight: number;
    created_at: string;
    is_preset: boolean;
}

export interface ModelsResponse {
    models: ModelInfo[];
}

// ==================== 训练相关 ====================

export interface TrainingProgress {
    epoch: number;
    max_epochs: number;
    total_loss: number | null;
    content_loss: number | null;
    style_loss: number | null;
    lr: number;
    epoch_time_s: number;
    eta_s: number;
}

export interface TrainingTask {
    task_id: string;
    status: 'preparing' | 'loading_data' | 'training' | 'completed' | 'failed';
    progress: TrainingProgress;
    model_name: string;
    created_at: string;
    error?: string;
}

export interface TasksResponse {
    tasks: TrainingTask[];
}

// ==================== 服务器配置 ====================

export interface ServerConfig {
    host: string;
    port: number;
    resolution: number;  // 处理分辨率（短边）
    alpha: number;       // AdaIN 风格强度
}

// ==================== 风格迁移模式 ====================

export type StyleMode = 'adain' | 'mobilestyle';

// ==================== WebSocket 消息 ====================

export interface WSReadyMessage {
    type: 'ready';
    mode: string;
    model_id?: string;
    resolution: number;
    alpha?: number;
}

export interface WSErrorMessage {
    type: 'error';
    message: string;
}