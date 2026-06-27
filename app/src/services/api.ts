import axios from 'axios';
import { ServerConfig, ModelsResponse, TrainingTask, TasksResponse } from '../types';

// ==================== API 服务 ====================
// 封装后端 REST API 调用

let serverConfig: ServerConfig = {
    host: '192.168.1.100',
    port: 8000,
    resolution: 256,
    alpha: 1.0,
};

export function getServerConfig(): ServerConfig {
    return { ...serverConfig };
}

export function setServerConfig(config: Partial<ServerConfig>) {
    serverConfig = { ...serverConfig, ...config };
}

export function getBaseUrl(): string {
    return `http://${serverConfig.host}:${serverConfig.port}`;
}

export function getWsBaseUrl(): string {
    return `ws://${serverConfig.host}:${serverConfig.port}`;
}

const api = axios.create({
    timeout: 30000,
});

// 设置 baseURL 的拦截器（支持动态修改地址）
api.interceptors.request.use(config => {
    config.baseURL = getBaseUrl();
    return config;
});

// ==================== 健康检查 ====================

export async function checkHealth(): Promise<{
    status: string;
    gpu: { name: string; vram_gb: number; cuda_version: string } | null;
}> {
    const { data } = await api.get('/api/health');
    return data;
}

// ==================== 模型列表 ====================

export async function fetchModels(): Promise<ModelsResponse> {
    const { data } = await api.get('/api/models');
    return data;
}

export async function fetchPresets(): Promise<ModelsResponse> {
    const { data } = await api.get('/api/models/presets');
    return data;
}

export async function fetchTrained(): Promise<ModelsResponse> {
    const { data } = await api.get('/api/models/trained');
    return data;
}

// ==================== 风格图上传 + 触发训练 ====================

export async function uploadStyleAndTrain(
    imageUri: string,
    modelName: string,
    options?: {
        imgSize?: number;
        styleWeight?: number;
        contentWeight?: number;
    }
): Promise<{ task_id: string; status: string; model_name: string }> {
    const formData = new FormData();

    // React Native 中需要从 URI 创建 Blob
    const response = await fetch(imageUri);
    const blob = await response.blob();

    formData.append('file', {
        uri: imageUri,
        type: 'image/jpeg',
        name: 'style.jpg',
    } as any);

    formData.append('model_name', modelName);
    if (options?.imgSize) formData.append('img_size', String(options.imgSize));
    if (options?.styleWeight) formData.append('style_weight', String(options.styleWeight));
    if (options?.contentWeight) formData.append('content_weight', String(options.contentWeight));

    const { data } = await api.post('/api/upload-style', formData, {
        headers: {
            'Content-Type': 'multipart/form-data',
        },
    });
    return data;
}

// ==================== 训练状态查询 ====================

export async function fetchTrainingStatus(taskId: string): Promise<TrainingTask> {
    const { data } = await api.get(`/api/training-status/${taskId}`);
    return data;
}

export async function fetchAllTasks(): Promise<TasksResponse> {
    const { data } = await api.get('/api/tasks');
    return data;
}

// ==================== AdaIN 风格图上传 ====================

export async function uploadAdainStyle(imageUri: string): Promise<{
    style_id: string;
    style_path: string;
}> {
    const formData = new FormData();
    formData.append('file', {
        uri: imageUri,
        type: 'image/jpeg',
        name: 'style.jpg',
    } as any);

    const { data } = await api.post('/api/adain-upload-style', formData, {
        headers: {
            'Content-Type': 'multipart/form-data',
        },
    });
    return data;
}

// ==================== 风格预览图 URL ====================

export function getStylePreviewUrl(modelId: string, isPreset: boolean): string {
    const modelType = isPreset ? 'presets' : 'trained';
    return `${getBaseUrl()}/api/models/${modelType}/${modelId}/style.jpg`;
}

export function getUploadsUrl(path: string): string {
    // 上传的文件在 uploads/ 目录下
    const filename = path.split('/').pop() || path.split('\\').pop() || '';
    return `${getBaseUrl()}/uploads/${filename}`;
}

export default api;