import React, { useState, useEffect, useRef } from 'react';
import {
    View,
    Text,
    TouchableOpacity,
    StyleSheet,
    ScrollView,
    Image,
    Alert,
    ActivityIndicator,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { uploadStyleAndTrain, fetchTrainingStatus, fetchModels } from '../services/api';
import { TrainingTask } from '../types';

export default function TrainingScreen({ navigation }: any) {
    const [selectedImage, setSelectedImage] = useState<string | null>(null);
    const [modelName, setModelName] = useState('');
    const [taskId, setTaskId] = useState<string | null>(null);
    const [taskStatus, setTaskStatus] = useState<TrainingTask | null>(null);
    const [uploading, setUploading] = useState(false);
    const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null);

    useEffect(() => {
        return () => {
            if (pollingRef.current) clearInterval(pollingRef.current);
        };
    }, []);

    const pickImage = async () => {
        const result = await ImagePicker.launchImageLibraryAsync({
            mediaTypes: ImagePicker.MediaTypeOptions.Images,
            quality: 0.8,
        });

        if (!result.canceled && result.assets.length > 0) {
            setSelectedImage(result.assets[0].uri);
            // 自动用文件名作为模型名称
            const uri = result.assets[0].uri;
            let name = uri.split('/').pop() || 'Custom Style';
            name = name.replace(/\.[^/.]+$/, '').substring(0, 20);
            if (!modelName) setModelName(name);
        }
    };

    const startTraining = async () => {
        if (!selectedImage) {
            Alert.alert('请先选择风格图');
            return;
        }

        setUploading(true);
        try {
            const result = await uploadStyleAndTrain(
                selectedImage,
                modelName || 'Custom Style',
                {
                    imgSize: 256,
                    styleWeight: 20000,
                    contentWeight: 1.0,
                }
            );
            setTaskId(result.task_id);
            setTaskStatus(null);

            // 开始轮询训练进度
            if (pollingRef.current) clearInterval(pollingRef.current);
            pollingRef.current = setInterval(async () => {
                try {
                    const status = await fetchTrainingStatus(result.task_id);
                    setTaskStatus(status);

                    if (status.status === 'completed') {
                        if (pollingRef.current) clearInterval(pollingRef.current);
                        Alert.alert('训练完成!', `模型 "${status.model_name}" 已就绪，可以立即使用`, [
                            {
                                text: '去使用',
                                onPress: () => navigation.navigate('Camera', {
                                    mode: 'mobilestyle',
                                    modelId: result.task_id,
                                    modelName: status.model_name,
                                }),
                            },
                            { text: '好的' },
                        ]);
                        // 刷新首页模型列表
                        fetchModels().catch(() => { });
                    } else if (status.status === 'failed') {
                        if (pollingRef.current) clearInterval(pollingRef.current);
                        Alert.alert('训练失败', status.error || '未知错误');
                    }
                } catch (error) {
                    // 轮询失败不弹窗
                }
            }, 3000);
        } catch (error: any) {
            Alert.alert('训练启动失败', error.message || '请检查服务器连接');
        } finally {
            setUploading(false);
        }
    };

    const formatTime = (seconds: number) => {
        if (seconds < 60) return `${seconds}s`;
        const m = Math.floor(seconds / 60);
        const s = seconds % 60;
        return `${m}m ${s}s`;
    };

    return (
        <ScrollView style={styles.container} contentContainerStyle={styles.content}>
            <Text style={styles.title}>🧪 训练新风格</Text>
            <Text style={styles.subtitle}>
                上传一张风格图，AI 将学习这种风格（约需 3 分钟）
            </Text>

            {/* 风格图选择 */}
            <TouchableOpacity style={styles.imagePicker} onPress={pickImage}>
                {selectedImage ? (
                    <Image source={{ uri: selectedImage }} style={styles.previewImage} />
                ) : (
                    <View style={styles.placeholder}>
                        <Text style={styles.placeholderIcon}>🖼️</Text>
                        <Text style={styles.placeholderText}>点击选择风格图</Text>
                        <Text style={styles.placeholderHint}>支持 JPG/PNG 格式</Text>
                    </View>
                )}
            </TouchableOpacity>

            {/* 训练参数 */}
            {selectedImage && !taskId && (
                <View style={styles.paramsBox}>
                    <Text style={styles.paramLabel}>模型名称</Text>
                    <Text style={styles.paramValue}>
                        {modelName || 'Custom Style'}
                    </Text>

                    <View style={styles.paramRow}>
                        <Text style={styles.paramInfo}>📐 图像尺寸: 256×256</Text>
                        <Text style={styles.paramInfo}>⚖️ 风格权重: 20000</Text>
                        <Text style={styles.paramInfo}>⏱️ 预计耗时: 约3分钟</Text>
                    </View>

                    <TouchableOpacity
                        style={[styles.trainButton, uploading && styles.trainButtonDisabled]}
                        onPress={startTraining}
                        disabled={uploading}
                    >
                        {uploading ? (
                            <ActivityIndicator color="#fff" />
                        ) : (
                            <Text style={styles.trainButtonText}>🚀 开始训练</Text>
                        )}
                    </TouchableOpacity>
                </View>
            )}

            {/* 训练进度 */}
            {taskId && taskStatus && (
                <View style={styles.progressBox}>
                    <Text style={styles.progressTitle}>
                        {taskStatus.status === 'preparing'
                            ? '⏳ 准备中...'
                            : taskStatus.status === 'loading_data'
                                ? '📦 加载数据...'
                                : taskStatus.status === 'training'
                                    ? '🔄 训练中...'
                                    : taskStatus.status === 'completed'
                                        ? '✅ 训练完成!'
                                        : '❌ 训练失败'}
                    </Text>

                    {taskStatus.status === 'training' && taskStatus.progress && (
                        <>
                            {/* 进度条 */}
                            <View style={styles.progressBarBg}>
                                <View
                                    style={[
                                        styles.progressBarFill,
                                        {
                                            width: `${Math.max(
                                                5,
                                                (taskStatus.progress.epoch / taskStatus.progress.max_epochs) * 100
                                            )}%`,
                                        },
                                    ]}
                                />
                            </View>

                            <View style={styles.statsGrid}>
                                <View style={styles.statItem}>
                                    <Text style={styles.statValue}>
                                        {taskStatus.progress.epoch}/{taskStatus.progress.max_epochs}
                                    </Text>
                                    <Text style={styles.statLabel}>轮次</Text>
                                </View>
                                <View style={styles.statItem}>
                                    <Text style={styles.statValue}>
                                        {taskStatus.progress.total_loss?.toFixed(1) || '...'}
                                    </Text>
                                    <Text style={styles.statLabel}>损失</Text>
                                </View>
                                <View style={styles.statItem}>
                                    <Text style={styles.statValue}>
                                        {formatTime(taskStatus.progress.eta_s)}
                                    </Text>
                                    <Text style={styles.statLabel}>预计剩余</Text>
                                </View>
                                <View style={styles.statItem}>
                                    <Text style={styles.statValue}>
                                        {taskStatus.progress.epoch_time_s}s/轮
                                    </Text>
                                    <Text style={styles.statLabel}>速度</Text>
                                </View>
                            </View>

                            <View style={styles.lossDetails}>
                                <Text style={styles.lossText}>
                                    📊 内容损失: {taskStatus.progress.content_loss?.toFixed(2)}
                                </Text>
                                <Text style={styles.lossText}>
                                    🎨 风格损失: {((taskStatus.progress.style_loss ?? 0) * 20000).toFixed(2)}
                                </Text>
                                <Text style={styles.lossText}>
                                    📈 LR: {taskStatus.progress.lr ? taskStatus.progress.lr.toExponential(2) : '...'}
                                </Text>
                            </View>
                        </>
                    )}

                    {taskStatus.status === 'completed' && (
                        <View style={styles.completedBox}>
                            <Text style={styles.completedText}>
                                🎉 训练完成! 模型 "{taskStatus.model_name}" 已就绪
                            </Text>
                            <TouchableOpacity
                                style={styles.useButton}
                                onPress={() =>
                                    navigation.navigate('Camera', {
                                        mode: 'mobilestyle',
                                        modelId: taskId,
                                        modelName: taskStatus.model_name,
                                    })
                                }
                            >
                                <Text style={styles.useButtonText}>📸 立即使用</Text>
                            </TouchableOpacity>
                            <TouchableOpacity
                                style={styles.backButton}
                                onPress={() => {
                                    if (pollingRef.current) clearInterval(pollingRef.current);
                                    setTaskId(null);
                                    setTaskStatus(null);
                                    setSelectedImage(null);
                                }}
                            >
                                <Text style={styles.backButtonText}>训练另一个</Text>
                            </TouchableOpacity>
                        </View>
                    )}

                    {taskStatus.status === 'failed' && (
                        <View style={styles.failedBox}>
                            <Text style={styles.failedText}>❌ {taskStatus.error || '训练失败'}</Text>
                            <TouchableOpacity
                                style={styles.retryButton}
                                onPress={() => {
                                    setTaskId(null);
                                    setTaskStatus(null);
                                }}
                            >
                                <Text style={styles.retryButtonText}>重试</Text>
                            </TouchableOpacity>
                        </View>
                    )}
                </View>
            )}

            {/* 返回 */}
            <TouchableOpacity style={styles.navBack} onPress={() => navigation.goBack()}>
                <Text style={styles.navBackText}>← 返回</Text>
            </TouchableOpacity>
        </ScrollView>
    );
}

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#0a0a0f',
    },
    content: {
        padding: 20,
        paddingTop: 50,
        paddingBottom: 40,
    },
    title: {
        fontSize: 28,
        fontWeight: '800',
        color: '#fff',
    },
    subtitle: {
        fontSize: 14,
        color: '#888',
        marginTop: 8,
        marginBottom: 24,
        lineHeight: 20,
    },
    imagePicker: {
        width: '100%',
        height: 200,
        backgroundColor: '#1a1a2e',
        borderRadius: 16,
        overflow: 'hidden',
        borderWidth: 2,
        borderColor: '#2a2a3e',
        borderStyle: 'dashed',
    },
    previewImage: {
        width: '100%',
        height: '100%',
        resizeMode: 'cover',
    },
    placeholder: {
        flex: 1,
        justifyContent: 'center',
        alignItems: 'center',
    },
    placeholderIcon: {
        fontSize: 48,
    },
    placeholderText: {
        color: '#aaa',
        fontSize: 16,
        marginTop: 8,
    },
    placeholderHint: {
        color: '#555',
        fontSize: 12,
        marginTop: 4,
    },
    paramsBox: {
        marginTop: 20,
        backgroundColor: '#1a1a2e',
        borderRadius: 14,
        padding: 16,
    },
    paramLabel: {
        color: '#aaa',
        fontSize: 13,
    },
    paramValue: {
        color: '#fff',
        fontSize: 18,
        fontWeight: '600',
        marginTop: 4,
    },
    paramRow: {
        marginTop: 12,
    },
    paramInfo: {
        color: '#777',
        fontSize: 13,
        marginTop: 4,
    },
    trainButton: {
        backgroundColor: '#6C63FF',
        borderRadius: 12,
        padding: 16,
        alignItems: 'center',
        marginTop: 16,
    },
    trainButtonDisabled: {
        opacity: 0.6,
    },
    trainButtonText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '700',
    },
    progressBox: {
        marginTop: 20,
        backgroundColor: '#1a1a2e',
        borderRadius: 14,
        padding: 16,
    },
    progressTitle: {
        color: '#fff',
        fontSize: 18,
        fontWeight: '700',
        marginBottom: 16,
    },
    progressBarBg: {
        height: 8,
        backgroundColor: '#2a2a3e',
        borderRadius: 4,
        overflow: 'hidden',
        marginBottom: 16,
    },
    progressBarFill: {
        height: '100%',
        backgroundColor: '#6C63FF',
        borderRadius: 4,
    },
    statsGrid: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        marginBottom: 16,
    },
    statItem: {
        alignItems: 'center',
        flex: 1,
    },
    statValue: {
        color: '#fff',
        fontSize: 18,
        fontWeight: '700',
    },
    statLabel: {
        color: '#777',
        fontSize: 11,
        marginTop: 4,
    },
    lossDetails: {
        backgroundColor: '#111128',
        borderRadius: 10,
        padding: 12,
    },
    lossText: {
        color: '#aaa',
        fontSize: 13,
        marginTop: 4,
        fontFamily: 'monospace',
    },
    completedBox: {
        alignItems: 'center',
        paddingVertical: 10,
    },
    completedText: {
        color: '#4CAF50',
        fontSize: 16,
        fontWeight: '600',
        textAlign: 'center',
        marginBottom: 16,
    },
    useButton: {
        backgroundColor: '#4CAF50',
        borderRadius: 10,
        padding: 14,
        paddingHorizontal: 30,
    },
    useButtonText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '700',
    },
    backButton: {
        marginTop: 12,
        padding: 10,
    },
    backButtonText: {
        color: '#888',
        fontSize: 14,
    },
    failedBox: {
        alignItems: 'center',
        paddingVertical: 10,
    },
    failedText: {
        color: '#ff4444',
        fontSize: 16,
        marginBottom: 16,
        textAlign: 'center',
    },
    retryButton: {
        backgroundColor: '#444',
        borderRadius: 10,
        padding: 14,
        paddingHorizontal: 30,
    },
    retryButtonText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '600',
    },
    navBack: {
        padding: 16,
        alignItems: 'center',
        marginTop: 12,
    },
    navBackText: {
        color: '#888',
        fontSize: 16,
    },
});