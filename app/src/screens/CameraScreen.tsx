import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
    View,
    Text,
    Image,
    TouchableOpacity,
    StyleSheet,
    Dimensions,
    Alert,
    Modal,
    FlatList,
    ActivityIndicator,
} from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as ImagePicker from 'expo-image-picker';
import { styleStreamService } from '../services/styleStream';
import {
    getServerConfig,
    fetchModels,
    uploadAdainStyle,
    getStylePreviewUrl,
} from '../services/api';
import { ModelInfo, StyleMode } from '../types';

const { width: SCREEN_WIDTH } = Dimensions.get('window');
const FRAME_INTERVAL = 67; // ~15 FPS capture rate

export default function CameraScreen({ route, navigation }: any) {
    const { mode: initialMode, modelId: initialModelId, modelName: initialModelName } =
        route.params || {};

    const [permission, requestPermission] = useCameraPermissions();
    const cameraRef = useRef<CameraView>(null);

    // 状态
    const [currentMode, setCurrentMode] = useState<StyleMode>(initialMode || 'adain');
    const [selectedModelId, setSelectedModelId] = useState<string | null>(initialModelId || null);
    const [selectedModelName, setSelectedModelName] = useState<string>(initialModelName || '');
    const [adainStylePath, setAdainStylePath] = useState<string | null>(null);
    const [isStreaming, setIsStreaming] = useState(false);
    const [streamStatus, setStreamStatus] = useState<string>('disconnected');
    const [fps, setFps] = useState(0);

    // ========== 双缓冲：避免 Image source 切换时的闪烁 ==========
    // 使用两个 Image 层交替显示，始终保留上一帧
    // 当新帧到达时，更新隐藏层的 source，然后切换可见层
    const [bufferA, setBufferA] = useState<string | null>(null);
    const [bufferB, setBufferB] = useState<string | null>(null);
    const [activeLayer, setActiveLayer] = useState<'a' | 'b'>('a');
    // 是否已有至少一帧（用于判断是否显示叠加层）
    const hasFrameRef = useRef(false);

    const [showStylePicker, setShowStylePicker] = useState(false);
    const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
    const [modelsLoading, setModelsLoading] = useState(false);

    // 帧捕获定时器
    const captureTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
    const styleInitializedRef = useRef(false);

    // ==================== 初始化 ====================

    useEffect(() => {
        // 请求相机权限
        if (!permission?.granted) {
            requestPermission();
        }
    }, [permission]);

    // 初始化风格迁移流
    const initStream = useCallback(() => {
        if (currentMode === 'mobilestyle' && !selectedModelId) {
            Alert.alert('请先选择风格模型');
            return;
        }
        if (currentMode === 'adain' && !adainStylePath) {
            Alert.alert('请先选择风格图');
            return;
        }

        styleInitializedRef.current = true;

        // 双缓冲帧回调：写入非活跃层，然后切换活跃层
        styleStreamService.setFrameCallback((base64) => {
            if (activeLayer === 'a') {
                // 当前 A 层可见 → 将新帧写入 B，然后切换到 B
                setBufferB(base64);
                setActiveLayer('b');
                // 更新 A 的 source 为最新帧，为下一次切换做准备
                // （延迟一帧，避免 B 还没渲染就切回来了）
                setTimeout(() => {
                    setBufferA(base64);
                }, 50);
            } else {
                // 当前 B 层可见 → 将新帧写入 A，然后切换到 A
                setBufferA(base64);
                setActiveLayer('a');
                setTimeout(() => {
                    setBufferB(base64);
                }, 50);
            }
            hasFrameRef.current = true;
        });

        styleStreamService.setStatusCallback((status, message) => {
            setStreamStatus(status);
            if (status === 'connected') {
                setIsStreaming(true);
                startCapture();
            } else if (status === 'disconnected' || status === 'error') {
                setIsStreaming(false);
                stopCapture();
            }
        });

        styleStreamService.setFpsCallback((fpsValue) => {
            setFps(fpsValue);
        });

        styleStreamService.connect(currentMode, {
            modelId: selectedModelId || undefined,
            stylePath: adainStylePath || undefined,
        });
    }, [currentMode, selectedModelId, adainStylePath, activeLayer]);

    // 清理
    useEffect(() => {
        return () => {
            stopCapture();
            styleStreamService.disconnect();
        };
    }, []);

    // ==================== 帧捕获 ====================

    const startCapture = () => {
        if (captureTimerRef.current) return;
        captureTimerRef.current = setInterval(captureFrame, FRAME_INTERVAL);
    };

    const stopCapture = () => {
        if (captureTimerRef.current) {
            clearInterval(captureTimerRef.current);
            captureTimerRef.current = null;
        }
    };

    const captureFrame = async () => {
        if (!cameraRef.current || !styleStreamService.getIsConnected()) return;

        try {
            const photo = await cameraRef.current.takePictureAsync({
                quality: 0.5,
                base64: true,
            });

            if (photo?.base64) {
                styleStreamService.sendFrame(photo.base64);
            }
        } catch (error) {
            // 帧捕获失败，静默处理
        }
    };

    // ==================== 模式切换 ====================

    const toggleMode = () => {
        stopCapture();
        styleStreamService.disconnect();
        setIsStreaming(false);
        // 清除双缓冲
        setBufferA(null);
        setBufferB(null);
        setActiveLayer('a');
        hasFrameRef.current = false;
        setFps(0);
        styleInitializedRef.current = false;

        setCurrentMode(prev => (prev === 'adain' ? 'mobilestyle' : 'adain'));
    };

    // ==================== 风格图选择（AdaIN） ====================

    const pickStyleImage = async () => {
        const result = await ImagePicker.launchImageLibraryAsync({
            mediaTypes: ImagePicker.MediaTypeOptions.Images,
            quality: 0.8,
        });

        if (!result.canceled && result.assets.length > 0) {
            const uri = result.assets[0].uri;
            try {
                const data = await uploadAdainStyle(uri);
                setAdainStylePath(data.style_path);
                Alert.alert('风格图已上传', '可以开始实时风格化');
            } catch (error: any) {
                Alert.alert('上传失败', error.message || '请检查服务器连接');
            }
        }
    };

    // ==================== 模型列表（MobileStyleNet） ====================

    const openStylePicker = async () => {
        setModelsLoading(true);
        setShowStylePicker(true);
        try {
            const response = await fetchModels();
            setAvailableModels(response.models);
        } catch (error) {
            Alert.alert('加载失败', '无法获取模型列表');
        } finally {
            setModelsLoading(false);
        }
    };

    const selectModel = (model: ModelInfo) => {
        setSelectedModelId(model.id);
        setSelectedModelName(model.name);
        setShowStylePicker(false);
    };

    // ==================== 开始/停止流 ====================

    const handleStartStop = () => {
        if (isStreaming) {
            stopCapture();
            styleStreamService.disconnect();
            setIsStreaming(false);
            setBufferA(null);
            setBufferB(null);
            setActiveLayer('a');
            hasFrameRef.current = false;
            setFps(0);
            styleInitializedRef.current = false;
        } else {
            initStream();
        }
    };

    // ==================== 权限检查 ====================

    if (!permission) {
        return (
            <View style={styles.center}>
                <ActivityIndicator size="large" color="#6C63FF" />
            </View>
        );
    }

    if (!permission.granted) {
        return (
            <View style={styles.center}>
                <Text style={styles.permissionText}>需要相机权限才能使用实时风格迁移</Text>
                <TouchableOpacity style={styles.permissionButton} onPress={requestPermission}>
                    <Text style={styles.permissionButtonText}>授予权限</Text>
                </TouchableOpacity>
            </View>
        );
    }

    // ==================== UI ====================

    return (
        <View style={styles.container}>
            {/* Camera Preview + 双缓冲风格化结果叠加 */}
            <View style={styles.cameraWrapper}>
                {/* CameraView：流式传输时隐藏（避免闪烁透出原始画面） */}
                <CameraView
                    ref={cameraRef}
                    style={[
                        styles.camera,
                        isStreaming && hasFrameRef.current && styles.cameraHidden,
                    ]}
                    facing="back"
                >
                    {null}
                </CameraView>

                {/* 黑色遮罩：流式传输时覆盖在 CameraView 之上，防止任何透出 */}
                {isStreaming && hasFrameRef.current && (
                    <View style={styles.blackBackdrop} />
                )}

                {/* 双缓冲 Image 层：始终同时存在，通过 opacity 切换 */}
                {isStreaming && hasFrameRef.current && (
                    <>
                        <Image
                            source={
                                bufferA
                                    ? { uri: `data:image/jpeg;base64,${bufferA}` }
                                    : undefined
                            }
                            style={[
                                styles.overlayResult,
                                { opacity: activeLayer === 'a' ? 1 : 0 },
                            ]}
                            resizeMode="cover"
                            fadeDuration={0}
                        />
                        <Image
                            source={
                                bufferB
                                    ? { uri: `data:image/jpeg;base64,${bufferB}` }
                                    : undefined
                            }
                            style={[
                                styles.overlayResult,
                                { opacity: activeLayer === 'b' ? 1 : 0 },
                            ]}
                            resizeMode="cover"
                            fadeDuration={0}
                        />
                    </>
                )}
            </View>

            {/* 顶部信息栏 */}
            <View style={styles.topBar}>
                <TouchableOpacity style={styles.backBtn} onPress={() => navigation.goBack()}>
                    <Text style={styles.backBtnText}>✕</Text>
                </TouchableOpacity>

                <View style={styles.modeIndicator}>
                    <Text style={styles.modeText}>
                        {currentMode === 'adain' ? '🎨 AdaIN' : '⚡ MobileStyle'}
                    </Text>
                    <Text style={styles.modelNameText}>
                        {currentMode === 'mobilestyle' ? selectedModelName || '未选择' : '任意风格'}
                    </Text>
                </View>

                {/* FPS 显示 */}
                {isStreaming && (
                    <View style={styles.fpsBox}>
                        <Text style={styles.fpsText}>{fps} FPS</Text>
                    </View>
                )}
            </View>

            {/* 连接状态 */}
            {streamStatus === 'connecting' && (
                <View style={styles.statusBanner}>
                    <ActivityIndicator size="small" color="#fff" />
                    <Text style={styles.statusText}>正在连接...</Text>
                </View>
            )}
            {streamStatus === 'error' && (
                <View style={[styles.statusBanner, styles.errorBanner]}>
                    <Text style={styles.statusText}>连接失败，请重试</Text>
                </View>
            )}

            {/* 底部控制栏 */}
            <View style={styles.bottomControls}>
                {/* 风格选择 */}
                <TouchableOpacity
                    style={styles.controlButton}
                    onPress={currentMode === 'adain' ? pickStyleImage : openStylePicker}
                >
                    <Text style={styles.controlIcon}>🎨</Text>
                    <Text style={styles.controlLabel}>风格</Text>
                </TouchableOpacity>

                {/* 开始/停止 */}
                <TouchableOpacity
                    style={[styles.mainButton, isStreaming && styles.mainButtonActive]}
                    onPress={handleStartStop}
                    disabled={!styleInitializedRef.current && !isStreaming &&
                        currentMode === 'mobilestyle' && !selectedModelId}
                >
                    <Text style={styles.mainButtonIcon}>
                        {isStreaming ? '⏹' : '▶'}
                    </Text>
                </TouchableOpacity>

                {/* 模式切换 */}
                <TouchableOpacity style={styles.controlButton} onPress={toggleMode}>
                    <Text style={styles.controlIcon}>🔄</Text>
                    <Text style={styles.controlLabel}>切换</Text>
                </TouchableOpacity>
            </View>

            {/* 风格选择弹窗 */}
            <Modal visible={showStylePicker} animationType="slide" transparent>
                <View style={styles.modalOverlay}>
                    <View style={styles.modalContent}>
                        <View style={styles.modalHeader}>
                            <Text style={styles.modalTitle}>选择风格模型</Text>
                            <TouchableOpacity onPress={() => setShowStylePicker(false)}>
                                <Text style={styles.modalClose}>✕</Text>
                            </TouchableOpacity>
                        </View>

                        {modelsLoading ? (
                            <ActivityIndicator size="large" color="#6C63FF" style={{ marginTop: 40 }} />
                        ) : (
                            <FlatList
                                data={availableModels}
                                keyExtractor={(item) => item.id}
                                renderItem={({ item }) => (
                                    <TouchableOpacity
                                        style={[
                                            styles.modelItem,
                                            selectedModelId === item.id && styles.modelItemSelected,
                                        ]}
                                        onPress={() => selectModel(item)}
                                    >
                                        <Image
                                            source={{ uri: getStylePreviewUrl(item.id, item.is_preset) }}
                                            style={styles.modelThumb}
                                        />
                                        <View style={styles.modelItemInfo}>
                                            <Text style={styles.modelItemName}>{item.name}</Text>
                                            <Text style={styles.modelItemTag}>
                                                {item.is_preset ? '📦 预设' : '🎨 自定义'}
                                            </Text>
                                        </View>
                                    </TouchableOpacity>
                                )}
                            />
                        )}
                    </View>
                </View>
            </Modal>
        </View>
    );
}

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#000',
    },
    center: {
        flex: 1,
        backgroundColor: '#0a0a0f',
        justifyContent: 'center',
        alignItems: 'center',
        padding: 40,
    },
    cameraWrapper: {
        flex: 1,
        backgroundColor: '#000',
    },
    camera: {
        flex: 1,
        width: '100%',
    },
    cameraHidden: {
        opacity: 0,
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
    },
    blackBackdrop: {
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        backgroundColor: '#000',
        zIndex: 1,
    },
    overlayResult: {
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        zIndex: 2,
    },
    topBar: {
        position: 'absolute',
        top: 0,
        left: 0,
        right: 0,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingTop: 50,
        paddingHorizontal: 16,
        paddingBottom: 10,
        backgroundColor: 'rgba(0,0,0,0.5)',
        zIndex: 10,
    },
    backBtn: {
        width: 40,
        height: 40,
        borderRadius: 20,
        backgroundColor: 'rgba(0,0,0,0.6)',
        justifyContent: 'center',
        alignItems: 'center',
    },
    backBtnText: {
        color: '#fff',
        fontSize: 20,
        fontWeight: '700',
    },
    modeIndicator: {
        alignItems: 'center',
    },
    modeText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '700',
    },
    modelNameText: {
        color: '#aaa',
        fontSize: 12,
        marginTop: 2,
    },
    fpsBox: {
        backgroundColor: 'rgba(0,255,0,0.3)',
        paddingHorizontal: 10,
        paddingVertical: 4,
        borderRadius: 12,
    },
    fpsText: {
        color: '#0f0',
        fontSize: 14,
        fontWeight: '700',
    },
    statusBanner: {
        position: 'absolute',
        top: 120,
        left: 20,
        right: 20,
        backgroundColor: 'rgba(0,0,0,0.7)',
        borderRadius: 10,
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 10,
        gap: 8,
        zIndex: 10,
    },
    errorBanner: {
        backgroundColor: 'rgba(255,0,0,0.5)',
    },
    statusText: {
        color: '#fff',
        fontSize: 14,
    },
    bottomControls: {
        position: 'absolute',
        bottom: 40,
        left: 0,
        right: 0,
        flexDirection: 'row',
        justifyContent: 'space-around',
        alignItems: 'center',
        paddingHorizontal: 20,
        zIndex: 10,
    },
    controlButton: {
        alignItems: 'center',
        backgroundColor: 'rgba(0,0,0,0.5)',
        padding: 12,
        borderRadius: 14,
        minWidth: 70,
    },
    controlIcon: {
        fontSize: 24,
    },
    controlLabel: {
        color: '#fff',
        fontSize: 11,
        marginTop: 4,
    },
    mainButton: {
        width: 70,
        height: 70,
        borderRadius: 35,
        backgroundColor: '#6C63FF',
        justifyContent: 'center',
        alignItems: 'center',
    },
    mainButtonActive: {
        backgroundColor: '#ff4444',
    },
    mainButtonIcon: {
        fontSize: 28,
        color: '#fff',
    },
    permissionText: {
        color: '#fff',
        fontSize: 16,
        textAlign: 'center',
        marginBottom: 20,
    },
    permissionButton: {
        backgroundColor: '#6C63FF',
        paddingHorizontal: 24,
        paddingVertical: 12,
        borderRadius: 10,
    },
    permissionButtonText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '600',
    },
    modalOverlay: {
        flex: 1,
        backgroundColor: 'rgba(0,0,0,0.7)',
        justifyContent: 'flex-end',
    },
    modalContent: {
        backgroundColor: '#111122',
        borderTopLeftRadius: 20,
        borderTopRightRadius: 20,
        maxHeight: '60%',
        paddingBottom: 30,
    },
    modalHeader: {
        flexDirection: 'row',
        justifyContent: 'space-between',
        alignItems: 'center',
        padding: 20,
        borderBottomWidth: 1,
        borderBottomColor: '#2a2a3e',
    },
    modalTitle: {
        color: '#fff',
        fontSize: 18,
        fontWeight: '700',
    },
    modalClose: {
        color: '#888',
        fontSize: 24,
        padding: 4,
    },
    modelItem: {
        flexDirection: 'row',
        alignItems: 'center',
        padding: 14,
        borderBottomWidth: 1,
        borderBottomColor: '#1a1a2e',
    },
    modelItemSelected: {
        backgroundColor: '#1a1a3e',
        borderLeftWidth: 3,
        borderLeftColor: '#6C63FF',
    },
    modelThumb: {
        width: 50,
        height: 50,
        borderRadius: 8,
        backgroundColor: '#222',
    },
    modelItemInfo: {
        marginLeft: 12,
    },
    modelItemName: {
        color: '#fff',
        fontSize: 15,
        fontWeight: '600',
    },
    modelItemTag: {
        color: '#6C63FF',
        fontSize: 12,
        marginTop: 4,
    },
});