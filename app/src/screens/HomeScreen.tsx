import React, { useState, useEffect } from 'react';
import {
    View,
    Text,
    FlatList,
    Image,
    TouchableOpacity,
    StyleSheet,
    ActivityIndicator,
    RefreshControl,
} from 'react-native';
import { fetchModels, getStylePreviewUrl } from '../services/api';
import { ModelInfo } from '../types';

export default function HomeScreen({ navigation }: any) {
    const [models, setModels] = useState<ModelInfo[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    const loadModels = async () => {
        setLoading(true);
        setError(null);
        try {
            const response = await fetchModels();
            setModels(response.models);
        } catch (err: any) {
            setError(`无法连接服务器: ${err.message}`);
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        loadModels();
    }, []);

    // 页面聚焦时刷新
    useEffect(() => {
        const unsubscribe = navigation.addListener('focus', () => {
            loadModels();
        });
        return unsubscribe;
    }, [navigation]);

    const renderModelCard = ({ item }: { item: ModelInfo }) => (
        <TouchableOpacity
            style={styles.card}
            onPress={() => navigation.navigate('Camera', {
                mode: 'mobilestyle',
                modelId: item.id,
                modelName: item.name,
            })}
        >
            <Image
                source={{ uri: getStylePreviewUrl(item.id, item.is_preset) }}
                style={styles.previewImage}
                resizeMode="cover"
            />
            <View style={styles.cardInfo}>
                <Text style={styles.modelName}>{item.name}</Text>
                <Text style={styles.modelTag}>
                    {item.is_preset ? '📦 预设' : '🎨 自定义'}
                </Text>
            </View>
        </TouchableOpacity>
    );

    if (loading && models.length === 0) {
        return (
            <View style={styles.center}>
                <ActivityIndicator size="large" color="#6C63FF" />
                <Text style={styles.loadingText}>正在连接服务器...</Text>
            </View>
        );
    }

    return (
        <View style={styles.container}>
            <View style={styles.header}>
                <Text style={styles.title}>🎨 Neural Style</Text>
                <Text style={styles.subtitle}>选择一种风格开始创作</Text>
            </View>

            {error && (
                <View style={styles.errorBox}>
                    <Text style={styles.errorText}>{error}</Text>
                    <TouchableOpacity style={styles.configButton} onPress={() => navigation.navigate('Settings')}>
                        <Text style={styles.configButtonText}>⚙️ 配置服务器</Text>
                    </TouchableOpacity>
                </View>
            )}

            <FlatList
                data={models}
                keyExtractor={(item) => item.id}
                renderItem={renderModelCard}
                numColumns={2}
                contentContainerStyle={styles.list}
                columnWrapperStyle={styles.row}
                refreshControl={
                    <RefreshControl refreshing={loading} onRefresh={loadModels} tintColor="#6C63FF" />
                }
                ListEmptyComponent={
                    !loading ? (
                        <View style={styles.emptyBox}>
                            <Text style={styles.emptyText}>还没有可用模型</Text>
                            <Text style={styles.emptyHint}>上传一张风格图让 AI 学习吧</Text>
                        </View>
                    ) : null
                }
            />

            {/* 底部操作栏 */}
            <View style={styles.bottomBar}>
                <TouchableOpacity
                    style={styles.actionButton}
                    onPress={() => navigation.navigate('Camera', {
                        mode: 'adain',
                        modelId: null,
                        modelName: 'AdaIN 实时风格',
                    })}
                >
                    <Text style={styles.actionIcon}>🎥</Text>
                    <Text style={styles.actionText}>AdaIN 实时</Text>
                </TouchableOpacity>

                <TouchableOpacity
                    style={styles.actionButton}
                    onPress={() => navigation.navigate('Train')}
                >
                    <Text style={styles.actionIcon}>🧪</Text>
                    <Text style={styles.actionText}>训练风格</Text>
                </TouchableOpacity>

                <TouchableOpacity
                    style={styles.actionButton}
                    onPress={() => navigation.navigate('Settings')}
                >
                    <Text style={styles.actionIcon}>⚙️</Text>
                    <Text style={styles.actionText}>服务器</Text>
                </TouchableOpacity>
            </View>
        </View>
    );
}

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: '#0a0a0f',
    },
    center: {
        flex: 1,
        backgroundColor: '#0a0a0f',
        justifyContent: 'center',
        alignItems: 'center',
        padding: 40,
    },
    header: {
        paddingTop: 50,
        paddingHorizontal: 20,
        paddingBottom: 10,
    },
    title: {
        fontSize: 32,
        fontWeight: '800',
        color: '#fff',
    },
    subtitle: {
        fontSize: 15,
        color: '#888',
        marginTop: 6,
    },
    loadingText: {
        color: '#888',
        marginTop: 12,
        fontSize: 15,
    },
    errorBox: {
        backgroundColor: '#2a0a0a',
        margin: 16,
        padding: 16,
        borderRadius: 12,
        alignItems: 'center',
    },
    errorText: {
        color: '#ff6b6b',
        fontSize: 14,
        textAlign: 'center',
    },
    configButton: {
        marginTop: 12,
        backgroundColor: '#6C63FF',
        paddingHorizontal: 20,
        paddingVertical: 10,
        borderRadius: 8,
    },
    configButtonText: {
        color: '#fff',
        fontSize: 14,
        fontWeight: '600',
    },
    list: {
        paddingHorizontal: 12,
        paddingBottom: 100,
    },
    row: {
        justifyContent: 'space-between',
        paddingHorizontal: 4,
    },
    card: {
        flex: 0.48,
        backgroundColor: '#1a1a2e',
        borderRadius: 14,
        overflow: 'hidden',
        marginBottom: 12,
        borderWidth: 1,
        borderColor: '#2a2a3e',
    },
    previewImage: {
        width: '100%',
        height: 130,
        backgroundColor: '#111',
    },
    cardInfo: {
        padding: 10,
    },
    modelName: {
        color: '#fff',
        fontSize: 14,
        fontWeight: '600',
    },
    modelTag: {
        color: '#6C63FF',
        fontSize: 12,
        marginTop: 4,
    },
    emptyBox: {
        padding: 40,
        alignItems: 'center',
    },
    emptyText: {
        color: '#888',
        fontSize: 16,
    },
    emptyHint: {
        color: '#555',
        fontSize: 13,
        marginTop: 8,
    },
    bottomBar: {
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        flexDirection: 'row',
        justifyContent: 'space-around',
        backgroundColor: '#111122',
        borderTopWidth: 1,
        borderTopColor: '#2a2a3e',
        paddingVertical: 10,
        paddingBottom: 30,
    },
    actionButton: {
        alignItems: 'center',
        paddingHorizontal: 20,
        paddingVertical: 8,
    },
    actionIcon: {
        fontSize: 24,
    },
    actionText: {
        color: '#aaa',
        fontSize: 12,
        marginTop: 4,
    },
});