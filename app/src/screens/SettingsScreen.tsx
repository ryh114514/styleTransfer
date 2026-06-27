import React, { useState, useEffect } from 'react';
import {
    View,
    Text,
    TextInput,
    TouchableOpacity,
    StyleSheet,
    ScrollView,
    Alert,
    ActivityIndicator,
} from 'react-native';
import { getServerConfig, setServerConfig, checkHealth } from '../services/api';

export default function SettingsScreen({ navigation }: any) {
    const config = getServerConfig();
    const [host, setHost] = useState(config.host);
    const [port, setPort] = useState(String(config.port));
    const [resolution, setResolution] = useState(String(config.resolution));
    const [alpha, setAlpha] = useState(String(config.alpha));
    const [testing, setTesting] = useState(false);
    const [serverStatus, setServerStatus] = useState<string | null>(null);

    const saveConfig = () => {
        setServerConfig({
            host: host.trim(),
            port: parseInt(port) || 8000,
            resolution: parseInt(resolution) || 256,
            alpha: parseFloat(alpha) || 1.0,
        });
        Alert.alert('已保存', '服务器配置已更新');
    };

    const testConnection = async () => {
        // 先保存当前配置
        setServerConfig({
            host: host.trim(),
            port: parseInt(port) || 8000,
        });

        setTesting(true);
        setServerStatus(null);
        try {
            const result = await checkHealth();
            if (result.gpu) {
                setServerStatus(
                    `✅ 连接成功\nGPU: ${result.gpu.name}\n显存: ${result.gpu.vram_gb}GB`
                );
            } else {
                setServerStatus('✅ 连接成功（CPU 模式，速度较慢）');
            }
        } catch (error: any) {
            setServerStatus(`❌ 连接失败: ${error.message || '未知错误'}`);
        } finally {
            setTesting(false);
        }
    };

    return (
        <ScrollView style={styles.container} contentContainerStyle={styles.content}>
            <Text style={styles.title}>⚙️ 服务器配置</Text>
            <Text style={styles.subtitle}>
                请输入后端服务器地址。在同一 Wi-Fi 下输入服务器电脑的 IP 地址。
            </Text>

            <Text style={styles.label}>服务器 IP 地址</Text>
            <TextInput
                style={styles.input}
                value={host}
                onChangeText={setHost}
                placeholder="例如: 192.168.1.100"
                placeholderTextColor="#888"
                autoCapitalize="none"
                autoCorrect={false}
            />

            <Text style={styles.label}>端口号</Text>
            <TextInput
                style={styles.input}
                value={port}
                onChangeText={setPort}
                placeholder="8000"
                placeholderTextColor="#888"
                keyboardType="numeric"
            />

            <Text style={styles.sectionTitle}>🎨 处理参数</Text>

            <Text style={styles.label}>处理分辨率（短边像素）</Text>
            <Text style={styles.hint}>数值越大质量越高但速度越慢，推荐 128-512</Text>
            <TextInput
                style={styles.input}
                value={resolution}
                onChangeText={setResolution}
                placeholder="256"
                placeholderTextColor="#888"
                keyboardType="numeric"
            />

            <Text style={styles.label}>AdaIN 风格强度 (0~1)</Text>
            <Text style={styles.hint}>1.0 = 完全风格化，0.5 = 半透明混合</Text>
            <TextInput
                style={styles.input}
                value={alpha}
                onChangeText={setAlpha}
                placeholder="1.0"
                placeholderTextColor="#888"
                keyboardType="decimal-pad"
            />

            <TouchableOpacity style={styles.testButton} onPress={testConnection} disabled={testing}>
                {testing ? (
                    <ActivityIndicator color="#fff" />
                ) : (
                    <Text style={styles.buttonText}>🔍 测试连接</Text>
                )}
            </TouchableOpacity>

            {serverStatus && (
                <View style={styles.statusBox}>
                    <Text style={styles.statusText}>{serverStatus}</Text>
                </View>
            )}

            <TouchableOpacity style={styles.saveButton} onPress={saveConfig}>
                <Text style={styles.buttonText}>💾 保存配置</Text>
            </TouchableOpacity>

            <TouchableOpacity
                style={styles.backButton}
                onPress={() => navigation.goBack()}
            >
                <Text style={styles.backButtonText}>← 返回</Text>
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
        paddingBottom: 40,
    },
    title: {
        fontSize: 28,
        fontWeight: '700',
        color: '#fff',
        marginBottom: 8,
    },
    subtitle: {
        fontSize: 14,
        color: '#888',
        marginBottom: 24,
        lineHeight: 20,
    },
    sectionTitle: {
        fontSize: 18,
        fontWeight: '600',
        color: '#e0e0e0',
        marginTop: 16,
        marginBottom: 12,
    },
    label: {
        fontSize: 14,
        color: '#aaa',
        marginBottom: 6,
        marginTop: 12,
    },
    hint: {
        fontSize: 12,
        color: '#666',
        marginBottom: 4,
    },
    input: {
        backgroundColor: '#1a1a2e',
        borderRadius: 10,
        padding: 14,
        fontSize: 16,
        color: '#fff',
        borderWidth: 1,
        borderColor: '#333',
    },
    testButton: {
        backgroundColor: '#2196F3',
        borderRadius: 10,
        padding: 16,
        alignItems: 'center',
        marginTop: 20,
    },
    saveButton: {
        backgroundColor: '#4CAF50',
        borderRadius: 10,
        padding: 16,
        alignItems: 'center',
        marginTop: 16,
    },
    buttonText: {
        color: '#fff',
        fontSize: 16,
        fontWeight: '600',
    },
    statusBox: {
        backgroundColor: '#1a1a2e',
        borderRadius: 10,
        padding: 14,
        marginTop: 16,
        borderWidth: 1,
        borderColor: '#333',
    },
    statusText: {
        color: '#ccc',
        fontSize: 14,
        lineHeight: 22,
    },
    backButton: {
        padding: 16,
        alignItems: 'center',
        marginTop: 12,
    },
    backButtonText: {
        color: '#888',
        fontSize: 16,
    },
});