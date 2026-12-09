import os
import gc
import time
import numpy as np
import scipy.io as sio
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Conv2D, BatchNormalization, Add, Subtract,
    Flatten, Reshape, LayerNormalization, MultiHeadAttention
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from tensorflow.keras import mixed_precision
from transformers import TFGPT2Model
import shap
import matplotlib.pyplot as plt

# =============================================================================
# 1. 环境与GPU配置
# =============================================================================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU Memory Growth set to True")
    except RuntimeError as e:
        print(e)

# 启用混合精度训练
mixed_precision.set_global_policy("mixed_float16")
print("Mixed Precision Policy set to 'mixed_float16'")


# =============================================================================
# 2. 数据加载与模型定义
# =============================================================================

# --- 数据加载函数 ---
def load_dataset(filepath, data_num, Nx, Ny, snr, snr1):
    print(f"Loading dataset from: {filepath}")
    data = sio.loadmat(filepath)
    channel = data['Channel_mat']
    H_radar = data['Channel_y_radar_mat01']

    P = 10 ** (snr / 10.0)
    P1 = 10 ** (snr1 / 10.0)
    H_noisy_in = np.zeros((data_num, Nx, Ny, 2), dtype=np.float32)
    H_true_out = np.zeros((data_num, Nx, Ny, 2), dtype=np.float32)
    H_radar_noisy = np.zeros((data_num, Nx, Ny, 2), dtype=np.float32)

    for i in range(data_num):
        h = channel[i]
        H = np.reshape(h, (Nx, Ny))
        H_true_out[i, :, :, 0] = np.real(H)
        H_true_out[i, :, :, 1] = np.imag(H)

        noise = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
        H_noisy = H + noise / np.sqrt(P)
        H_noisy_in[i, :, :, 0] = np.real(H_noisy)
        H_noisy_in[i, :, :, 1] = np.imag(H_noisy)

        h_radar = H_radar[i]
        H_r = np.reshape(h_radar, (Nx, Ny))
        noise_radar = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
        H_radar_noisy_c = H_r+noise_radar / np.sqrt(P1)
        H_radar_noisy[i, :, :, 0] = np.real(H_radar_noisy_c)
        H_radar_noisy[i, :, :, 1] = np.imag(H_radar_noisy_c)

    print("Dataset Shapes:", H_noisy_in.shape, H_true_out.shape, H_radar_noisy.shape)
    return H_noisy_in, H_true_out, H_radar_noisy


# --- 自定义Attention层 ---
def EnhancedMixedDomainAttention(inputs, query_data, num_heads, ff_dim, rate=0.1):
    cross_attn = MultiHeadAttention(num_heads=num_heads, key_dim=inputs.shape[-1])
    cross_out = cross_attn(query_data, inputs)
    cross_out = Dropout(rate)(cross_out)
    x = LayerNormalization(epsilon=1e-6)(inputs + cross_out)

    channel_attn = MultiHeadAttention(num_heads=num_heads, key_dim=x.shape[-1])
    channel_out = channel_attn(x, x)
    channel_out = Dropout(rate)(channel_out)
    channel_out = LayerNormalization(epsilon=1e-6)(channel_out + x)

    spatial_input = tf.transpose(x, perm=[0, 2, 1])
    spatial_attn = MultiHeadAttention(num_heads=num_heads, key_dim=x.shape[-2])
    spatial_out = spatial_attn(spatial_input, spatial_input)
    spatial_out = tf.transpose(spatial_out, perm=[0, 2, 1])
    spatial_out = Dropout(rate)(spatial_out)
    spatial_out = LayerNormalization(epsilon=1e-6)(spatial_out + x)

    fused = tf.concat([channel_out, spatial_out], axis=-1)
    fused = Dense(x.shape[-1])(fused)
    fused = Add()([fused, x])
    fused = LayerNormalization(epsilon=1e-6)(fused)

    ffn_output = Dense(ff_dim, activation='relu')(fused)
    ffn_output = Dense(x.shape[-1])(ffn_output)
    ffn_output = Dropout(rate)(ffn_output)
    output = LayerNormalization(epsilon=1e-6)(fused + ffn_output)
    return output


# --- 模型构建函数 ---
def build_gpt2_model_without_p(input_shape_noisy, input_shape_H_p, output_dim):
    input_noisy = Input(shape=input_shape_noisy, name="Communication_Input")
    input_p = Input(shape=input_shape_H_p, name="Radar_Input")

    def conv_block(x, filters=64):
        x = Conv2D(filters=filters, kernel_size=(3, 3), padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.1)(x)
        return x

    x_noisy = conv_block(input_noisy)
    x_p = conv_block(input_p)
    Nx, Ny = input_shape_noisy[0], input_shape_noisy[1]

    x_p_flat = Reshape((Nx * Ny, 64))(x_p)
    x_noisy_flat = Reshape((Nx * Ny, 64))(x_noisy)

    x_transformer = EnhancedMixedDomainAttention(x_noisy_flat, x_p_flat, num_heads=4, ff_dim=128)
    x_transformer = EnhancedMixedDomainAttention(x_transformer, x_p_flat, num_heads=4, ff_dim=128)

    x_noisy_flat_expanded = Dense(768)(x_transformer)

    gpt2 = TFGPT2Model.from_pretrained("gpt2")
    gpt2.trainable = True
    gpt2.transformer.wte.trainable = False
    gpt2.transformer.wpe.trainable = True
    for i in range(10):
        gpt2.transformer.h[i].trainable = False

    gpt_output = gpt2(input_ids=None, inputs_embeds=x_noisy_flat_expanded).last_hidden_state
    x = Dense(64)(gpt_output)
    x_gpt_reshaped = Reshape((Nx, Ny, 64))(x)

    x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', kernel_regularizer=l2(1e-4))(
        x_gpt_reshaped)
    x = BatchNormalization()(x)
    x = Dropout(0.1)(x)

    x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.1)(x)

    output = Conv2D(output_dim, (3, 3), padding='same', activation='linear')(x)
    denoised_output = Subtract()([input_noisy, output])

    model = Model(inputs=[input_noisy, input_p], outputs=denoised_output)
    return model


# --- 训练和测试辅助函数 ---
def train_model(model, train_data, val_split, batch_size, epochs, save_path):
    H_noisy_in, H_true_out, H_p = train_data
    adam = Adam(learning_rate=1e-3)
    model.compile(optimizer=adam, loss='mse')
    model.summary()

    checkpoint = ModelCheckpoint(save_path, monitor='val_loss', verbose=1, save_best_only=True, mode='min',
                                 save_weights_only=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=8, verbose=1, min_lr=1e-6)
    early_stop = EarlyStopping(monitor='val_loss', patience=9, verbose=1)

    model.fit(x=[H_noisy_in, H_p], y=H_true_out, validation_split=val_split, batch_size=batch_size, epochs=epochs,
              callbacks=[checkpoint, reduce_lr, early_stop], verbose=2)


def test_model(filepath, test_data_path, data_num_test, Nx, Ny, snr, snr1):
    H_noisy_in_test, H_true_out_test, H_p_test = load_dataset(test_data_path, data_num_test, Nx, Ny, snr, snr1)

    model = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
    model.load_weights(filepath)

    decoded_channel = model.predict([H_noisy_in_test, H_p_test])
    mse1 = np.mean((H_true_out_test - H_noisy_in_test) ** 2)
    mse2 = np.mean((H_true_out_test - decoded_channel) ** 2)
    norm_real = np.mean(H_true_out_test ** 2)

    nmse1 = mse1 / norm_real
    nmse2 = mse2 / norm_real

    print("Average NMSE (Noisy vs True):", nmse1)
    print("Average NMSE (Denoised vs True):", nmse2)


def clear_memory():
    tf.keras.backend.clear_session()
    gc.collect()

# =============================================================================
# 3. SHAP 分析专用函数
# =============================================================================

# build_scalar_output_model 函数
def build_scalar_output_model(base_model):
    orig_output = base_model.outputs[0]
    scalar_output = tf.reduce_sum(orig_output, axis=[1, 2, 3])
    scalar_model = Model(inputs=base_model.inputs, outputs=scalar_output)
    return scalar_model



def shap_explain_gpt2(model_weights_path, test_dataset_path, Nx, Ny, snr, snr1, run_index):
    print(f"\n===== 1. 加载模型 (Build a new model and load weights) - Run {run_index + 1} =====")
    input_shape_noisy = (Nx, Ny, 2)
    input_shape_H_p = (Nx, Ny, 2)


    tf.keras.backend.clear_session()
    gc.collect()

    base_model = build_gpt2_model_without_p(input_shape_noisy, input_shape_H_p, output_dim=2)
    base_model.load_weights(model_weights_path)
    print("模型结构构建并加载权重成功！")

    print("\n===== 2. 构建标量输出的包装模型 (解决性能问题) =====")
    model_for_shap = build_scalar_output_model(base_model)
    print("标量包装模型构建成功！")

    print("\n===== 3. 加载并准备数据 =====")

    H_noisy, H_true, H_p = load_dataset(test_dataset_path, data_num=200, Nx=Nx, Ny=Ny, snr=snr, snr1=snr1)

    background_size = 100
    ids = np.random.choice(H_noisy.shape[0], background_size, replace=False)
    background_inputs = [H_noisy[ids], H_p[ids]]
    print(f"背景数据准备完毕，样本数: {background_size}")

    print("\n===== 4. 初始化 GradientExplainer =====")
    explainer = shap.GradientExplainer(model_for_shap, background_inputs)

    test_samples_count = 20

    test_ids = np.random.choice(H_noisy.shape[0], test_samples_count, replace=False)
    test_inputs = [H_noisy[test_ids], H_p[test_ids]]
    print(f"将对 {test_samples_count} 个随机样本进行 SHAP 分析...")

    print("\n===== 5. 开始计算 SHAP 值 (这可能需要几分钟) =====")
    start_time = time.time()
    shap_values = explainer.shap_values(test_inputs)
    end_time = time.time()
    print(f"SHAP 计算成功！耗时: {end_time - start_time:.2f} 秒")

    shap_noisy = shap_values[0]
    shap_p = shap_values[1]

    importance_noisy = np.mean(np.abs(shap_noisy))
    importance_p = np.mean(np.abs(shap_p))
    total_importance = importance_noisy + importance_p + 1e-9

    print("\n===== 6. 分析结果 =====")
    print(f"通信数据 (Input 1) 全局贡献度: {importance_noisy:.6f} ({importance_noisy / total_importance * 100:.2f}%)")
    print(f"雷达数据 (Input 2) 全局贡献度: {importance_p:.6f}     ({importance_p / total_importance * 100:.2f}%)")

    print("\n===== 7. 生成并保存可视化结果 =====")
    plt.figure(figsize=(12, 5))


    plt.subplot(1, 2, 1)
    img_noisy_shap = np.linalg.norm(shap_noisy[0], axis=-1)
    plt.imshow(img_noisy_shap, cmap='viridis')
    plt.title("SHAP Heatmap for Communication Input")
    plt.colorbar(label="SHAP Value Magnitude")

    plt.subplot(1, 2, 2)
    img_p_shap = np.linalg.norm(shap_p[0], axis=-1)
    plt.imshow(img_p_shap, cmap='viridis')
    plt.title("SHAP Heatmap for Radar Input")
    plt.colorbar(label="SHAP Value Magnitude")

    plt.suptitle(f"Feature Importance Analysis (SNR_comm={snr}dB, SNR_radar={snr1}dB) - Run {run_index + 1}")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])


    save_filename = f'shap_result_snr{snr}_radar{snr1}_run_{run_index + 1}.png'
    plt.savefig(save_filename)
    print(f"结果图已保存为 {save_filename}")


    plt.close()

# =============================================================================
# 4. 主执行入口
# =============================================================================
if __name__ == "__main__":
    # --- 执行模式选择 ---
    EXECUTION_MODE = 'shap'  # <-- 保持为 'shap'

    # --- 全局参数 ---
    Nx = 16
    Ny = 16
    test_dataset_path = "ISAC_Channel_radar_near_L=K=3_X=1_256ANTS_2000.mat"
    # --- 文件路径和参数配置 ---
    model_save_path = 'best_weights_multiFiles.hdf5'

    if EXECUTION_MODE == 'train':
        print("--- Mode: Training ---")
        data_num_train = 50000

        # 加载训练数据
        data_train = load_dataset(train_dataset_path, data_num_train, Nx, Ny, snr=-5, snr1=20)

        # 构建并训练模型
        model = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
        train_model(model, data_train, val_split=0.1, batch_size=64, epochs=100, save_path=model_save_path)

        print("--- 训练结束 ---")
        clear_memory()

    elif EXECUTION_MODE == 'shap':
        print("--- Mode: SHAP Analysis (20 Runs) ---")

        # 定义要运行的次数
        num_runs = 200

        # 新增：使用 for 循环运行20次
        for i in range(num_runs):
            print(f"\n=============================================")
            print(f"=========== STARTING SHAP RUN {i + 1}/{num_runs} ===========")
            print(f"=============================================")

            shap_explain_gpt2(
                model_weights_path=model_save_path,
                test_dataset_path=test_dataset_path,
                Nx=Nx,
                Ny=Ny,
                snr=10,
                snr1=20,
                run_index=i 
            )

            print(f"\n=========== FINISHED SHAP RUN {i + 1}/{num_runs} ===========")

        print("\n--- All 20 SHAP analysis runs are complete. ---")

    else:
        print(f"错误: 未知的执行模式 '{EXECUTION_MODE}'. 请选择 'train', 'test', 或 'shap'.")
