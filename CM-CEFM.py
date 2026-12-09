import os
import gc
import tensorflow as tf

from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, Dropout, Flatten, Reshape, Subtract,
                                     Dense, Add, LayerNormalization, MultiHeadAttention)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import numpy as np
import scipy.io as sio
import os

# ---------------- GPU & mixed precision ----------------
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 修改为你的 GPU id
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")

# ---------------- 全局参数 ----------------
N = 256
Nx = 16
Ny = 16
input_dim = (Nx, Ny, 2)
input_dim01 = (Nx, Ny, 2)
output_dim = 2




def load_dataset_multi_snr_multi_files(filepaths, radar_keys, data_num_per_file, Nx, Ny, snr_list, snr_ratios,
                                       snr1_fixed=20):
    """
    修改版：增加了详细的样本分配打印。
    """
    assert len(filepaths) == len(radar_keys), "filepaths 与 radar_keys 数量不匹配"
    assert len(snr_list) == len(snr_ratios), "snr_list 与 snr_ratios 长度必须一致"

    total_ratio = sum(snr_ratios)
    assert total_ratio <= 1.0 + 1e-5, f"snr_ratios 之和 ({total_ratio}) 不能超过 1"

    num_files = len(filepaths)

    # 1. 预先计算每个文件在各个 SNR 下具体要取多少个样本
    counts_per_snr = [int(data_num_per_file * r) for r in snr_ratios]

    # 每个文件实际会被用到的样本总数
    samples_per_file_kept = sum(counts_per_snr)

    # 所有文件加起来的总样本数
    data_num_total = samples_per_file_kept * num_files

    print(f"\n[INIT] 每个文件抽取样本数: {samples_per_file_kept}/{data_num_per_file} (使用率: {total_ratio:.2%})")
    print(f"[INIT] 总数据集大小: {data_num_total}")

    # === 新增：打印具体的分配计划 ===
    print("-" * 50)
    print(f"[PLAN] 单个文件的样本分配详情 (Total: {samples_per_file_kept}):")
    for s_val, c_val, r_val in zip(snr_list, counts_per_snr, snr_ratios):
        print(f"  SNR: {s_val:2d} dB | 比例: {r_val:.2f} | 样本数: {c_val}")
    print("-" * 50)
    # ==============================

    # 预分配内存
    H_noisy_in = np.zeros((data_num_total, Nx, Ny, 2), dtype=np.float32)
    H_true_out = np.zeros((data_num_total, Nx, Ny, 2), dtype=np.float32)
    H_radar_noisy = np.zeros((data_num_total, Nx, Ny, 2), dtype=np.float32)

    P1 = 10 ** (snr1_fixed / 10.0)
    global_write_idx = 0

    for file_idx, (filepath, radar_key) in enumerate(zip(filepaths, radar_keys)):
        print(f"\n[LOAD] File {file_idx + 1}/{num_files}: {os.path.basename(filepath)}")
        data = sio.loadmat(filepath)
        channel = data['Channel_mat']
        H_radar = data[radar_key]

        current_file_total = channel.shape[0]
        assert current_file_total >= data_num_per_file, f"{filepath} 样本数不足 {data_num_per_file}"

        # 针对当前文件，随机打乱索引
        all_indices = np.arange(data_num_per_file)
        np.random.shuffle(all_indices)

        file_read_ptr = 0

        for i, snr in enumerate(snr_list):
            count = counts_per_snr[i]

            # 获取当前 SNR 对应的数据索引片段
            indices = all_indices[file_read_ptr: file_read_ptr + count]
            file_read_ptr += count

            # 确定在输出大数组中的写入范围
            start = global_write_idx
            end = global_write_idx + count

            P = 10 ** (snr / 10.0)

            # === 这里取消了注释，可以查看每个 SNR 的生成情况 ===
            print(f"  -> [GEN] SNR={snr:2d} dB | Count={count:4d} | Global Idx={start}:{end}")

            for j, k in enumerate(indices):
                # --- 通信信道 ---
                h = channel[k]
                H = np.reshape(h, (Nx, Ny))
                H_true_out[start + j, :, :, 0] = np.real(H)
                H_true_out[start + j, :, :, 1] = np.imag(H)

                noise = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
                H_noisy = H + noise / np.sqrt(P)
                H_noisy_in[start + j, :, :, 0] = np.real(H_noisy)
                H_noisy_in[start + j, :, :, 1] = np.imag(H_noisy)

                # --- 雷达通道 ---
                h_radar = H_radar[k]
                H_r = np.reshape(h_radar, (Nx, Ny))

                noise_radar = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
                H_radar_noisy_c = H_r + noise_radar / np.sqrt(P1)
                H_radar_noisy[start + j, :, :, 0] = np.real(H_radar_noisy_c)
                H_radar_noisy[start + j, :, :, 1] = np.imag(H_radar_noisy_c)

            global_write_idx += count

    print(f"\n[SUMMARY] Total samples generated={data_num_total}")

    # 全局打乱
    shuffle_indices = np.random.permutation(data_num_total)
    H_noisy_in = H_noisy_in[shuffle_indices]
    H_true_out = H_true_out[shuffle_indices]
    H_radar_noisy = H_radar_noisy[shuffle_indices]

    return H_noisy_in, H_true_out, H_radar_noisy, 1.0


# ============================================================
# 多文件测试数据加载
# ============================================================
def load_dataset_multi_files_for_test(filepaths, radar_keys, data_num_per_file, Nx, Ny, snr_test, snr1_fixed=20):
    """
    多文件测试集加载（无归一化），每个文件读取 data_num_per_file 个样本。
    每个文件在同一个 snr_test 下生成噪声。
    """
    assert len(filepaths) == len(radar_keys), "filepaths 与 radar_keys 数量不匹配"
    num_files = len(filepaths)
    total_num = data_num_per_file * num_files

    H_noisy_in = np.zeros((total_num, Nx, Ny, 2), dtype=np.float32)
    H_true_out = np.zeros((total_num, Nx, Ny, 2), dtype=np.float32)
    H_radar_noisy = np.zeros((total_num, Nx, Ny, 2), dtype=np.float32)

    P = 10 ** (snr_test / 10.0)
    P1 = 10 ** (snr1_fixed / 10.0)
    offset = 0

    for file_idx, (filepath, radar_key) in enumerate(zip(filepaths, radar_keys)):
        print(f"\n[TEST LOAD] File {file_idx + 1}/{num_files}: {os.path.basename(filepath)}")
        data = sio.loadmat(filepath)
        channel = data['Channel_mat']
        H_radar = data[radar_key]

        assert channel.shape[0] >= data_num_per_file, f"{filepath} 样本数不足 {data_num_per_file}"

        for i in range(data_num_per_file):
            idx = offset + i
            h = channel[i]
            H = np.reshape(h, (Nx, Ny))
            H_true_out[idx, :, :, 0] = np.real(H)
            H_true_out[idx, :, :, 1] = np.imag(H)

            noise = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
            H_noisy = H + noise / np.sqrt(P)
            H_noisy_in[idx, :, :, 0] = np.real(H_noisy)
            H_noisy_in[idx, :, :, 1] = np.imag(H_noisy)

            h_radar = H_radar[i]
            H_r = np.reshape(h_radar, (Nx, Ny))
            noise_radar = (np.random.randn(Nx, Ny) + 1j * np.random.randn(Nx, Ny)) / np.sqrt(2)
            H_radar_noisy_c = H_r + noise_radar / np.sqrt(P1)
            H_radar_noisy[idx, :, :, 0] = np.real(H_radar_noisy_c)
            H_radar_noisy[idx, :, :, 1] = np.imag(H_radar_noisy_c)

        offset += data_num_per_file

    print(f"[TEST SUMMARY] Total test samples={total_num}, snr_test={snr_test} dB (Radar SNR={snr1_fixed} dB)")
    return H_noisy_in, H_true_out, H_radar_noisy


def test_model_multi_files(filepath, filepaths, radar_keys, data_num_per_file, Nx, Ny, snr_test, snr1_fixed):
    """
    测试模型：从多个文件加载测试集
    """
    H_noisy_in_test, H_true_out_test, H_p_test = load_dataset_multi_files_for_test(
        filepaths, radar_keys, data_num_per_file, Nx, Ny, snr_test, snr1_fixed)

    model = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
    model.load_weights(filepath)
    decoded_channel = model.predict([H_noisy_in_test, H_p_test], batch_size=64, verbose=0)

    mse1 = np.mean((H_true_out_test - H_noisy_in_test) ** 2)
    mse2 = np.mean((H_true_out_test - decoded_channel) ** 2)
    norm_real = np.mean(H_true_out_test ** 2)

    nmse1 = mse1 / (norm_real + 1e-12)
    nmse2 = mse2 / (norm_real + 1e-12)

    print(f"[TEST RESULT] SNR={snr_test} dB  |  NMSE(noisy)={nmse1:.6e}  NMSE(denoised)={nmse2:.6e}")
    return nmse1, nmse2



# ============================================================
# 模型定义
# ============================================================
def EnhancedMixedDomainAttention(inputs, query_data, num_heads, ff_dim, rate=0.1):
    cross_attn = MultiHeadAttention(num_heads=num_heads, key_dim=int(inputs.shape[-1]))
    cross_out = cross_attn(query_data, inputs)
    cross_out = Dropout(rate)(cross_out)
    x = LayerNormalization(epsilon=1e-6)(inputs + cross_out)

    channel_attn = MultiHeadAttention(num_heads=num_heads, key_dim=int(x.shape[-1]))
    channel_out = channel_attn(x, x)
    channel_out = Dropout(rate)(channel_out)
    channel_out = LayerNormalization(epsilon=1e-6)(channel_out + x)

    spatial_input = tf.transpose(x, perm=[0, 2, 1])
    spatial_attn = MultiHeadAttention(num_heads=num_heads, key_dim=int(x.shape[-2]))
    spatial_out = spatial_attn(spatial_input, spatial_input)
    spatial_out = tf.transpose(spatial_out, perm=[0, 2, 1])
    spatial_out = Dropout(rate)(spatial_out)
    spatial_out = LayerNormalization(epsilon=1e-6)(spatial_out + x)

    fused = tf.concat([channel_out, spatial_out], axis=-1)
    fused = Dense(int(x.shape[-1]))(fused)
    fused = Add()([fused, x])
    fused = LayerNormalization(epsilon=1e-6)(fused)

    ffn_output = Dense(ff_dim, activation='relu')(fused)
    ffn_output = Dense(int(x.shape[-1]))(ffn_output)
    ffn_output = Dropout(rate)(ffn_output)
    output = LayerNormalization(epsilon=1e-6)(fused + ffn_output)
    return output


def build_gpt2_model_without_p(input_shape_noisy,input_shape_H_p, output_dim):
    input_noisy = Input(shape=input_shape_noisy)  # (Nx, Ny, 2)
    input_p = Input(shape=input_shape_H_p)  # 感知数据输入
    def conv_block(x, filters=64):
        x = Conv2D(filters=filters, kernel_size=(3,3), padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.1)(x)
        return x

    x_noisy = conv_block(input_noisy)
    x_p = conv_block(input_p)
    Nx, Ny = input_shape_noisy[0], input_shape_noisy[1]
    x_p_flat = Reshape((Nx * Ny, 64))(x_p)  # (batch, seq_len, features)
    x_noisy_flat = Reshape((Nx * Ny,64))(x_noisy)  # (batch, seq_len, features)
    # 加入注意力机制

    x_transformer = EnhancedMixedDomainAttention(x_noisy_flat,x_p_flat, num_heads=4, ff_dim=128)
    x_transformer = EnhancedMixedDomainAttention(x_transformer,x_p_flat, num_heads=4, ff_dim=128)
    # # 使用全连接层扩展维度
    x_noisy_flat_expanded = Dense(768)(x_transformer)  # (batch_size, seq_len, 768)

    from transformers import TFGPT2Model

    gpt2 = TFGPT2Model.from_pretrained("gpt2")
    gpt2.trainable = True
    gpt2.transformer.wte.trainable = False
    gpt2.transformer.wpe.trainable = True
    for i in [0, 1,2,3,4,5,6,7,8,9]:
            gpt2.transformer.h[i].trainable = False
    gpt_output = gpt2(input_ids=None, inputs_embeds=x_noisy_flat_expanded).last_hidden_state
    x = Dense(64)(gpt_output)
    x_gpt_reshaped = Reshape((Nx,Ny, 64))(x)  # 改为 768，而不是 256

    x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', kernel_regularizer=l2(1e-4))(x_gpt_reshaped)
    x = BatchNormalization()(x)
    x = Dropout(0.1)(x)

    x = Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.1)(x)

    output = Conv2D(output_dim, (3,3), padding='same', activation='linear')(x)

    denoised_output = Subtract()([input_noisy, output])

    model = Model(inputs=[input_noisy,input_p], outputs=denoised_output)
    return model


# ============================================================
# 训练与测试
# ============================================================
def train_model(model, train_data, val_split, batch_size, epochs, save_path):
    H_noisy_in, H_true_out, H_p = train_data
    adam = Adam(learning_rate=1e-3)
    model.compile(optimizer=adam, loss='mse')
    model.summary()

    checkpoint = ModelCheckpoint(save_path, monitor='val_loss', verbose=1,
                                 save_best_only=True, mode='min', save_weights_only=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=8, verbose=1, min_lr=1e-9)
    early_stop = EarlyStopping(monitor='val_loss', patience=9, verbose=1)

    model.fit(x=[H_noisy_in, H_p], y=H_true_out,
              validation_split=val_split, batch_size=batch_size, epochs=epochs,
              callbacks=[checkpoint, reduce_lr, early_stop], verbose=2)


def test_model(filepath, test_data_path, data_num_test, Nx, Ny, snr_test, snr1_fixed, verbose=True):
    H_noisy_in_test, H_true_out_test, H_p_test = load_dataset_multi_files_for_test(test_data_path, data_num_test, Nx, Ny,
                                                                       snr_test, snr1_fixed=snr1_fixed)
    model = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
    model.load_weights(filepath)
    decoded_channel = model.predict([H_noisy_in_test, H_p_test], batch_size=64, verbose=0)

    mse1 = np.mean((H_true_out_test - H_noisy_in_test) ** 2)
    mse2 = np.mean((H_true_out_test - decoded_channel) ** 2)
    norm_real = np.mean(H_true_out_test ** 2)

    nmse1 = mse1 / (norm_real + 1e-12)
    nmse2 = mse2 / (norm_real + 1e-12)

    if verbose:
        print(f"[TEST] SNR={snr_test} dB  |  NMSE(noisy)={nmse1:.6e}  NMSE(denoised)={nmse2:.6e}")
    return nmse1, nmse2


def clear_memory():
    tf.keras.backend.clear_session()
    gc.collect()


# ============================================================
# 主流程
# ============================================================
# ================== 主流程 ==================
# ================== 主流程 ==================
if __name__ == "__main__":
    Nx = 16
    Ny = 16
    snr_list = [-5,0, 5, 10, 15, 20]
    snr_list1= [-5,0, 5, 10, 15, 20]
    # === 新增：定义每个 SNR 的样本比例 ===
    # 对应 [0dB, 5dB, 10dB, 15dB, 20dB]
    snr_ratios = [0.2, 0.2, 0.2, 0.2, 0.2]

    radar_snr_fixed = 15
    batch_size = 64
    epochs = 100
    val_split = 0.1


    # 六个训练数据路径
    filepaths = [
        "ISAC_Channel_radar_near_L=K=3_X=1_256ANTS_50000.mat",
        "ISAC_Channel_radar_near_L=K=3_X=2_256ANTS_50000.mat",
        "ISAC_Channel_radar_near_L=K=3_X=3_256ANTS_50000.mat",
        "ISAC_Channel_radar_near_L=K=6_X=1_256ANTS_50000.mat",
        "ISAC_Channel_radar_near_L=K=6_X=4_256ANTS_50000.mat",
        "ISAC_Channel_radar_near_L=K=6_X=6_256ANTS_50000.mat"
    ]

    radar_keys = [
        'Channel_y_radar_mat01',
        'Channel_y_radar_mat02',
        'Channel_y_radar_mat03',
        'Channel_y_radar_mat01',
        'Channel_y_radar_mat04',
        'Channel_y_radar_mat06'
    ]

    data_num_per_file = 50000

    print("[MAIN] Generating multi-file weighted-SNR training dataset...")

    # === 修改：传入 snr_ratios ===
    H_noisy_in_all, H_true_out_all, H_radar_noisy_all, scale = load_dataset_multi_snr_multi_files(
        filepaths, radar_keys, data_num_per_file, Nx, Ny, snr_list, snr_ratios, snr1_fixed=radar_snr_fixed
    )

    save_model_path_1 = 'best_weights_multiFiles.hdf5'  # 建议改个名区分一下

    model_1 = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
    train_model(model_1, (H_noisy_in_all, H_true_out_all, H_radar_noisy_all),
               val_split=val_split, batch_size=batch_size, epochs=epochs, save_path=save_model_path_1)


# ================== 多文件测试（分文件输出） ==================
print("Training finished. Start per-file testing...")

test_filepaths = [
    "ISAC_Channel_radar_near_L=K=3_X=1_256ANTS_2000.mat",
    "ISAC_Channel_radar_near_L=K=3_X=2_256ANTS_2000.mat",
    "ISAC_Channel_radar_near_L=K=3_X=3_256ANTS_2000.mat",
    "ISAC_Channel_radar_near_L=K=6_X=1_256ANTS_2000.mat",
    "ISAC_Channel_radar_near_L=K=6_X=4_256ANTS_2000.mat",
    "ISAC_Channel_radar_near_L=K=6_X=6_256ANTS_2000.mat"

]

test_radar_keys = [
    'Channel_y_radar_mat01',
    'Channel_y_radar_mat02',
    'Channel_y_radar_mat03',
    'Channel_y_radar_mat01',
    'Channel_y_radar_mat04',
    'Channel_y_radar_mat06'
]


data_num_per_file_test = 2000  # 每个文件测试样本数

for file_path, radar_key in zip(test_filepaths, test_radar_keys):
    print(f"\n[TEST FILE] {os.path.basename(file_path)} | Radar key: {radar_key}")
    for snr_test in snr_list1:
        H_noisy_in_test, H_true_out_test, H_p_test = load_dataset_multi_files_for_test(
            [file_path], [radar_key], data_num_per_file_test, Nx, Ny, snr_test, snr1_fixed=radar_snr_fixed)

        model = build_gpt2_model_without_p((Nx, Ny, 2), (Nx, Ny, 2), output_dim=2)
        model.load_weights(save_model_path_1)
        decoded_channel = model.predict([H_noisy_in_test, H_p_test], batch_size=64, verbose=0)

        mse1 = np.mean((H_true_out_test - H_noisy_in_test) ** 2)
        mse2 = np.mean((H_true_out_test - decoded_channel) ** 2)
        norm_real = np.mean(H_true_out_test ** 2)

        nmse1 = mse1 / (norm_real + 1e-12)
        nmse2 = mse2 / (norm_real + 1e-12)

        print(f"[SNR={snr_test} dB] NMSE(noisy)={nmse1:.6e}  NMSE(denoised)={nmse2:.6e}")

