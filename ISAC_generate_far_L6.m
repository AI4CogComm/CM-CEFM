% XL-MIMO far-field channel generation
clc; clear;

%% ==================== 1. 系统参数 ====================
N = 256;                         % BS antennas
lamda = 0.01;                    % wavelength (m)
Anten_dis = lamda / 2;          % antenna spacing
Lf = 6;                           % far-field paths
Ln = 0;                           % near-field paths

num_overlap01 = 1;               % 1个共享散射体
num_overlap02 = 2;               % 2个共享散射体
num_overlap03 = 3;               % 3个共享散射体
num_overlap04 = 4;               % 4个共享散射体
num_overlap05 = 5;               % 5个共享散射体
num_overlap06 = 6;               % 6个共享散射体

num_sta = 5;                  % 位置样本数
num_ffading = 10;                % 每个位置的快衰落样本数
num_train = num_sta * num_ffading;  % 50000
Cp_far = 1;                     % 远场平均功率参数

%% ==================== 2. 初始化数据 ====================
Channel_mat = complex(zeros(num_train, N));
Channel_y_radar_mat_01 = complex(zeros(num_train, N));
Channel_y_radar_mat_02 = complex(zeros(num_train, N));
Channel_y_radar_mat_03 = complex(zeros(num_train, N));
Channel_y_radar_mat_04 = complex(zeros(num_train, N));
Channel_y_radar_mat_05 = complex(zeros(num_train, N));
Channel_y_radar_mat_06 = complex(zeros(num_train, N));

pilot = zeros(N, 1);            % 单导频 [1,0,...,0]^T
pilot(1) = 1;
normalize = @(x) x ./ sqrt(mean(abs(x).^2));

antenna_index = (0:N-1)';       % 原 Far_03.m 远场阵元索引

%% ==================== 3. 数据生成 ====================
for i = 1:num_sta

    % ------ 通信信道的远场路径角度 ------
    theta_far = pi * unifrnd(-1/2, 1/2, 1, Lf);

    % ------ 通信远场阵列响应 ------
    A_far = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far));

    %% ==================== 4. 各共享场景的目标位置及阵列响应 ====================
    % ------ 场景 01：1个共享散射体 ------
    theta_new01 = zeros(1, Lf);
    theta_new01(1:num_overlap01) = theta_far(1:num_overlap01);
    theta_new01(num_overlap01+1:end) = ...
        pi * (rand(1, Lf-num_overlap01) - 0.5);
    theta_far_error01 = theta_new01;   % 无测量扰动
    A_far01 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error01));

    % ------ 场景 02：2个共享散射体 ------
    theta_new02 = zeros(1, Lf);
    theta_new02(1:num_overlap02) = theta_far(1:num_overlap02);
    theta_new02(num_overlap02+1:end) = ...
        pi * (rand(1, Lf-num_overlap02) - 0.5);
    theta_far_error02 = theta_new02;   % 无测量扰动
    A_far02 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error02));

    % ------ 场景 03：3个共享散射体 ------
    theta_new03 = zeros(1, Lf);
    theta_new03(1:num_overlap03) = theta_far(1:num_overlap03);
    theta_new03(num_overlap03+1:end) = ...
        pi * (rand(1, Lf-num_overlap03) - 0.5);
    theta_far_error03 = theta_new03;   % 无测量扰动
    A_far03 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error03));

    % ------ 场景 04：4个共享散射体 ------
    theta_new04 = zeros(1, Lf);
    theta_new04(1:num_overlap04) = theta_far(1:num_overlap04);
    theta_new04(num_overlap04+1:end) = ...
        pi * (rand(1, Lf-num_overlap04) - 0.5);
    theta_far_error04 = theta_new04;   % 无测量扰动
    A_far04 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error04));

    % ------ 场景 05：5个共享散射体 ------
    theta_new05 = zeros(1, Lf);
    theta_new05(1:num_overlap05) = theta_far(1:num_overlap05);
    theta_new05(num_overlap05+1:end) = ...
        pi * (rand(1, Lf-num_overlap05) - 0.5);
    theta_far_error05 = theta_new05;   % 无测量扰动
    A_far05 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error05));

    % ------ 场景 06：6个共享散射体 ------
    theta_new06 = zeros(1, Lf);
    theta_new06(1:num_overlap06) = theta_far(1:num_overlap06);
    theta_far_error06 = theta_new06;   % 无测量扰动
    A_far06 = 1/sqrt(N) * exp( ...
        (-1j*2*pi*Anten_dis/lamda*antenna_index) * sin(theta_far_error06));

    %% ==================== 5. 小尺度衰落与雷达单导频回波 ====================
    for n = 1:num_ffading
        idx = (i-1)*num_ffading + n;

        % ------ 远场通信信道 ------
        f_far = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
              + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        h_far = A_far * f_far;
        Channel_mat(idx, :) = sqrt(N/(Lf+Ln)) * h_far.';

        % 雷达模型：H_radarXX = SXX * diag(H_x_kXX) * SXX'
        % 直接计算 y_radarXX = H_radarXX * pilot，避免构造 256x256 矩阵
        % ------ 场景 01：1个共享散射体 ------
        H_x_k01 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar01 = A_far01 * (H_x_k01 .* (A_far01' * pilot));
        Channel_y_radar_mat_01(idx, :) = normalize(y_radar01).';

        % ------ 场景 02：2个共享散射体 ------
        H_x_k02 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar02 = A_far02 * (H_x_k02 .* (A_far02' * pilot));
        Channel_y_radar_mat_02(idx, :) = normalize(y_radar02).';

        % ------ 场景 03：3个共享散射体 ------
        H_x_k03 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar03 = A_far03 * (H_x_k03 .* (A_far03' * pilot));
        Channel_y_radar_mat_03(idx, :) = normalize(y_radar03).';

        % ------ 场景 04：4个共享散射体 ------
        H_x_k04 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar04 = A_far04 * (H_x_k04 .* (A_far04' * pilot));
        Channel_y_radar_mat_04(idx, :) = normalize(y_radar04).';

        % ------ 场景 05：5个共享散射体 ------
        H_x_k05 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar05 = A_far05 * (H_x_k05 .* (A_far05' * pilot));
        Channel_y_radar_mat_05(idx, :) = normalize(y_radar05).';

        % ------ 场景 06：6个共享散射体 ------
        H_x_k06 = normrnd(0, Cp_far/sqrt(2), Lf, 1) ...
                + 1j*normrnd(0, Cp_far/sqrt(2), Lf, 1);
        y_radar06 = A_far06 * (H_x_k06 .* (A_far06' * pilot));
        Channel_y_radar_mat_06(idx, :) = normalize(y_radar06).';

    end
end

%% ==================== 6. 保存各场景 MAT 文件（远场 L=6） ====================
save('ISAC_Channel_radar_far_L=K=6_X=1_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_01', 'Channel_mat');

save('ISAC_Channel_radar_far_L=K=6_X=2_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_02', 'Channel_mat');

save('ISAC_Channel_radar_far_L=K=6_X=3_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_03', 'Channel_mat');

save('ISAC_Channel_radar_far_L=K=6_X=4_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_04', 'Channel_mat');

save('ISAC_Channel_radar_far_L=K=6_X=5_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_05', 'Channel_mat');

save('ISAC_Channel_radar_far_L=K=6_X=6_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_06', 'Channel_mat');

disp('远场 L=6，X=1~6 全部数据生成完成！');
