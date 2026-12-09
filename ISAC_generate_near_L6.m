% XL-MIMO near-field channel generation
clc; clear;

%% ==================== 1. 系统参数 ====================
N = 256;                         % BS antennas
lamda = 0.01;                    % wavelength (m)
Anten_dis = lamda / 2;          % antenna spacing
Lf = 0;                           % far-field paths
Ln = 6;                           % near-field paths

num_overlap01 = 1;               % 1个共享散射体
num_overlap02 = 2;               % 2个共享散射体
num_overlap03 = 3;               % 3个共享散射体
num_overlap04 = 4;               % 4个共享散射体
num_overlap05 = 5;               % 5个共享散射体
num_overlap06 = 6;               % 6个共享散射体

num_sta = 5;                  % 位置样本数
num_ffading = 10;                % 每个位置的快衰落样本数
num_train = num_sta * num_ffading;  % 50000
Cp_near = 1;                     % 近场平均功率参数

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

delta = (2*(1:N)' - N - 1) / 2;   % 近场阵元中心化索引

%% ==================== 3. 数据生成 ====================
for i = 1:num_sta

    % ------ 通信信道的近场路径角度和距离 ------
    theta_near = pi * unifrnd(-1/2, 1/2, 1, Ln);
    r_near = 70 * rand(1, Ln) + 10;   % 10~80 m

    % ------ 通信近场导向矩阵 ------
    B_near = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_near(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_near(l)*delta*Anten_dis*sin(theta_near(l)));
        B_near(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_near(l)));
    end

    %% ==================== 4. 各共享场景的目标位置及阵列响应 ====================
    % ------ 场景 01：1个共享散射体 ------
    theta_new01 = zeros(1, Ln);
    r_new01 = zeros(1, Ln);
    theta_new01(1:num_overlap01) = theta_near(1:num_overlap01);
    r_new01(1:num_overlap01) = r_near(1:num_overlap01);
    theta_new01(num_overlap01+1:end) = ...
        pi * (rand(1, Ln-num_overlap01) - 0.5);
    r_new01(num_overlap01+1:end) = ...
        70 * rand(1, Ln-num_overlap01) + 10;
    B_near01 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new01(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new01(l)*delta*Anten_dis*sin(theta_new01(l)));
        B_near01(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new01(l)));
    end

    % ------ 场景 02：2个共享散射体 ------
    theta_new02 = zeros(1, Ln);
    r_new02 = zeros(1, Ln);
    theta_new02(1:num_overlap02) = theta_near(1:num_overlap02);
    r_new02(1:num_overlap02) = r_near(1:num_overlap02);
    theta_new02(num_overlap02+1:end) = ...
        pi * (rand(1, Ln-num_overlap02) - 0.5);
    r_new02(num_overlap02+1:end) = ...
        70 * rand(1, Ln-num_overlap02) + 10;
    B_near02 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new02(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new02(l)*delta*Anten_dis*sin(theta_new02(l)));
        B_near02(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new02(l)));
    end

    % ------ 场景 03：3个共享散射体 ------
    theta_new03 = zeros(1, Ln);
    r_new03 = zeros(1, Ln);
    theta_new03(1:num_overlap03) = theta_near(1:num_overlap03);
    r_new03(1:num_overlap03) = r_near(1:num_overlap03);
    theta_new03(num_overlap03+1:end) = ...
        pi * (rand(1, Ln-num_overlap03) - 0.5);
    r_new03(num_overlap03+1:end) = ...
        70 * rand(1, Ln-num_overlap03) + 10;
    B_near03 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new03(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new03(l)*delta*Anten_dis*sin(theta_new03(l)));
        B_near03(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new03(l)));
    end

    % ------ 场景 04：4个共享散射体 ------
    theta_new04 = zeros(1, Ln);
    r_new04 = zeros(1, Ln);
    theta_new04(1:num_overlap04) = theta_near(1:num_overlap04);
    r_new04(1:num_overlap04) = r_near(1:num_overlap04);
    theta_new04(num_overlap04+1:end) = ...
        pi * (rand(1, Ln-num_overlap04) - 0.5);
    r_new04(num_overlap04+1:end) = ...
        70 * rand(1, Ln-num_overlap04) + 10;
    B_near04 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new04(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new04(l)*delta*Anten_dis*sin(theta_new04(l)));
        B_near04(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new04(l)));
    end

    % ------ 场景 05：5个共享散射体 ------
    theta_new05 = zeros(1, Ln);
    r_new05 = zeros(1, Ln);
    theta_new05(1:num_overlap05) = theta_near(1:num_overlap05);
    r_new05(1:num_overlap05) = r_near(1:num_overlap05);
    theta_new05(num_overlap05+1:end) = ...
        pi * (rand(1, Ln-num_overlap05) - 0.5);
    r_new05(num_overlap05+1:end) = ...
        70 * rand(1, Ln-num_overlap05) + 10;
    B_near05 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new05(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new05(l)*delta*Anten_dis*sin(theta_new05(l)));
        B_near05(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new05(l)));
    end

    % ------ 场景 06：6个共享散射体 ------
    theta_new06 = zeros(1, Ln);
    r_new06 = zeros(1, Ln);
    theta_new06(1:num_overlap06) = theta_near(1:num_overlap06);
    r_new06(1:num_overlap06) = r_near(1:num_overlap06);
    B_near06 = complex(zeros(N, Ln));
    for l = 1:Ln
        r_dis = sqrt( ...
            r_new06(l)^2 + delta.^2*Anten_dis^2 ...
            - 2*r_new06(l)*delta*Anten_dis*sin(theta_new06(l)));
        B_near06(:, l) = 1/sqrt(N) * ...
            exp(-1j*2*pi/lamda*(r_dis-r_new06(l)));
    end

    %% ==================== 5. 小尺度衰落与雷达单导频回波 ====================
    for n = 1:num_ffading
        idx = (i-1)*num_ffading + n;

        % ------ 近场通信信道 ------
        f_near = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
              + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        h_near = B_near * f_near;
        Channel_mat(idx, :) = sqrt(N/(Lf+Ln)) * h_near.';

        % 雷达模型：H_radarXX = SXX * diag(H_x_kXX) * SXX'
        % 直接计算 y_radarXX = H_radarXX * pilot，避免构造 256x256 矩阵
        % ------ 场景 01：1个共享散射体 ------
        H_x_k01 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar01 = B_near01 * (H_x_k01 .* (B_near01' * pilot));
        Channel_y_radar_mat_01(idx, :) = normalize(y_radar01).';

        % ------ 场景 02：2个共享散射体 ------
        H_x_k02 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar02 = B_near02 * (H_x_k02 .* (B_near02' * pilot));
        Channel_y_radar_mat_02(idx, :) = normalize(y_radar02).';

        % ------ 场景 03：3个共享散射体 ------
        H_x_k03 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar03 = B_near03 * (H_x_k03 .* (B_near03' * pilot));
        Channel_y_radar_mat_03(idx, :) = normalize(y_radar03).';

        % ------ 场景 04：4个共享散射体 ------
        H_x_k04 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar04 = B_near04 * (H_x_k04 .* (B_near04' * pilot));
        Channel_y_radar_mat_04(idx, :) = normalize(y_radar04).';

        % ------ 场景 05：5个共享散射体 ------
        H_x_k05 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar05 = B_near05 * (H_x_k05 .* (B_near05' * pilot));
        Channel_y_radar_mat_05(idx, :) = normalize(y_radar05).';

        % ------ 场景 06：6个共享散射体 ------
        H_x_k06 = normrnd(0, Cp_near/sqrt(2), Ln, 1) ...
                + 1j*normrnd(0, Cp_near/sqrt(2), Ln, 1);
        y_radar06 = B_near06 * (H_x_k06 .* (B_near06' * pilot));
        Channel_y_radar_mat_06(idx, :) = normalize(y_radar06).';

    end
end

%% ==================== 6. 保存各场景 MAT 文件（近场 L=6） ====================
save('ISAC_Channel_radar_near_L=K=6_X=1_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_01', 'Channel_mat');

save('ISAC_Channel_radar_near_L=K=6_X=2_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_02', 'Channel_mat');

save('ISAC_Channel_radar_near_L=K=6_X=3_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_03', 'Channel_mat');

save('ISAC_Channel_radar_near_L=K=6_X=4_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_04', 'Channel_mat');

save('ISAC_Channel_radar_near_L=K=6_X=5_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_05', 'Channel_mat');

save('ISAC_Channel_radar_near_L=K=6_X=6_256ANTS_50000.mat', ...
    'Channel_y_radar_mat_06', 'Channel_mat');

disp('近场 L=6，X=1~6 全部数据生成完成！');
