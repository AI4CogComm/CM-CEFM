%% Hybrid-field XL-MIMO channel generation

N = 256; lamda = 0.01; Anten_dis = lamda/2;
num_sta = 200; num_ffading = 10; num_train = num_sta*num_ffading;
Cp_far = 1; Cp_near = 1;

% 两个 unseen 混合场场景
case_L  = [3,6];
case_Ln = [2,3];      % 近场路径数
case_Lf = [1,3];      % 远场路径数
case_Xn = [1,2];      % 近场重叠数
case_Xf = [1,2];      % 远场重叠数
case_X  = case_Xn + case_Xf;

for cc = 1:length(case_L)

    L = case_L(cc); Ln = case_Ln(cc); Lf = case_Lf(cc); Xn = case_Xn(cc); Xf = case_Xf(cc); X = case_X(cc);

    fprintf('\nHybrid field: L=%d, X=%d, Near=%d, Far=%d, Near overlap=%d, Far overlap=%d\n',L,X,Ln,Lf,Xn,Xf);

    Channel_mat = zeros(num_train,N);
    Channel_near_mat = zeros(num_train,N);
    Channel_far_mat = zeros(num_train,N);
    Channel_y_radar_mat = zeros(num_train,N);
    Channel_y_radar_mat_norm = zeros(num_train,N);

    for i = 1:num_sta

        %% ================= 通信信道参数 =================
        theta_far = pi*unifrnd(-1/2,1/2,1,Lf);
        theta_near = pi*unifrnd(-1/2,1/2,1,Ln);
        r_near = 70*rand(1,Ln)+10;

        %% ================= 感知近场参数 =================
        theta_radar_near = zeros(1,Ln); r_radar_near = zeros(1,Ln);
        theta_radar_near(1:Xn) = theta_near(1:Xn); r_radar_near(1:Xn) = r_near(1:Xn);

        if Xn < Ln
            theta_radar_near(Xn+1:end) = pi*(rand(1,Ln-Xn)-0.5);
            r_radar_near(Xn+1:end) = 70*rand(1,Ln-Xn)+10;
        end

        %% ================= 感知远场参数 =================
        theta_radar_far = zeros(1,Lf);
        theta_radar_far(1:Xf) = theta_far(1:Xf);

        if Xf < Lf
            theta_radar_far(Xf+1:end) = pi*(rand(1,Lf-Xf)-0.5);
        end

        for n = 1:num_ffading

            %% ================= 通信远场信道 =================
            A_far = 1/sqrt(N)*exp((-1j*2*pi*Anten_dis/lamda*(0:N-1)')*sin(theta_far));
            f_far = normrnd(0,Cp_far/sqrt(2),Lf,1) + 1j*normrnd(0,Cp_far/sqrt(2),Lf,1);
            h_far = A_far*f_far;

            %% ================= 通信近场信道 =================
            delta = (2*(1:N)'-N-1)/2;
            B_near = zeros(N,Ln);

            for l = 1:Ln
                r_dis = sqrt(r_near(l)^2 + delta.^2*Anten_dis^2 - 2*r_near(l)*delta*Anten_dis*sin(theta_near(l)));
                B_near(:,l) = 1/sqrt(N)*exp(-1j*2*pi/lamda*(r_dis-r_near(l)));
            end

            f_near = normrnd(0,Cp_near/sqrt(2),Ln,1) + 1j*normrnd(0,Cp_near/sqrt(2),Ln,1);
            h_near = B_near*f_near;

            %% ================= 混合场通信信道 =================
            h = h_near + h_far;

            %% ================= 感知近场 steering =================
            B_radar_near = zeros(N,Ln);

            for l = 1:Ln
                r_dis_radar = sqrt(r_radar_near(l)^2 + delta.^2*Anten_dis^2 - 2*r_radar_near(l)*delta*Anten_dis*sin(theta_radar_near(l)));
                B_radar_near(:,l) = 1/sqrt(N)*exp(-1j*2*pi/lamda*(r_dis_radar-r_radar_near(l)));
            end

            %% ================= 感知远场 steering =================
            A_radar_far = 1/sqrt(N)*exp((-1j*2*pi*Anten_dis/lamda*(0:N-1)')*sin(theta_radar_far));

            %% ================= 感知近场信道 =================
            beta_near = normrnd(0,Cp_near/sqrt(2),Ln,1) + 1j*normrnd(0,Cp_near/sqrt(2),Ln,1);
            H_radar_near = B_radar_near*diag(beta_near)*B_radar_near';

            %% ================= 感知远场信道 =================
            beta_far = normrnd(0,Cp_far/sqrt(2),Lf,1) + 1j*normrnd(0,Cp_far/sqrt(2),Lf,1);
            H_radar_far = A_radar_far*diag(beta_far)*A_radar_far';

            %% ================= 混合场感知信道 =================
            H_radar = H_radar_near + H_radar_far;

            %% ================= 单导频响应 =================
            pilot = zeros(N,1); pilot(1) = 1;
            y_radar = H_radar*pilot;

            %% ================= 功率归一化 =================
            y_radar_norm = y_radar./sqrt(mean(abs(y_radar).^2));

            %% ================= 保存 =================
            idx = (i-1)*num_ffading+n;

            Channel_y_radar_mat(idx,:) = y_radar.';
            Channel_y_radar_mat_norm(idx,:) = y_radar_norm.';
            Channel_near_mat(idx,:) = sqrt(N/L)*h_near.';
            Channel_far_mat(idx,:) = sqrt(N/L)*h_far.';
            Channel_mat(idx,:) = sqrt(N/L)*h.';

        end
    end

    %% ================= 保存数据 =================
    if L == 3
        save('Hybrid_field_L=3_X=2_256ANTS_new200by10.mat','Channel_y_radar_mat','Channel_y_radar_mat_norm','Channel_mat');
    elseif L == 6
        save('Hybrid_field_L=6_X=4_256ANTS_new200by10.mat','Channel_y_radar_mat','Channel_y_radar_mat_norm','Channel_mat');
    end

end

disp('Hybrid-field datasets generated successfully.');