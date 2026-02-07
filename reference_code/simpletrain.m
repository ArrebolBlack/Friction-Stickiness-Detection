% 简化版本：将序列问题转换为分类/回归问题（GPU版本）
% 包含早停机制和80/20训练测试划分
clear; close all; clc;

% 检查GPU可用性
gpuDevice;  % 显示GPU信息
if gpuDeviceCount == 0
    fprintf('没有可用的GPU，将使用CPU训练\n');
end

% 加载数据
load("C:\Users\asus\OneDrive\Desktop\matlab\MoireCodeByQY_20250904_Released\experiment_results\split_matrices_100\matrix_1.mat")

N = 100;
TS = 8192;

% 方法：为每个点创建一个特征向量（包含上下文信息）
window_size = 21;  % 窗口大小（包括当前点和周围点）
half_window = floor(window_size/2);

% 预分配数组
total_samples = N * TS;
all_features = zeros(window_size, total_samples);  % 先在CPU上预分配
all_labels = zeros(1, total_samples);  % 先在CPU上预分配

fprintf('正在提取特征...\n');

sample_idx = 1;
for i = 1:N
    % 获取当前曲线数据
    curve_data = current_data_matrix(i, :);
    curve_labels = current_labels_matrix(i, :);
    
    % 标准化当前曲线（在CPU上计算）
    curve_mean = mean(curve_data);
    curve_std = std(curve_data);
    if curve_std == 0
        curve_std = 1;  % 避免除零
    end
    curve_data_normalized = (curve_data - curve_mean) / curve_std;
    
    % 为每个点提取特征
    for t = 1:TS
        % 创建特征向量
        feature_vector = zeros(window_size, 1);
        
        for w = 1:window_size
            idx = t + w - half_window - 1;
            
            % 处理边界条件
            if idx < 1
                feature_vector(w) = curve_data_normalized(1);
            elseif idx > TS
                feature_vector(w) = curve_data_normalized(TS);
            else
                feature_vector(w) = curve_data_normalized(idx);
            end
        end
        
        % 存储特征和标签
        all_features(:, sample_idx) = feature_vector;
        all_labels(sample_idx) = curve_labels(t);
        sample_idx = sample_idx + 1;
    end
    
    if mod(i, 10) == 0
        fprintf('已处理 %d/%d 条曲线\n', i, N);
    end
end

fprintf('特征提取完成！共 %d 个样本\n', total_samples);

% 确保80%训练集，20%测试集
rng(42, 'twister');  % 设置随机种子以确保可重复性
num_samples = total_samples;
train_ratio = 0.8;
num_train = floor(num_samples * train_ratio);

% 生成随机索引
indices = randperm(num_samples);
train_indices = indices(1:num_train);
test_indices = indices(num_train+1:end);

% 提取训练和测试数据
XTrain = all_features(:, train_indices);
YTrain = all_labels(train_indices);
XTest = all_features(:, test_indices);
YTest = all_labels(test_indices);

% 验证划分比例
fprintf('训练集大小: %d 样本 (%.1f%%)\n', length(train_indices), 100*length(train_indices)/num_samples);
fprintf('测试集大小: %d 样本 (%.1f%%)\n', length(test_indices), 100*length(test_indices)/num_samples);

% 转换为Deep Learning Toolbox需要的格式
% trainNetwork函数需要4D数组：高度×宽度×通道数×样本数
% 对于1D数据，我们使用高度×1×1×样本数

% 转换训练数据
XTrain_4d = reshape(XTrain, [window_size, 1, 1, size(XTrain, 2)]);

% 转换测试数据
XTest_4d = reshape(XTest, [window_size, 1, 1, size(XTest, 2)]);

% 重要：将标签转换为列向量
YTrain = YTrain(:);
YTest = YTest(:);

fprintf('开始构建深度学习网络...\n');

% 创建深度学习网络层 - 包含正则化防止过拟合
layers = [
    imageInputLayer([window_size 1 1], 'Name', 'input', 'Normalization', 'none')
    
    % 第一个隐藏层
    fullyConnectedLayer(64, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    dropoutLayer(0.1, 'Name', 'dropout1')  % 添加dropout防止过拟合
    
    % 第二个隐藏层
    fullyConnectedLayer(32, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    dropoutLayer(0.1, 'Name', 'dropout2')  % 添加dropout防止过拟合
    
    % 第三个隐藏层
    fullyConnectedLayer(16, 'Name', 'fc3')
    reluLayer('Name', 'relu3')
    
    % 输出层
    fullyConnectedLayer(1, 'Name', 'fc4')
    
    regressionLayer('Name', 'output')
];

% 为了早停机制，我们需要从训练集中划分验证集
val_ratio = 0.2;  % 使用20%的训练数据作为验证集
num_val = floor(num_train * val_ratio);
val_indices = 1:num_val;
train_final_indices = (num_val+1):num_train;

% 提取最终的训练集和验证集
XTrain_final_4d = XTrain_4d(:, :, :, train_final_indices);
YTrain_final = YTrain(train_final_indices);
XVal_4d = XTrain_4d(:, :, :, val_indices);
YVal = YTrain(val_indices);

fprintf('最终训练集: %d 样本\n', length(train_final_indices));
fprintf('验证集: %d 样本\n', length(val_indices));
fprintf('测试集: %d 样本\n', length(test_indices));

% 配置训练选项 - 包含早停机制
options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...  % 设置最大epochs
    'MiniBatchSize', 256, ...  % 调整batch size
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...  % 学习率调度
    'LearnRateDropFactor', 0.5, ...  % 学习率下降因子
    'LearnRateDropPeriod', 20, ...  % 每20个epochs下降一次学习率
    'L2Regularization', 0.001, ...  % L2正则化防止过拟合
    'Shuffle', 'every-epoch', ...
    'Plots', 'training-progress', ...
    'Verbose', true, ...
    'VerboseFrequency', 10, ...
    'ExecutionEnvironment', 'auto', ...  % 自动选择GPU或CPU
    
    % 早停机制设置
    'ValidationData', {XVal_4d, YVal}, ...  % 使用验证集
    'ValidationFrequency', 30, ...  % 每30个iterations验证一次
    'ValidationPatience', 10);  % 连续10次验证性能没有提升则停止训练

fprintf('开始训练网络...\n');
fprintf('注意：早停机制已启用，如果连续10次验证性能没有提升，训练将提前停止\n');

tic;
[net, info] = trainNetwork(XTrain_final_4d, YTrain_final, layers, options);
training_time = toc;

% 获取实际训练轮次
if isfield(info, 'TrainingHistory') && ~isempty(info.TrainingHistory)
    actual_epochs = length(info.TrainingLoss);
else
    actual_epochs = size(info.TrainingLoss, 1);
end

fprintf('训练完成，耗时: %.2f 秒\n', training_time);
fprintf('实际训练轮次: %d\n', actual_epochs);

% 测试网络
fprintf('正在测试网络...\n');
YTestPred = predict(net, XTest_4d);

% 评估性能
mse_test = mean((YTest - YTestPred).^2);
mae_test = mean(abs(YTest - YTestPred));
rmse_test = sqrt(mse_test);
r2 = 1 - sum((YTest - YTestPred).^2) / sum((YTest - mean(YTest)).^2);

fprintf('\n=== 测试集性能 ===\n');
fprintf('MSE: %.6f\n', mse_test);
fprintf('MAE: %.6f\n', mae_test);
fprintf('RMSE: %.6f\n', rmse_test);
fprintf('R²: %.4f\n', r2);

% 可视化结果
figure('Position', [100, 100, 1400, 500], 'Name', '模型性能分析');

% 绘制预测 vs 实际
subplot(2, 3, 1);
scatter(YTest, YTestPred, 10, 'filled', 'MarkerFaceAlpha', 0.1);
hold on;
plot([min(YTest), max(YTest)], [min(YTest), max(YTest)], 'r--', 'LineWidth', 2);
xlabel('实际值');
ylabel('预测值');
title(['预测 vs 实际 (R² = ', num2str(r2, '%.4f'), ')']);
axis equal;
grid on;

% 绘制误差分布
subplot(2, 3, 2);
errors = YTest - YTestPred;
histogram(errors, 100);
xlabel('误差');
ylabel('频数');
title('误差分布');
grid on;

% 绘制误差直方图与正态分布对比
subplot(2, 3, 3);
histfit(errors, 50);
xlabel('误差');
ylabel('频数');
title('误差分布与正态拟合');
grid on;

% 绘制残差图
subplot(2, 3, 4);
scatter(YTestPred, errors, 10, 'filled', 'MarkerFaceAlpha', 0.1);
hold on;
yline(0, 'r--', 'LineWidth', 2);
xlabel('预测值');
ylabel('残差');
title('残差图');
grid on;

% 绘制训练损失和验证损失
subplot(2, 3, 5);
if isfield(info, 'TrainingLoss') && ~isempty(info.TrainingLoss)
    plot(info.TrainingLoss, 'b-', 'LineWidth', 2);
    hold on;
    if isfield(info, 'ValidationLoss') && ~isempty(info.ValidationLoss)
        plot(info.ValidationLoss, 'r-', 'LineWidth', 2);
        legend('训练损失', '验证损失', 'Location', 'best');
    else
        legend('训练损失', 'Location', 'best');
    end
    xlabel('迭代次数');
    ylabel('损失');
    title('训练和验证损失曲线');
    grid on;
end

% 绘制数据划分示意图
subplot(2, 3, 6);
data_distribution = [length(train_final_indices), length(val_indices), length(test_indices)];
labels = {'训练集', '验证集', '测试集'};
colors = [0.2, 0.6, 0.8; 0.9, 0.6, 0.2; 0.8, 0.2, 0.2];
pie(data_distribution, labels);
colormap(colors);
title('数据划分比例');

% 计算并显示泛化差距
if isfield(info, 'TrainingLoss') && isfield(info, 'ValidationLoss') && ...
   ~isempty(info.TrainingLoss) && ~isempty(info.ValidationLoss)
    final_train_loss = info.TrainingLoss(end);
    final_val_loss = info.ValidationLoss(end);
    generalization_gap = final_train_loss - final_val_loss;
    
    fprintf('\n=== 训练详情 ===\n');
    fprintf('最终训练损失: %.6f\n', final_train_loss);
    fprintf('最终验证损失: %.6f\n', final_val_loss);
    fprintf('泛化差距: %.6f (正值表示训练损失 > 验证损失)\n', generalization_gap);
    
    % 判断是否过拟合
    if generalization_gap > 0.1  % 如果泛化差距太大
        fprintf('警告：模型可能存在过拟合风险！\n');
    elseif generalization_gap < -0.1  % 如果训练损失反而更小
        fprintf('警告：验证损失大于训练损失，可能存在欠拟合！\n');
    else
        fprintf('模型拟合状态良好！\n');
    end
end

% 保存模型和结果
save('gpu_trained_model_with_earlystop.mat', 'net', 'layers', 'options', 'info', ...
    'window_size', 'mse_test', 'mae_test', 'rmse_test', 'r2', 'training_time', ...
    'train_final_indices', 'val_indices', 'test_indices', '-v7.3');

fprintf('\n模型训练完成并已保存到 gpu_trained_model_with_earlystop.mat\n');
fprintf('文件包含：\n');
fprintf('  - 训练好的神经网络模型\n');
fprintf('  - 网络层结构\n');
fprintf('  - 训练选项\n');
fprintf('  - 训练过程信息\n');
fprintf('  - 性能指标\n');
fprintf('  - 数据划分索引\n');