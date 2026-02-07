% 验证神经网络效果并进行可靠性分析
clear; close all; clc;

% 加载训练好的模型
load('gpu_trained_model.mat', 'net', 'window_size');

% 加载要验证的曲线数据
data_path = "C:\Users\asus\OneDrive\Desktop\matlab\MoireCodeByQY_20250904_Released\experiment_results\exp_16_param1_2100_param2_250\curve_data\curve_1_data.mat";
data = load(data_path);

% 获取曲线数据和标签
if isfield(data, 'curve_date')
    curve_data = data.curve_date;
elseif isfield(data, 'curve_data')
    curve_data = data.curve_data;
else
    error('找不到曲线数据，请检查变量名');
end

if isfield(data, 'labels')
    true_labels = data.labels;
elseif isfield(data, 'curve_labels')
    true_labels = data.curve_labels;
else
    error('找不到标签数据，请检查变量名');
end

% 确保数据格式正确
curve_data = curve_data(:)';
true_labels = true_labels(:)';

TS = length(curve_data);

% 标准化曲线数据
curve_mean = mean(curve_data);
curve_std = std(curve_data);
if curve_std == 0
    curve_std = 1;  % 避免除零
end
curve_data_normalized = (curve_data - curve_mean) / curve_std;

% 提取特征用于预测
fprintf('正在提取特征用于预测...\n');
half_window = floor(window_size/2);
all_features = zeros(window_size, TS);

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
    
    % 存储特征
    all_features(:, t) = feature_vector;
end

fprintf('特征提取完成！\n');

% 将数据转换为网络需要的格式
XTest_4d = reshape(all_features, [window_size, 1, 1, TS]);

% 使用神经网络进行预测
fprintf('正在进行神经网络预测...\n');
raw_predictions = predict(net, XTest_4d);
raw_predictions = squeeze(raw_predictions)';  % 转换为行向量

% 将原始预测值转换为0或1的标签
% 由于真实标签只有0和1，我们可以设置阈值为0.5
threshold = 0.5;
predicted_labels = double(raw_predictions >= threshold);

% 后处理：确保标签不会孤立出现
fprintf('进行后处理，消除孤立标签...\n');
processed_labels = predicted_labels;

% 第一种方法：简单的中值滤波
processed_labels = medfilt1(processed_labels, 3);  % 3点中值滤波

% 第二种方法：确保标签的连续性（更严格的规则）
for i = 2:TS-1
    % 如果当前点是1，但左右都是0，则改为0
    if processed_labels(i) == 1 && processed_labels(i-1) == 0 && processed_labels(i+1) == 0
        processed_labels(i) = 0;
    end
    % 如果当前点是0，但左右都是1，则改为1
    if processed_labels(i) == 0 && processed_labels(i-1) == 1 && processed_labels(i+1) == 1
        processed_labels(i) = 1;
    end
end

% 计算预测的置信度（概率）
% 使用sigmoid函数将原始输出转换为概率
probabilities = 1 ./ (1 + exp(-raw_predictions));

% 计算性能指标
% 注意：由于是二分类问题，我们计算分类指标而不是回归指标
accuracy = sum(processed_labels == true_labels) / TS;

% 计算混淆矩阵
TP = sum((processed_labels == 1) & (true_labels == 1));
TN = sum((processed_labels == 0) & (true_labels == 0));
FP = sum((processed_labels == 1) & (true_labels == 0));
FN = sum((processed_labels == 0) & (true_labels == 1));

precision = TP / (TP + FP + eps);  % 加eps避免除零
recall = TP / (TP + FN + eps);
f1_score = 2 * (precision * recall) / (precision + recall + eps);

% 计算每个点的预测不确定性（置信度的补）
uncertainty = 1 - abs(probabilities - 0.5) * 2;  % 离0.5越近，不确定性越高

% 计算可靠性图表
num_bins = 10;
[reliability, confidence_bins] = compute_reliability(true_labels, probabilities, num_bins);

fprintf('\n========== 模型验证结果 ==========\n');
fprintf('准确率: %.4f\n', accuracy);
fprintf('精确率: %.4f\n', precision);
fprintf('召回率: %.4f\n', recall);
fprintf('F1分数: %.4f\n', f1_score);
fprintf('真阳性(TP): %d\n', TP);
fprintf('真阴性(TN): %d\n', TN);
fprintf('假阳性(FP): %d\n', FP);
fprintf('假阴性(FN): %d\n', FN);
fprintf('===================================\n');

% ========== 可视化 ==========

% 图1：曲线数据和标签对比
figure('Position', [50, 50, 1400, 900]);

% 子图1：原始曲线数据和真实标签
subplot(4, 2, [1, 2]);
plot(1:TS, curve_data_normalized, 'b-', 'LineWidth', 1.5);
hold on;
% 用颜色区域显示真实标签
y_limits = ylim;
for i = 1:TS
    if true_labels(i) == 1
        area([i-0.5, i+0.5], [y_limits(2), y_limits(2)], ...
            y_limits(1), 'FaceColor', 'r', 'FaceAlpha', 0.3, 'EdgeColor', 'none');
    end
end
plot(1:TS, curve_data_normalized, 'b-', 'LineWidth', 1.5); % 重新绘制曲线以覆盖区域边界
xlabel('数据点索引');
ylabel('标准化值');
title('原始曲线数据与真实标签');
legend('曲线数据', '标签=1的区域', 'Location', 'best');
grid on;

% 子图2：真实标签 vs 预测标签
subplot(4, 2, [3, 4]);
% 绘制真实标签
stairs(1:TS, true_labels, 'b-', 'LineWidth', 2, 'DisplayName', '真实标签');
hold on;
% 绘制预测标签
stairs(1:TS, processed_labels, 'r--', 'LineWidth', 1.5, 'DisplayName', '预测标签');
% 标记预测错误的位置
error_points = find(processed_labels ~= true_labels);
if ~isempty(error_points)
    plot(error_points, true_labels(error_points), 'ko', ...
        'MarkerSize', 8, 'LineWidth', 2, 'DisplayName', '错误预测');
end
ylim([-0.2, 1.2]);
xlabel('数据点索引');
ylabel('标签');
title('真实标签与预测标签对比');
legend('Location', 'best');
grid on;

% 子图3：原始预测值和阈值
subplot(4, 2, 5);
plot(1:TS, raw_predictions, 'g-', 'LineWidth', 1.5);
hold on;
plot([1, TS], [threshold, threshold], 'r--', 'LineWidth', 2);
xlabel('数据点索引');
ylabel('原始预测值');
title('神经网络原始输出');
legend('原始输出', '阈值 (0.5)', 'Location', 'best');
grid on;

% 子图4：预测概率和不确定性
subplot(4, 2, 6);
yyaxis left;
plot(1:TS, probabilities, 'm-', 'LineWidth', 1.5);
ylabel('预测概率');
yyaxis right;
plot(1:TS, uncertainty, 'c-', 'LineWidth', 1);
ylabel('不确定性');
xlabel('数据点索引');
title('预测概率和不确定性');
legend('预测概率 (P=1)', '不确定性', 'Location', 'best');
grid on;

% 子图5：混淆矩阵可视化
subplot(4, 2, 7);
confusion_matrix = [TN, FP; FN, TP];
imagesc(confusion_matrix);
colormap(parula);
textStrings = num2str(confusion_matrix(:), '%d');
textStrings = strtrim(cellstr(textStrings));
[x, y] = meshgrid(1:2);
hStrings = text(x(:), y(:), textStrings(:), ...
    'HorizontalAlignment', 'center', 'FontWeight', 'bold');
midValue = mean(get(gca, 'CLim'));
textColors = repmat(confusion_matrix(:) > midValue, 1, 3);
set(hStrings, {'Color'}, num2cell(textColors, 2));
set(gca, 'XTick', 1:2, 'XTickLabel', {'预测0', '预测1'}, ...
    'YTick', 1:2, 'YTickLabel', {'真实0', '真实1'}, ...
    'TickLength', [0, 0]);
title('混淆矩阵');
colorbar;

% 子图6：可靠性图表
subplot(4, 2, 8);
plot(confidence_bins, reliability, 'bo-', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'b');
hold on;
plot([0, 1], [0, 1], 'r--', 'LineWidth', 1.5);
xlabel('预测置信度');
ylabel('实际准确率');
title('可靠性图表');
legend('模型可靠性', '理想线', 'Location', 'best');
grid on;
axis([0, 1, 0, 1]);

sgtitle(sprintf('神经网络验证结果 - 准确率: %.2f%%, F1分数: %.4f', accuracy*100, f1_score), 'FontSize', 14, 'FontWeight', 'bold');

% 图2：错误分析和细节查看
figure('Position', [100, 100, 1200, 800]);

% 选择一段数据进行详细查看
start_idx = max(1, round(TS/2) - 200);
end_idx = min(TS, start_idx + 400);

% 子图1：详细对比
subplot(3, 1, 1);
plot(start_idx:end_idx, curve_data_normalized(start_idx:end_idx), 'b-', 'LineWidth', 2);
hold on;

% 标记真实标签
true_1_idx = find(true_labels(start_idx:end_idx) == 1) + start_idx - 1;
plot(true_1_idx, curve_data_normalized(true_1_idx), 'go', ...
    'MarkerSize', 8, 'MarkerFaceColor', 'g', 'DisplayName', '真实标签=1');

% 标记预测标签
pred_1_idx = find(processed_labels(start_idx:end_idx) == 1) + start_idx - 1;
plot(pred_1_idx, curve_data_normalized(pred_1_idx), 'rs', ...
    'MarkerSize', 10, 'MarkerFaceColor', 'none', 'LineWidth', 2, 'DisplayName', '预测标签=1');

% 标记错误预测
error_idx = error_points(error_points >= start_idx & error_points <= end_idx);
plot(error_idx, curve_data_normalized(error_idx), 'kx', ...
    'MarkerSize', 12, 'LineWidth', 2, 'DisplayName', '预测错误');

xlabel('数据点索引');
ylabel('标准化值');
title(sprintf('详细对比 (索引 %d-%d)', start_idx, end_idx));
legend('Location', 'best');
grid on;

% 子图2：标签对比
subplot(3, 1, 2);
stairs(start_idx:end_idx, true_labels(start_idx:end_idx), 'b-', 'LineWidth', 2, 'DisplayName', '真实标签');
hold on;
stairs(start_idx:end_idx, processed_labels(start_idx:end_idx), 'r--', 'LineWidth', 1.5, 'DisplayName', '预测标签');
ylim([-0.2, 1.2]);
xlabel('数据点索引');
ylabel('标签');
title('标签详细对比');
legend('Location', 'best');
grid on;

% 子图3：预测概率和不确定性
subplot(3, 1, 3);
yyaxis left;
plot(start_idx:end_idx, probabilities(start_idx:end_idx), 'm-', 'LineWidth', 1.5);
ylabel('预测概率');
ylim([0, 1]);
yyaxis right;
plot(start_idx:end_idx, uncertainty(start_idx:end_idx), 'c-', 'LineWidth', 1);
ylabel('不确定性');
ylim([0, 1]);
xlabel('数据点索引');
title('预测概率和不确定性（详细）');
grid on;

% 保存结果
save('validation_results.mat', 'true_labels', 'predicted_labels', 'processed_labels', ...
    'probabilities', 'uncertainty', 'accuracy', 'precision', 'recall', ...
    'f1_score', 'TP', 'TN', 'FP', 'FN', 'curve_data_normalized');

% 辅助函数：计算可靠性图表
function [reliability, bins] = compute_reliability(true_labels, probabilities, num_bins)
    % 初始化
    bins = linspace(0, 1, num_bins+1);
    reliability = zeros(1, num_bins);
    counts = zeros(1, num_bins);
    
    % 计算每个bin的准确率
    for i = 1:num_bins
        bin_start = bins(i);
        bin_end = bins(i+1);
        
        % 找出概率在这个区间的点
        if i == num_bins
            idx = (probabilities >= bin_start) & (probabilities <= bin_end);
        else
            idx = (probabilities >= bin_start) & (probabilities < bin_end);
        end
        
        if sum(idx) > 0
            % 计算这个区间内的预测（使用0.5作为阈值）
            pred_in_bin = probabilities(idx) >= 0.5;
            true_in_bin = true_labels(idx);
            
            % 计算准确率
            reliability(i) = sum(pred_in_bin == true_in_bin) / sum(idx);
            counts(i) = sum(idx);
        else
            reliability(i) = 0;
            counts(i) = 0;
        end
    end
    
    % 使用bin中点作为x坐标
    bins = (bins(1:end-1) + bins(2:end)) / 2;
end

fprintf('\n验证完成！结果已保存到 validation_results.mat\n');
fprintf('可视化图形已显示，请查看。\n');