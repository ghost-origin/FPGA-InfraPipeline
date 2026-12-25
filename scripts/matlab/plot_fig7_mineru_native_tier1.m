% plot_fig7_mineru_native_tier1.m
% Source: docs/bench_mineru_native_summary.json, docs/live_traces/b3_fpga_native_all_*.csv

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
s = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_mineru_native_summary.json')));
a = s.arms;
b1 = a.b1_serial; b2o = a.b2_cpu_cpm; b3o = a.b3_fpga_cpm_old;
b2f = a.b2_cpu_fixed; b3n = a.b3_fpga_native;

dList = dir(fullfile(repoRoot, 'docs', 'live_traces', 'b3_fpga_native_all_*.csv'));
[~, idx] = sort({dList.name});
tr = readtable(fullfile(dList(idx(end)).folder, dList(idx(end)).name));

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
cBlue = [0.231 0.510 0.965]; cTeal = [0.078 0.722 0.651];
cAmber = [0.961 0.722 0.180]; cPurp = [0.659 0.333 0.969];
cPink = [0.957 0.447 0.565]; cRed = [0.882 0.114 0.282];
cGray = [0.470 0.530 0.600]; cLight = [0.886 0.910 0.941];

fig = figure('Visible', 'off', 'Position', [40 40 1380 860], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

% (a) 90-page Core Execution Time across 5 real arms
nexttile;
names = {'1. 原始串行', '2. 旧CPU并行', '3. 旧FPGA 0.6%', '4. 无FPGA解耦', '5. 纯原生三模型FPGA'};
xC = reordercats(categorical(names), names);
execs = [b1.exec_s, b2o.exec_s, b3o.exec_s, b2f.exec_s, b3n.exec_s];
vrams = [b1.peak_vram_mb, b2o.peak_vram_mb, b3o.peak_vram_mb, b2f.peak_vram_mb, b3n.peak_vram_mb];
bh = bar(xC, execs, 0.56, 'FaceColor', 'flat', 'EdgeColor', 'none');
bh.CData = [cGray; cRed; cAmber; cBlue; cTeal];
hold on;
for j = 1:5
    text(j, execs(j) + 23, sprintf('%.1fs\n%.0fMB', execs(j), vrams(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 7.8, 'FontWeight', 'bold');
end
ylim([0 425]); ylabel('90 页核心执行耗时 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) 90 页全量核心执行耗时与显存峰值五臂对照', 'FontSize', 11, 'FontWeight', 'bold');
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (b) FPGA Duty Cycle & Compute Efficiency Leap (Old 0.6% vs Tier 1 Native)
nexttile;
mNames = {'板端硬件占空(%)', 'RPC墙钟占空(%)', '板墙计算效率(%)', '等效Q8带宽(GB/s)'};
xM = reordercats(categorical(mNames), mNames);
oldVals = [0.6, 3.8, 16.1, 5.75];
newVals = [b3n.fpga_stats.board_duty_pct, b3n.fpga_stats.wall_duty_pct, ...
           b3n.fpga_stats.board_wall_eff_pct, b3n.fpga_stats.equiv_q8_reuse_bw_gbps];
bh2 = bar(xM, [oldVals; newVals]', 'grouped', 'BarWidth', 0.78);
bh2(1).FaceColor = cAmber; bh2(1).EdgeColor = 'none';
bh2(2).FaceColor = cTeal; bh2(2).EdgeColor = 'none';
hold on;
for j = 1:4
    u = '%'; if j == 4, u = ''; end
    text(bh2(1).XEndPoints(j) - 0.02, oldVals(j) + 3.2, sprintf('%.1f%s', oldVals(j), u), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.55 0.35 0.02]);
    text(bh2(2).XEndPoints(j) + 0.02, newVals(j) + 3.2, sprintf('%.1f%s', newVals(j), u), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.3, 'FontWeight', 'bold', 'Color', [0.05 0.45 0.41]);
end
ylim([0 105]); ylabel('指标数值 (% 或 GB/s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) 纯原生三模型相对旧版 0.6% 的 FPGA 效率跃升 (68.8x 占空)', 'FontSize', 11, 'FontWeight', 'bold');
legend({'旧版 2-FFN 脉冲 (0.98 s)', 'Tier 1 纯原生三模型 (65.34 s)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (c) Live 2Hz Hardware Telemetry Waveform across full 90-page Tier 1 run
nexttile;
t = tr.t_s;
bms = tr.fpga_board_ms;
dt = diff(t); db = diff(bms) / 1000.0;
instDuty = zeros(size(t));
valid = dt > 0.15;
rawInst = zeros(size(dt));
rawInst(valid) = min(100, max(0, (db(valid) ./ dt(valid)) * 100));
instDuty(2:end) = movmean(rawInst, 7);
cumDuty = zeros(size(t));
maskT = t > 2.0;
cumDuty(maskT) = min(100, (bms(maskT) / 1000.0) ./ t(maskT) * 100.0);
plot(t, tr.vram_pct, '-', 'Color', cBlue, 'LineWidth', 1.45); hold on;
plot(t, tr.gpu_util, '-', 'Color', cTeal, 'LineWidth', 1.35);
plot(t, instDuty, '-', 'Color', cAmber, 'LineWidth', 1.65);
plot(t, cumDuty, '--', 'Color', cRed, 'LineWidth', 1.45);
plot(t, tr.cpu_pct, '-', 'Color', cPink, 'LineWidth', 1.15);
yline(97.7, ':', '8GB WDDM 红线', 'Color', cRed, 'LineWidth', 1.0, 'FontSize', 7.8, 'LabelHorizontalAlignment', 'right', 'LabelVerticalAlignment', 'top');
xlim([0 max(t) + 2]); ylim([0 112]);
xlabel('90 页实机运行时间 (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('硬件占用与占空比 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) 纯原生三模型流水 2 Hz 实时硬件轨迹 (覆盖 01 尾部纯 VLM 窗口)', 'FontSize', 11, 'FontWeight', 'bold');
legend({'VRAM%', 'GPU%', 'FPGA瞬时占空%', 'FPGA累计占空%', 'CPU%'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 7.8);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (d) 100 MB Single-Board CMA Residency Breakdown & Offloaded Params
nexttile;
cmaVals = [1.69, 20.25, 15.19, 62.87];
bh4 = barh(1, cmaVals, 'stacked', 'BarWidth', 0.45, 'EdgeColor', 'none');
bh4(1).FaceColor = cPurp; bh4(2).FaceColor = cBlue;
bh4(3).FaceColor = cTeal; bh4(4).FaceColor = cLight;
hold on;
bh5 = barh(2.1, [3.15, 37.75, 28.31], 'stacked', 'BarWidth', 0.45, 'EdgeColor', 'none');
bh5(1).FaceColor = cPurp; bh5(2).FaceColor = cBlue; bh5(3).FaceColor = cTeal;
text(12.0, 1.0, 'Dec 8L 20.25MB', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8.0, 'FontWeight', 'bold');
text(29.5, 1.0, 'Swin 15.19MB', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 7.8, 'FontWeight', 'bold');
text(68.5, 1.0, '剩余安全池 62.88 MB (仅用 37.12 / 100 MB)', 'HorizontalAlignment', 'center', 'Color', cGray, 'FontSize', 8.0, 'FontWeight', 'bold');
text(22.0, 2.1, 'Dec 37.75M', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8.0, 'FontWeight', 'bold');
text(55.0, 2.1, 'Swin L3 28.31M', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8.0, 'FontWeight', 'bold');
text(71.5, 2.1, '合计 69.21M 参数 (20 FusedFFN)', 'HorizontalAlignment', 'left', 'Color', [0.06 0.09 0.16], 'FontSize', 8.0, 'FontWeight', 'bold');
yticks([1.0, 2.1]); yticklabels({'单板 CMA (MB)', '卸载参数量 (M)'});
xlim([0 105]); ylim([0.3 2.85]);
xlabel('CMA 容量 (MB) / 参数规模 (Million)', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) 单卡 100 MB CMA 三模型纯原生常驻布局 (零重编译 · 零死算子)', 'FontSize', 11, 'FontWeight', 'bold');
legend({'RT-DETR 6L (1.69MB / 3.15M)', 'UniMERNet Dec 8L (20.25MB / 37.75M)', 'Swin L3 6L (15.19MB / 28.31M)', 'CMA 余量'}, ...
    'Location', 'northoutside', 'NumColumns', 2, 'Box', 'off', 'FontSize', 8.0);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

outPng = fullfile(figDir, 'fig7_mineru_native_tier1.png');
exportgraphics(fig, outPng, 'Resolution', 300);
fprintf('EXPORTED: %s\n', outPng);
close(fig);
