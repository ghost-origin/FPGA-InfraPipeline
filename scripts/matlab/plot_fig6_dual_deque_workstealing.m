% plot_fig6_dual_deque_workstealing.m
% Light-Mode T3 HTML Dashboard Palette & Publication Fine-Line Layout
% Source: docs/bench_dual_deque_workstealing.json, docs/live_traces/ws_*.csv

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir   = fullfile(repoRoot, 'docs', 'figures');
traceDir = fullfile(repoRoot, 'docs', 'live_traces');
if ~exist(figDir, 'dir'), mkdir(figDir); end

ws = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_dual_deque_workstealing.json')));
gArm = ws.arms.ws_gpu_only;
aArm = ws.arms.ws_gpu_arm;
fArm = ws.arms.ws_gpu_fpga;

dG = dir(fullfile(traceDir, 'ws_gpu_only_64_*.csv')); [~, iG] = sort({dG.name});
dA = dir(fullfile(traceDir, 'ws_gpu_arm_64_*.csv'));  [~, iA] = sort({dA.name});
dF = dir(fullfile(traceDir, 'ws_gpu_fpga_64_*.csv')); [~, iF] = sort({dF.name});
tGpu  = readtable(fullfile(traceDir, dG(iG(end)).name));
tArm  = readtable(fullfile(traceDir, dA(iA(end)).name));
tFpga = readtable(fullfile(traceDir, dF(iF(end)).name));

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');

% Exact Light-Mode T3 HTML Dashboard Palette
cPink    = [0.957 0.447 0.565]; % #F47290
cBlue    = [0.231 0.510 0.965]; % #3B82F6 GPU head / primary
cAmber   = [0.961 0.722 0.180]; % #F5B82E FPGA tail stealing
cAmberTx = [0.706 0.325 0.035]; % #B45309 readable amber text
cPurp    = [0.659 0.333 0.969]; % #A855F7 ARM NEON ablation
cTeal    = [0.078 0.722 0.651]; % #14B8A6 GPU+FPGA optimal
cTealTx  = [0.059 0.463 0.431]; % #0F766E readable teal text
cRed     = [0.882 0.114 0.282]; % #E11D48 reference wall
cSlate   = [0.392 0.455 0.545]; % #64748B GPU-only baseline
cInk     = [0.059 0.090 0.165]; % #0F172A primary text
cAxis    = [0.278 0.333 0.412]; % #475569 axis ticks
cGrid    = [0.886 0.910 0.941]; % #E2E8F0 soft grid

styleAx = @(ax) set(ax, 'FontSize', 8.8, 'XColor', cAxis, 'YColor', cAxis, ...
    'GridColor', cGrid, 'GridAlpha', 0.95, 'LineWidth', 0.75, 'TickDir', 'out', 'Box', 'off');

fig6 = figure('Visible', 'off', 'Position', [40 40 1320 820], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) 3-Arm Wall Time & Aggregate Throughput
nexttile;
names = {'1. 纯 GPU 单流', '2. GPU+ARM 尾窃取', '3. GPU+FPGA v4 尾窃取'};
xC = reordercats(categorical(names), names);
walls = [gArm.wall_s, aArm.wall_s, fArm.wall_s];
tps   = [gArm.aggregate_tps, aArm.aggregate_tps, fArm.aggregate_tps];

yyaxis left;
bh = bar(xC, walls, 0.46, 'FaceColor', 'flat', 'EdgeColor', 'none');
bh.CData = [cSlate; cPurp; cTeal];
hold on;
for i = 1:3
    pctSav = (walls(1) - walls(i)) / walls(1) * 100;
    lbl = sprintf('%.2fs', walls(i));
    if i > 1, lbl = sprintf('%.2fs\n(-%.1f%%)', walls(i), pctSav); end
    text(i, walls(i) * 0.48, lbl, 'HorizontalAlignment', 'center', ...
        'FontSize', 8.5, 'FontWeight', 'bold', 'Color', 'w');
end
ylim([0 max(walls) * 1.28]);
ylabel('64 分块总墙上耗时 (s)', 'FontSize', 9.5, 'Color', cInk);
ax = gca; ax.YColor = cAxis;

yyaxis right;
pt = plot(1:3, tps, '-o', 'Color', cBlue, 'LineWidth', 1.65, 'MarkerFaceColor', 'w', 'MarkerSize', 6.2);
for i = 1:3
    text(i, tps(i) + max(tps) * 0.06, sprintf('%.1f tok/s', tps(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cBlue, 'BackgroundColor', 'w', 'Margin', 0.5);
end
ylim([0 max(tps) * 1.32]);
ylabel('聚合生成吞吐 (tok/s)', 'FontSize', 9.5, 'Color', cBlue);
ax.YColor = cBlue;
title('(a) 64 分块等量 Token 三臂耗时与聚合吞吐对比', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend([bh pt], {'总墙上耗时 (左轴)', '聚合吞吐 (右轴)'}, 'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.2);
grid on; styleAx(gca);

% (b) Real 0.5 s trace: GPU Head + FPGA Tail Opposing Convergence vs GPU-Only
nexttile;
pG  = plot(tGpu.t_s,  tGpu.gpu_done_chunks, '-',  'Color', cSlate, 'LineWidth', 1.45); hold on;
pA  = plot(tArm.t_s,  tArm.gpu_done_chunks + tArm.board_done_chunks, '-.', 'Color', cPurp, 'LineWidth', 1.40);
pFt = plot(tFpga.t_s, tFpga.gpu_done_chunks + tFpga.board_done_chunks, '-', 'Color', cTeal, 'LineWidth', 1.80);
pFg = plot(tFpga.t_s, tFpga.gpu_done_chunks, '--', 'Color', cBlue, 'LineWidth', 1.45);
pFb = plot(tFpga.t_s, tFpga.board_done_chunks, '-', 'Color', cAmber, 'LineWidth', 1.60);

yline(ws.chunks, ':', 'Color', cRed, 'LineWidth', 1.0);
plot(fArm.wall_s, ws.chunks, 'o', 'Color', 'w', 'MarkerFaceColor', cTeal, 'MarkerSize', 6.5, 'LineWidth', 1.1);
plot(gArm.wall_s, ws.chunks, 'o', 'Color', 'w', 'MarkerFaceColor', cSlate, 'MarkerSize', 6.0, 'LineWidth', 1.1);
text(fArm.wall_s - 4.8, ws.chunks - 4.5, sprintf('GPU+FPGA %.2fs 完工\n(GPU %d + FPGA %d 块)', ...
    fArm.wall_s, fArm.gpu_chunks, fArm.board_chunks), 'HorizontalAlignment', 'right', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', cTealTx);
text(gArm.wall_s - 0.5, 42, sprintf('纯 GPU %.2fs', gArm.wall_s), ...
    'HorizontalAlignment', 'right', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', cSlate);

xlim([0 max(gArm.wall_s, aArm.wall_s) * 1.06]); ylim([0 ws.chunks * 1.14]);
xlabel('实时运行时间 t (s)', 'FontSize', 9.5, 'Color', cInk);
ylabel('累计完成任务分块数 (块)', 'FontSize', 9.5, 'Color', cInk);
title('(b) 0.5 s 实测轨迹: GPU 头部推进与 FPGA 尾部窃取合拢曲线', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend([pFt pFg pFb pA pG], {'GPU+FPGA 合计', 'GPU 头部进度', 'FPGA 尾部窃取', 'GPU+ARM 合计', '纯 GPU 单流'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off', 'FontSize', 8.0);
grid on; styleAx(gca);

% (c) Live 0.5 s Hardware Utilization & Continuous FPGA Contribution
nexttile([1 2]);
q1 = plot(tFpga.t_s, tFpga.gpu_util, '-',  'Color', cTeal,  'LineWidth', 1.55); hold on;
q2 = plot(tFpga.t_s, tFpga.vram_pct, '--', 'Color', cBlue,  'LineWidth', 1.40);
q3 = plot(tFpga.t_s, tFpga.cpu_pct,  '-.', 'Color', cPink,  'LineWidth', 1.35);
q4 = plot(tGpu.t_s,  tGpu.gpu_util,  ':',  'Color', cSlate, 'LineWidth', 1.25);

patch([0 fArm.board_end_s fArm.board_end_s 0], [0 0 104 104], cAmber, 'FaceAlpha', 0.08, 'EdgeColor', 'none');
xline(fArm.board_end_s, '--', 'Color', cAmberTx, 'LineWidth', 1.1);
xline(fArm.wall_s, '--', 'Color', cTealTx, 'LineWidth', 1.15);
text(fArm.board_end_s * 0.5, 92, sprintf('PYNQ-Z2 v4 连续满载窗口: %.2fs / %.2fs (占空比 %.1f%%, 分担 %d/%d 块 = %.1f%% 任务量)', ...
    fArm.board_busy_s, fArm.wall_s, fArm.board_duty_pct, fArm.board_chunks, ws.chunks, fArm.board_chunks/ws.chunks*100), ...
    'HorizontalAlignment', 'center', 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', cAmberTx, 'BackgroundColor', 'w', 'Margin', 1);

xlim([0 max(gArm.wall_s, aArm.wall_s) * 1.04]); ylim([0 108]);
xlabel('实时运行时间 t (s)', 'FontSize', 9.5, 'Color', cInk);
ylabel('硬件资源占用率 (%)', 'FontSize', 9.5, 'Color', cInk);
title('(c) 全周期 0.5 s 实时硬件遥测: FPGA 连续高占空窗口与零主机 CPU 争抢验证', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend([q1 q2 q3 q4], {'GPU+FPGA 方案 GPU 利用率%', 'GPU+FPGA 方案显存占比%', ...
    'GPU+FPGA 方案主机 CPU%', '纯 GPU 对照 GPU 利用率%'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off', 'FontSize', 8.2);
grid on; styleAx(gca);

exportgraphics(fig6, fullfile(figDir, 'fig6_dual_deque_workstealing.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig6);
fprintf('GENERATED fig6 OK\n');
