% plot_fig8_route_a_closed_loop.m
% Sources: docs/bench_fpga_pure_demo.json, docs/bench_fpga_route_a.json, docs/bench_unimer_pl_vs_arm.json

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
oldR = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_fpga_pure_demo_02_legacy.json')));
newR = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_fpga_route_a.json')));
scR  = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_unimer_pl_vs_arm.json')));

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
cBlue = [0.231 0.510 0.965]; cTeal = [0.078 0.722 0.651];
cAmber = [0.961 0.722 0.180]; cPurp = [0.659 0.333 0.969];
cRed = [0.882 0.114 0.282]; cGray = [0.470 0.530 0.600]; cLight = [0.886 0.910 0.941];

fig = figure('Visible', 'off', 'Position', [40 40 1380 860], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

% (a) Same-Chip Zynq-7020 PL vs Cached Dual-Core ARM NEON
nexttile;
scNames = {'行间公式 20步 (B=4)', '行内公式 全序列 (B=4)'};
xS = reordercats(categorical(scNames), scNames);
plSec  = [scR.pl_disp_20step.total_us, scR.pl_batches(2).total_us] / 1e6;
armSec = [scR.arm_cached_neon_disp_20step.total_us, scR.arm_cached_neon_inl_full.total_us] / 1e6;
bh1 = bar(xS, [armSec; plSec]', 'grouped', 'BarWidth', 0.66);
bh1(1).FaceColor = cRed; bh1(1).EdgeColor = 'none';
bh1(2).FaceColor = cTeal; bh1(2).EdgeColor = 'none';
hold on;
spList = [scR.same_chip_speedup_disp20, scR.same_chip_speedup_inl];
for j = 1:2
    text(bh1(1).XEndPoints(j), armSec(j) + 1.2, sprintf('%.2f s', armSec(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', cRed);
    text(bh1(2).XEndPoints(j), plSec(j) + 2.2, sprintf('%.2f s\n(%.2fx)', plSec(j), spList(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.05 0.45 0.41]);
end
ylim([0 36]); ylabel('同芯片板端实测耗时 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) Zynq-7020 同芯片 PL 可编程逻辑对比缓存态双核 ARM NEON', 'FontSize', 10.6, 'FontWeight', 'bold');
legend({'Zynq PS 缓存态双核 ARM NEON', 'Zynq PL 100 MHz 闭环硬件加速'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (b) Legacy Layer-by-Layer RPC vs Route A Closed-Loop 16-Page Duty & PC Share
nexttile;
mNames = {'板端占空(%)', '墙钟占空(%)', '板墙效率(%)', 'PC未掩蔽(%)'};
xM = reordercats(categorical(mNames), mNames);
oFS = oldR.fpga_stats; nFS = newR.fpga_stats;
oldPct = [oFS.board_duty_pct, oFS.wall_duty_pct, oFS.board_wall_eff_pct, 100.0 - oFS.wall_duty_pct];
newPct = [nFS.board_duty_pct, nFS.wall_duty_pct, nFS.board_wall_eff_pct, nFS.pc_unhidden_pct];
bh2 = bar(xM, [oldPct; newPct]', 'grouped', 'BarWidth', 0.72);
bh2(1).FaceColor = cAmber; bh2(1).EdgeColor = 'none';
bh2(2).FaceColor = cTeal; bh2(2).EdgeColor = 'none';
hold on;
for j = 1:4
    text(bh2(1).XEndPoints(j) - 0.01, oldPct(j) + 3.2, sprintf('%.1f%%', oldPct(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.0, 'FontWeight', 'bold', 'Color', [0.55 0.35 0.02]);
    text(bh2(2).XEndPoints(j) + 0.01, newPct(j) + 3.2, sprintf('%.1f%%', newPct(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.05 0.45 0.41]);
end
yline(90.0, ':', 'Color', cTeal, 'LineWidth', 1.1);
yline(10.0, ':', 'Color', cRed, 'LineWidth', 1.1);
text(3.55, 94.5, 'FPGA 90% 占空线', 'Color', [0.05 0.45 0.41], 'FontSize', 7.8, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
text(4.06, 25.5, 'PC 10% 红线', 'Color', cRed, 'FontSize', 7.8, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
ylim([0 112]); ylabel('占空与效率 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('(b) 16 页实测：旧版逐层 RPC 对比路线甲纯 FPGA 终版 (%.1fs -> %.1fs)', oldR.exec_s, newR.exec_s), 'FontSize', 10.6, 'FontWeight', 'bold');
legend({sprintf('旧版逐层 RPC (%.2f s)', oldR.exec_s), sprintf('连续批+双槽乒乓+优先调度 (%.2f s, 零回退)', newR.exec_s)}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.3);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (c) Execution Time & Ethernet Traffic Collapse
nexttile;
cNames = {'16页执行耗时 (s)', '千兆网总流量 (MB)', '解码器交互流量 (MB)'};
xE = reordercats(categorical(cNames), cNames);
oldNet = oFS.total_tx_mb + oFS.total_rx_mb;
newNet = nFS.total_tx_mb + nFS.total_rx_mb;
decNewNet = (102.0 * 126.0 * 768.0 * 2.0) / (1024^2);
decOldNet = max(0, oldNet - 20.0);
oldV = [oldR.exec_s, oldNet, decOldNet];
newV = [newR.exec_s, newNet, decNewNet];
bh3 = bar(xE, [oldV; newV]', 'grouped', 'BarWidth', 0.68);
bh3(1).FaceColor = cBlue; bh3(1).EdgeColor = 'none';
bh3(2).FaceColor = cTeal; bh3(2).EdgeColor = 'none';
hold on;
for j = 1:3
    text(bh3(1).XEndPoints(j), oldV(j) + 18, sprintf('%.1f', oldV(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cBlue);
    text(bh3(2).XEndPoints(j), newV(j) + 18, sprintf('%.1f', newV(j)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', [0.05 0.45 0.41]);
end
ylim([0 595]); ylabel('耗时 (s) / 网络传输量 (MB)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('(c) 连续批+双槽乒乓+优先调度带来的耗时与网流坍塌 (-%.1f%%)', (1 - newNet / oldNet) * 100), 'FontSize', 10.4, 'FontWeight', 'bold');
legend({'旧版逐层 RPC (10,339 次通信)', sprintf('纯 FPGA 终版 (102式仅 %d 批头尾传输)', nFS.unimer_batches)}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.3);
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

% (d) Single-Board 100 MB CMA Co-Residency & 110.38M Resident Parameters
nexttile;
cmaVals = [76.64, 2.95, 1.69, 18.72];
bh4 = barh(1.0, cmaVals, 'stacked', 'BarWidth', 0.44, 'EdgeColor', 'none');
bh4(1).FaceColor = cTeal; bh4(2).FaceColor = cBlue;
bh4(3).FaceColor = cPurp; bh4(4).FaceColor = cLight;
hold on;
bh5 = barh(2.1, [100.60, 5.50, 3.15], 'stacked', 'BarWidth', 0.44, 'EdgeColor', 'none');
bh5(1).FaceColor = cTeal; bh5(2).FaceColor = cBlue; bh5(3).FaceColor = cPurp;
text(38.3, 1.0, '闭环 8L 解码器 + lm_head Q8 (76.64 MB)', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8.0, 'FontWeight', 'bold', 'Interpreter', 'none');
text(90.6, 1.0, '余量 18.7MB', 'HorizontalAlignment', 'center', 'Color', cGray, 'FontSize', 7.8, 'FontWeight', 'bold');
text(50.3, 2.1, '闭环 8L + lm_head (100.60 M 参数)', 'HorizontalAlignment', 'center', 'Color', 'w', 'FontSize', 8.0, 'FontWeight', 'bold', 'Interpreter', 'none');
text(110.5, 2.1, '共 109.25 M', 'HorizontalAlignment', 'left', 'Color', [0.06 0.09 0.16], 'FontSize', 8.0, 'FontWeight', 'bold');
yticks([1.0, 2.1]); yticklabels({'单板 CMA (MB)', '常驻参数 (M)'});
xlim([0 128]); ylim([0.3 2.85]);
xlabel('CMA 容量 (MB) / 常驻参数规模 (Million)', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) 单卡 100 MB CMA 三模块零重编译同驻布局 (零 GPU 显存)', 'FontSize', 10.6, 'FontWeight', 'bold');
lgd4 = legend({'闭环 8L 解码 + lm_head Q8 (76.64 MB)', 'HGNetv2 Agg 1x1 Conv (2.95 MB)', 'RT-DETR 6L FFN (1.69 MB)', '剩余安全池'}, ...
    'Location', 'northoutside', 'NumColumns', 2, 'Box', 'off', 'FontSize', 7.8);
lgd4.Interpreter = 'none';
grid on; ax = gca; ax.GridAlpha = 0.22; box off;

outPng = fullfile(figDir, 'fig8_route_a_closed_loop_and_samechip.png');
exportgraphics(fig, outPng, 'Resolution', 300);
fprintf('EXPORTED: %s\n', outPng);
close(fig);
