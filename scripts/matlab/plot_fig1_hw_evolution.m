% plot_fig1_hw_evolution.m
% Source: pynq/fpga/bitstream/utilization.rpt, timing_summary.rpt,
%         docs/FPGA_ARCHITECTURE_NOTE.md, docs/FPGA_V4_W4A8_OPTIMIZATION_REPORT.md

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');

cBlue  = [0.231 0.510 0.965]; % #3B82F6 钴蓝
cTeal  = [0.078 0.722 0.651]; % #14B8A6 浅色看板青绿
cGreen = [0.059 0.463 0.431]; % #0F766E 白底高对比深青字
cAmber = [0.961 0.722 0.180]; % #F5B82E 琥珀金
cPurp  = [0.659 0.333 0.969]; % #A855F7 薰衣草紫
cPink  = [0.957 0.447 0.565]; % #F47290 珊瑚粉
cRed   = [0.882 0.114 0.282]; % #E11D48 浅色警示红
cGray  = [0.392 0.455 0.545]; % #64748B 石板灰

%% Figure 1: Vivado v1-v4 Resource Utilization & Timing Closure
fig1 = figure('Visible', 'off', 'Position', [80 80 1280 540], 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

nexttile;
vers = reordercats(categorical({'v1 Q8基础', 'v2 零气泡', 'v3 B=4复用', 'v4 W4A8融合'}), ...
    {'v1 Q8基础', 'v2 零气泡', 'v3 B=4复用', 'v4 W4A8融合'});
Y = [[18477;22601;28860;39870]/53200, [22400;24047;31116;46403]/106400, ...
     [28;28;66;120]/140, [68;76;176;212]/220] * 100;
b = bar(vers, Y, 'grouped', 'BarWidth', 0.82);
cols = {cBlue, cGray, cAmber, cRed};
for k = 1:4, b(k).FaceColor = cols{k}; b(k).EdgeColor = 'none'; end
hold on;
yline(100, '--', '芯片上限 100%', 'Color', cRed, 'LineWidth', 1.3, 'FontSize', 9, 'LabelHorizontalAlignment', 'left');
yOff = [2.8, 2.8, 2.8, 4.5];
for k = 1:4
    text(b(k).XEndPoints(4), b(k).YEndPoints(4) + yOff(k), sprintf('%.1f%%', b(k).YEndPoints(4)), ...
        'HorizontalAlignment', 'center', 'FontSize', 7.6, 'FontWeight', 'bold', ...
        'Color', cols{k}, 'BackgroundColor', 'w', 'Margin', 0.4);
end
ylim([0 116]); ylabel('片上资源利用率 (%)', 'FontSize', 10.5, 'FontWeight', 'bold');
title('(a) Zynq-7020 Vivado v1 至 v4 布局布线资源演进', 'FontSize', 11.5, 'FontWeight', 'bold');
legend({'Slice LUT (53.2k)', 'Flip-Flop (106.4k)', 'BRAM36 (140)', 'DSP48E1 (220)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off', 'FontSize', 8.8);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

nexttile;
yyaxis left;
p1 = plot(1:5, [152.80 105.30 99.31 85.64 81.71], '-o', 'Color', cBlue, 'LineWidth', 1.65, 'MarkerFaceColor', cBlue, 'MarkerSize', 5.5);
hold on;
yline(53.2, ':', 'Vivado LUT 上限 53.2k', 'Color', cBlue, 'LineWidth', 1.0, 'LabelHorizontalAlignment', 'right', 'FontSize', 8.4);
plot(5, 39.87, 'p', 'Color', cTeal, 'MarkerFaceColor', cTeal, 'MarkerSize', 10);
text(4.85, 29.0, {'Vivado 布线后 39.87k', 'WNS=+0.435ns 零违例'}, 'HorizontalAlignment', 'right', ...
    'FontSize', 8.5, 'FontWeight', 'bold', 'Color', cGreen);
ylabel('LUT 估算与布线规模 (k)', 'FontSize', 10, 'FontWeight', 'bold'); ylim([0 175]);
ax = gca; ax.YColor = cBlue;

yyaxis right;
wnsVer = [1.216 0.329 0.590 0.435];
p2 = plot(1:4, wnsVer, '-s', 'Color', cAmber, 'LineWidth', 1.55, 'MarkerFaceColor', cAmber, 'MarkerSize', 5.5);
yline(0, '--', 'Color', cRed, 'LineWidth', 0.95);
wnsDy = [-0.08, -0.11, 0.08, 0.08];
wnsDx = [-0.06, 0.0, 0.0, 0.0];
wnsHa = {'right', 'center', 'center', 'center'};
for i = 1:4
    text(i + wnsDx(i), wnsVer(i) + wnsDy(i), sprintf('+%.3fns', wnsVer(i)), 'HorizontalAlignment', wnsHa{i}, ...
        'FontSize', 8.5, 'Color', cAmber, 'FontWeight', 'bold');
end
ylabel('100 MHz 建立裕量 WNS (ns)', 'FontSize', 10.5, 'FontWeight', 'bold'); ylim([-0.15 1.55]); xlim([0.45 5.35]);
ax.YColor = cAmber; xticks(1:5); xticklabels({'R1 / v1', 'R2 / v2', 'R3 / v3', 'R4 / v4', 'R5 最终'});
xlabel('HLS 迭代轮次 (左) / 比特流版本 (右)', 'FontSize', 10);
title('(b) v4 五轮 HLS LUT 收敛与 100 MHz 时序裕量', 'FontSize', 11.5, 'FontWeight', 'bold');
legend([p1, p2], {'v4 HLS LUT 收敛 (左轴)', 'v1-v4 布线 WNS (右轴)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.8);
grid on; ax.GridAlpha = 0.25; box off;
exportgraphics(fig1, fullfile(figDir, 'fig1_vivado_hw_evolution.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig1);

%% Figure 2: Same-Board TinyStories-15M Throughput & DDR3 Bandwidth Saturation
fig2 = figure('Visible', 'off', 'Position', [80 80 1240 460], 'Color', 'w');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
modes = reordercats(categorical({'ARM FP32', 'ARM NEON INT8', 'FPGA v1 单板', 'FPGA v2 零气泡', 'FPGA v2 异构拆分'}), ...
    {'ARM FP32', 'ARM NEON INT8', 'FPGA v1 单板', 'FPGA v2 零气泡', 'FPGA v2 异构拆分'});
tps = [10.88, 23.25, 43.75, 89.36, 126.44];
b2 = bar(modes, tps, 0.56, 'FaceColor', 'flat', 'EdgeColor', 'none');
b2.CData = [cGray; cPurp; cAmber; cBlue; cTeal];
hold on;
labels = {'1.00x', '2.14x', '4.02x', '8.26x', '11.62x'};
for i = 1:numel(tps)
    text(i, tps(i) + 4.5, sprintf('%.2f (%s)', tps(i), labels{i}), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.8, 'FontWeight', 'bold', 'Color', [0.15 0.15 0.18]);
end
ylim([0 150]); ylabel('解码吞吐率 (tok/s)', 'FontSize', 10.5, 'FontWeight', 'bold');
title('(a) PYNQ-Z2 同板 TinyStories-15M 64 词解码吞吐跃迁', 'FontSize', 11.5, 'FontWeight', 'bold');
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

nexttile;
ops = reordercats(categorical({'wq (288x288)', 'w1 (768x288)', 'wcls (32000x288)'}), ...
    {'wq (288x288)', 'w1 (768x288)', 'wcls (32000x288)'});
bwData = [0.767 1.397; 0.834 1.579; 0.859 1.868];
b3 = bar(ops, bwData, 'grouped', 'BarWidth', 0.72);
b3(1).FaceColor = cPurp; b3(1).EdgeColor = 'none';
b3(2).FaceColor = cBlue; b3(2).EdgeColor = 'none';
hold on;
yline(2.10, '--', 'DDR3 理论峰值 2.10 GB/s', 'Color', cRed, 'LineWidth', 1.4, ...
    'LabelHorizontalAlignment', 'right', 'FontSize', 9, 'FontName', 'Microsoft YaHei');
for k = 1:2
    xt = b3(k).XEndPoints; yt = b3(k).YEndPoints;
    for j = 1:3
        txt = sprintf('%.2f', yt(j));
        if k == 2 && j == 3, txt = sprintf('%.2f (89.0%%)', yt(j)); end
        text(xt(j), yt(j) + 0.06, txt, 'HorizontalAlignment', 'center', 'FontSize', 8.8, 'FontWeight', 'bold');
    end
end
ylim([0 2.60]); ylabel('有效 DDR3 读带宽 (GB/s)', 'FontSize', 10.5, 'FontWeight', 'bold');
title('(b) 零气泡四级 DATAFLOW 物理带宽跃迁', 'FontSize', 11.5, 'FontWeight', 'bold');
legend({'FPGA v1 实测', 'FPGA v2 零气泡实测'}, 'Location', 'northwest', 'Box', 'off', 'FontSize', 9);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

exportgraphics(fig2, fullfile(figDir, 'fig2_tinystories_same_board.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig2);
fprintf('GENERATED fig1 and fig2 OK\n');
