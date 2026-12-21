% plot_fig3_three_baselines.m
% Source: docs/bench_three_baselines_all.json, docs/bench_b3_fpga_cpm_v6_q8opt.json

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
tb = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_three_baselines_all.json')));
q8 = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_b3_fpga_cpm_v6_q8opt.json')));

b1 = tb.baselines.b1_serial;
b2 = tb.baselines.b2_cpu_cpm;
b3a = tb.baselines.b3_fpga_cpm;
b3b = q8;

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
cBlue  = [0.231 0.510 0.965]; cTeal  = [0.078 0.722 0.651];
cAmber = [0.961 0.722 0.180]; cPurp  = [0.659 0.333 0.969];
cPink  = [0.957 0.447 0.565]; cRed   = [0.882 0.114 0.282];
cGray  = [0.392 0.455 0.545];

names = {'1. 原始串行', '2. CPU并行', '3A. FPGA基础', '3B. FPGA零气泡'};
xC = reordercats(categorical(names), names);

fig4 = figure('Visible', 'off', 'Position', [60 60 1320 820], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

% (a) Total wall vs Exec time
nexttile;
Y1 = [b1.total_wall_s, b1.exec_s; b2.total_wall_s, b2.exec_s; ...
      b3a.total_wall_s, b3a.exec_s; b3b.total_wall_s, b3b.exec_s];
bh1 = bar(xC, Y1, 'grouped', 'BarWidth', 0.80);
bh1(1).FaceColor = cPurp; bh1(1).EdgeColor = 'none';
bh1(2).FaceColor = cBlue; bh1(2).EdgeColor = 'none';
hold on;
xShift = [-0.035, 0.035];
for k = 1:2
    for j = 1:4
        text(bh1(k).XEndPoints(j) + xShift(k), bh1(k).YEndPoints(j) + 9, sprintf('%.1fs', bh1(k).YEndPoints(j)), ...
            'HorizontalAlignment', 'center', 'FontSize', 7.8, 'FontWeight', 'bold');
    end
end
ylim([0 400]); ylabel('90 页全量耗时 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) 90 页四文档总墙上耗时与核心执行耗时对比', 'FontSize', 11, 'FontWeight', 'bold');
legend({'总墙上耗时 (含初始化)', '核心执行耗时'}, 'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (b) GPU VLM duty cycle
nexttile;
duties = [b1.vlm_duty_pct, b2.vlm_duty_pct, b3a.vlm_duty_pct, b3b.vlm_duty_pct];
bh2 = bar(xC, duties, 0.54, 'FaceColor', 'flat', 'EdgeColor', 'none');
bh2.CData = [cAmber; cRed; cBlue; cTeal];
hold on;
yline(100, '--', '理论满载 100%', 'Color', cGray, 'LineWidth', 1.1, 'LabelHorizontalAlignment', 'left', 'FontSize', 8.5);
for j = 1:4
    text(j, duties(j) + 3.2, sprintf('%.1f%%', duties(j)), 'HorizontalAlignment', 'center', ...
        'FontSize', 9.2, 'FontWeight', 'bold');
end
ylim([0 116]); ylabel('GPU VLM 占空比 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) RTX 4060 GPU 关键路径 VLM 占空比跃迁', 'FontSize', 11, 'FontWeight', 'bold');
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (c) GPU VRAM vs Host RAM peaks
nexttile;
Y3 = [b1.peak_vram_mb, b1.peak_host_ram_mb; b2.peak_vram_mb, b2.peak_host_ram_mb; ...
      b3a.peak_vram_mb, b3a.peak_host_ram_mb; b3b.peak_vram_mb, b3b.peak_host_ram_mb] / 1024;
bh3 = bar(xC, Y3, 'grouped', 'BarWidth', 0.76);
bh3(1).FaceColor = cBlue; bh3(1).EdgeColor = 'none';
bh3(2).FaceColor = cAmber; bh3(2).EdgeColor = 'none';
hold on;
yline(8188/1024, '--', 'RTX 4060 显存红线 8.00 GB', 'Color', cRed, 'LineWidth', 1.15, ...
    'LabelHorizontalAlignment', 'right', 'FontSize', 8.5);
for k = 1:2
    for j = 1:4
        text(bh3(k).XEndPoints(j), bh3(k).YEndPoints(j) + 0.22, sprintf('%.2fG', bh3(k).YEndPoints(j)), ...
            'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold');
    end
end
ylim([0 9.6]); ylabel('峰值内存占用 (GB)', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) GPU 峰值显存与主机物理 RAM 双维安全对比', 'FontSize', 11, 'FontWeight', 'bold');
legend({'GPU 峰值显存 (VRAM)', '主机峰值物理内存 (RAM)'}, 'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (d) Host CPU logical core usage
nexttile;
cores = [b1.avg_cpu_pct, b2.avg_cpu_pct, b3a.avg_cpu_pct, b3b.avg_cpu_pct] / 100.0;
bh4 = bar(xC, cores, 0.54, 'FaceColor', 'flat', 'EdgeColor', 'none');
bh4.CData = [cGray; cRed; cBlue; cTeal];
hold on;
for j = 1:4
    text(j, cores(j) + 0.55, sprintf('%.2f 核', cores(j)), 'HorizontalAlignment', 'center', ...
        'FontSize', 9, 'FontWeight', 'bold');
end
ylim([0 17.5]); ylabel('进程平均占用逻辑核数 (核)', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) 主机 CPU 处理器负载对比 (纯 CPU 并行核爆 9.0x)', 'FontSize', 11, 'FontWeight', 'bold');
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

exportgraphics(fig4, fullfile(figDir, 'fig4_three_baselines_metrics.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig4);
fprintf('GENERATED fig4 OK\n');
