% plot_fig4_slack_analysis.m
% Source: docs/bench_three_baselines_all.json, docs/bench_b3_fpga_cpm_v6_q8opt.json
% Generates: docs/figures/fig5_slack_potential_and_breakdown.png

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end

tb = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_three_baselines_all.json')));
q8 = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_b3_fpga_cpm_v6_q8opt.json')));

b1  = tb.baselines.b1_serial;
b2  = tb.baselines.b2_cpu_cpm;
b3a = tb.baselines.b3_fpga_cpm;
b3b = q8;

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');

% Unified HTML dashboard high-contrast palette (no dark green)
cBlue  = [0.231 0.510 0.965]; % #3B82F6 GPU VLM / single-board opt
cTeal  = [0.176 0.831 0.749]; % #2DD4BF positive Slack / dual-board potential
cAmber = [0.961 0.722 0.180]; % #F5B82E S2+S3 / FPGA hardware
cPurp  = [0.753 0.518 0.988]; % #C084FC S4 OCR
cPink  = [0.957 0.447 0.565]; % #F47290 S2 layout / S0
cRed   = [0.957 0.247 0.369]; % #F43F5E CPU stall / Slack=0 wall
cGray  = [0.443 0.443 0.478]; % #71717A serial baseline / muted
cSky   = [0.380 0.650 0.980]; % light cobalt for S5/S6

% Extract measured stage totals directly from JSON
sumStage = @(b, fld) sum(arrayfun(@(c) c.(fld), b.chunks)) / 1000.0;
s2_b2  = sumStage(b2, 's2_layout_ms'); s3_b2  = sumStage(b2, 's3_mfr_ms');
s4_b2  = sumStage(b2, 's4_ocr_ms');    s5_b2  = sumStage(b2, 's5_middle_ms');
s2_b3a = sumStage(b3a, 's2_layout_ms'); s3_b3a = sumStage(b3a, 's3_mfr_ms');
s4_b3a = sumStage(b3a, 's4_ocr_ms');    s5_b3a = sumStage(b3a, 's5_middle_ms');
s2_b3b = sumStage(b3b, 's2_layout_ms'); s3_b3b = sumStage(b3b, 's3_mfr_ms');
s4_b3b = sumStage(b3b, 's4_ocr_ms');    s5_b3b = sumStage(b3b, 's5_middle_ms');

fpga_b3a = b3a.fpga_stats.total_board_ms / 1000.0;
fpga_b3b = b3b.fpga_stats.total_board_ms / 1000.0;

sidecar_b3a = s2_b3a + s3_b3a + s4_b3a + s5_b3a;
sidecar_b3b = s2_b3b + s3_b3b + s4_b3b + s5_b3b;
sidecar_dual = 72.0; % Dual-board 8-FFN + stream/OCR decoupling projection
tail_ovh = b3b.exec_s - b3b.vlm_busy_s; % ~0.588 s

%% Figure 5: GPU Critical-Path Compression Potential & Step-Wise Slack Breakdown
fig5 = figure('Visible', 'off', 'Position', [40 40 1380 880], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

alphaPct = 0:1:60;
alpha = alphaPct / 100.0;

% (a) GPU VLM compression vs 90-page E2E execution time
nexttile;
tSerial = b1.vlm_busy_s .* (1 - alpha) + (b1.exec_s - b1.vlm_busy_s);
tCpu    = max(b2.vlm_busy_s .* (1 - alpha), b2.exec_s);
tFpga1  = max(b3b.vlm_busy_s .* (1 - alpha), sidecar_b3b) + tail_ovh;
tFpga2  = max(b3b.vlm_busy_s .* (1 - alpha), sidecar_dual) + tail_ovh;

p1 = plot(alphaPct, tCpu,    '--', 'Color', cRed,   'LineWidth', 2.2); hold on;
p2 = plot(alphaPct, tSerial, '-.', 'Color', cGray,  'LineWidth', 2.0);
p3 = plot(alphaPct, tFpga1,  '-',  'Color', cBlue,  'LineWidth', 2.6);
p4 = plot(alphaPct, tFpga2,  '-',  'Color', cTeal,  'LineWidth', 2.6);

knee1 = (1 - sidecar_b3b / b3b.vlm_busy_s) * 100.0;
knee2 = (1 - sidecar_dual / b3b.vlm_busy_s) * 100.0;
plot(knee1, sidecar_b3b + tail_ovh, 'o', 'Color', cBlue, 'MarkerFaceColor', cBlue, 'MarkerSize', 7.5);
plot(knee2, sidecar_dual + tail_ovh, 'p', 'Color', cTeal, 'MarkerFaceColor', cTeal, 'MarkerSize', 11);

text(knee1 + 2.0, 212, sprintf('单卡拐点 %.1f%% (%.1fs)', knee1, sidecar_b3b + tail_ovh), ...
    'FontSize', 8.5, 'FontWeight', 'bold', 'Color', cBlue);
plot([knee1 knee1 + 2.5], [sidecar_b3b + tail_ovh + 5, 200], ':', 'Color', cBlue, 'LineWidth', 1.1);
text(knee2 - 1.5, 48, sprintf('双卡 8-FFN 拐点 %.1f%% (%.1fs)', knee2, sidecar_dual + tail_ovh), ...
    'HorizontalAlignment', 'right', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.06 0.56 0.50]);
text(30, 314, '纯 CPU 并行: 侧车反压锁死 339.3s (GPU 优化失效)', ...
    'HorizontalAlignment', 'center', 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', cRed);

xlim([0 60]); ylim([28 372]);
xlabel('GPU VLM 关键路径压缩率 (%)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('90 页端到端执行耗时 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) GPU 关键路径压缩对端到端耗时的传导潜力对比', 'FontSize', 11, 'FontWeight', 'bold');
legend([p1 p2 p3 p4], {'2. 纯 CPU 并行 (死锁)', '1. 原始串行 (非 VLM 永不掩蔽)', ...
    '3B. 单卡 FPGA v6 零气泡', '4. 双卡 FPGA + 8-FFN 潜力'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off', 'FontSize', 8.3);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (b) Remaining global Slack Time vs GPU VLM compression
nexttile;
slCpu   = b2.vlm_busy_s .* (1 - alpha) - b2.exec_s;
slFpgaA = b3a.vlm_busy_s .* (1 - alpha) - sidecar_b3a;
slFpgaB = b3b.vlm_busy_s .* (1 - alpha) - sidecar_b3b;
slDual  = b3b.vlm_busy_s .* (1 - alpha) - sidecar_dual;

patch([0 60 60 0], [0 0 115 115], cTeal, 'FaceAlpha', 0.08, 'EdgeColor', 'none'); hold on;
q1 = plot(alphaPct, slCpu,   '--', 'Color', cRed,   'LineWidth', 2.2);
q2 = plot(alphaPct, slFpgaA, '-.', 'Color', cAmber, 'LineWidth', 2.1);
q3 = plot(alphaPct, slFpgaB, '-',  'Color', cBlue,  'LineWidth', 2.5);
q4 = plot(alphaPct, slDual,  '-',  'Color', cTeal,  'LineWidth', 2.6);
q0 = yline(0, '--', 'Color', cRed, 'LineWidth', 1.4);

kneeA = (1 - sidecar_b3a / b3a.vlm_busy_s) * 100.0;
plot([knee1 kneeA knee2], [0 0 0], 'o', 'Color', cRed, 'MarkerFaceColor', 'w', 'LineWidth', 1.8, 'MarkerSize', 6.5);
plot([knee1 8.5],  [-4 -98],  ':', 'Color', cBlue, 'LineWidth', 1.0);
plot([kneeA 26.0], [-4 -138], ':', 'Color', [0.76 0.54 0.04], 'LineWidth', 1.0);
plot([knee2 51.0], [4 64],    ':', 'Color', [0.06 0.56 0.50], 'LineWidth', 1.0);
text(8.5,  -114, sprintf('单卡零气泡拐点 %.1f%%', knee1), 'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cBlue);
text(26.5, -154, sprintf('单卡基础拐点 %.1f%%', kneeA),   'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.76 0.54 0.04]);
text(50.5,   80, sprintf('双卡 8-FFN 拐点 %.1f%%', knee2), 'HorizontalAlignment', 'center', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', [0.06 0.56 0.50]);

xlim([0 60]); ylim([-295 125]);
xlabel('GPU VLM 关键路径压缩率 (%)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('全局剩余 Slack Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) GPU 压缩率对非关键路径 Slack Time 裕量的动态影响', 'FontSize', 11, 'FontWeight', 'bold');
legend([q4 q2 q3 q1 q0], {'双卡 8-FFN (+88.3s)', '单卡 FPGA 基础 (+28.9s)', ...
    '单卡 FPGA 零气泡 (+18.6s)', '纯 CPU 并行 (-185.8s)', 'Slack=0 反转墙'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off', 'FontSize', 8.0);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (c) Step-wise Slack Time hierarchical stacked contribution
nexttile([1 2]);
s3_host_b3a = s3_b3a - fpga_b3a;
s3_host_b3b = s3_b3b - fpga_b3b;
cpu_stall = b2.exec_s - (s2_b2 + s3_b2 + s4_b2 + s5_b2);
sl_pos_a = max(0, b3a.vlm_busy_s - sidecar_b3a);
sl_pos_b = max(0, b3b.vlm_busy_s - sidecar_b3b);
sl_pos_d = max(0, b3b.vlm_busy_s - sidecar_dual);

rowLabels = {'2. 纯 CPU 并行 (无 FPGA)', '3A. 单卡 FPGA v6 基础', ...
             '3B. 单卡 FPGA v6 零气泡', '4. 双卡 FPGA + 8-FFN (潜力)'};
M = [s2_b2,  s3_b2,       0,        s4_b2,  s5_b2,  0,        cpu_stall;
     s2_b3a, s3_host_b3a, fpga_b3a, s4_b3a, s5_b3a, sl_pos_a, 0;
     s2_b3b, s3_host_b3b, fpga_b3b, s4_b3b, s5_b3b, sl_pos_b, 0;
     22.0,   13.0,        2.0,      31.4,   3.6,    sl_pos_d, 0];

bh = barh(1:4, M, 'stacked', 'BarWidth', 0.58, 'EdgeColor', 'w', 'LineWidth', 0.6);
segCols = {cPink, cAmber, [0.95 0.45 0.08], cPurp, cBlue, cTeal, cRed};
for k = 1:7, bh(k).FaceColor = segCols{k}; end
hold on;

xline(b3b.vlm_busy_s, '--', 'Color', cBlue, 'LineWidth', 1.5);
text(b3b.vlm_busy_s, 4.70, sprintf('GPU VLM 关键路径窗口 %.1fs', b3b.vlm_busy_s), ...
    'HorizontalAlignment', 'center', 'FontSize', 8.8, 'FontWeight', 'bold', ...
    'Color', cBlue, 'BackgroundColor', 'w', 'Margin', 1);

for r = 1:4
    acc = 0;
    for k = 1:7
        w = M(r, k);
        if w >= 17.5
            txtCol = 'w';
            if k == 2 || k == 6, txtCol = [0.10 0.12 0.16]; end
            text(acc + w/2, r, sprintf('%.1fs', w), 'HorizontalAlignment', 'center', ...
                'FontSize', 8.2, 'FontWeight', 'bold', 'Color', txtCol);
        end
        acc = acc + w;
    end
end

text(b2.exec_s + 5, 1, '总 339.3s | Slack = -185.8s (反压崩盘)', 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', cRed);
text(b3a.vlm_busy_s + 6, 2, sprintf('辅模型 131.2s (FPGA仅%.2fs) | 正 Slack +%.1fs', fpga_b3a, sl_pos_a), 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', [0.15 0.15 0.18]);
text(b3b.vlm_busy_s + 6, 3, sprintf('辅模型 141.8s (FPGA仅%.2fs) | 正 Slack +%.1fs', fpga_b3b, sl_pos_b), 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', cBlue);
text(b3b.vlm_busy_s + 6, 4, sprintf('辅模型 72.0s (双卡约2.0s) | 正 Slack +%.1fs', sl_pos_d), 'FontSize', 8.4, 'FontWeight', 'bold', 'Color', [0.06 0.56 0.50]);

yticks(1:4); yticklabels(rowLabels); xlim([0 485]); ylim([0.4 5.05]);
xlabel('90 页全量非关键路径阶段耗时与 Slack Time 分层分布 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) 按 MinerU 步骤分层的非关键路径开销与正 Slack Time 贡献剖析', 'FontSize', 11, 'FontWeight', 'bold');
legend({'S2 版面检测', 'S3 非卸载层', 'S3 FPGA W4A8 板端', 'S4 PaddleOCR', ...
    'S5/S6 排版', '正 Slack Time 裕量', 'CPU 队列反压超时'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off', 'FontSize', 8.4);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

exportgraphics(fig5, fullfile(figDir, 'fig5_slack_potential_and_breakdown.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig5);
fprintf('GENERATED fig5 OK\n');
