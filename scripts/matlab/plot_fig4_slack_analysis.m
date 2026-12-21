% plot_fig4_slack_analysis.m
% Unified Light-Mode T3 HTML Dashboard Palette & Publication-Grade Fine-Line Layout
% Source: docs/bench_three_baselines_all.json, docs/bench_b3_fpga_cpm_v6_q8opt.json

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end

tb = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_three_baselines_all.json')));
q8 = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_b3_fpga_cpm_v6_q8opt.json')));
b1 = tb.baselines.b1_serial; b2 = tb.baselines.b2_cpu_cpm;
b3a = tb.baselines.b3_fpga_cpm; b3b = q8;

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');

% Exact Light-Mode T3 HTML Dashboard Palette
cPink    = [0.957 0.447 0.565]; % #F47290 S0 / S2
cBlue    = [0.231 0.510 0.965]; % #3B82F6 S1 / single-board opt
cAmber   = [0.961 0.722 0.180]; % #F5B82E S2+S3 / FPGA offload
cAmberTx = [0.706 0.325 0.035]; % #B45309 readable amber text
cPurp    = [0.659 0.333 0.969]; % #A855F7 S4 OCR
cTeal    = [0.078 0.722 0.651]; % #14B8A6 S5+S6 / positive Slack / dual-board
cTealTx  = [0.059 0.463 0.431]; % #0F766E readable teal text
cRed     = [0.882 0.114 0.282]; % #E11D48 danger line / Slack=0 wall
cRose    = [0.984 0.443 0.522]; % #FB7185 soft rose fill for CPU stall bar
cSlate   = [0.392 0.455 0.545]; % #64748B serial baseline / muted
cDeep    = [0.114 0.306 0.847]; % #1D4ED8 FPGA board 0.98s marker
cInk     = [0.059 0.090 0.165]; % #0F172A title / primary text
cAxis    = [0.278 0.333 0.412]; % #475569 axis ticks & spine
cGrid    = [0.886 0.910 0.941]; % #E2E8F0 soft T3 border/grid

sumStage = @(b, fld) sum(arrayfun(@(c) c.(fld), b.chunks)) / 1000.0;
s2_b2  = sumStage(b2, 's2_layout_ms');  s3_b2  = sumStage(b2, 's3_mfr_ms');
s4_b2  = sumStage(b2, 's4_ocr_ms');     s5_b2  = sumStage(b2, 's5_middle_ms');
s2_b3a = sumStage(b3a, 's2_layout_ms'); s3_b3a = sumStage(b3a, 's3_mfr_ms');
s4_b3a = sumStage(b3a, 's4_ocr_ms');    s5_b3a = sumStage(b3a, 's5_middle_ms');
s2_b3b = sumStage(b3b, 's2_layout_ms'); s3_b3b = sumStage(b3b, 's3_mfr_ms');
s4_b3b = sumStage(b3b, 's4_ocr_ms');    s5_b3b = sumStage(b3b, 's5_middle_ms');

fpga_b3a = b3a.fpga_stats.total_board_ms / 1000.0;
fpga_b3b = b3b.fpga_stats.total_board_ms / 1000.0;
sidecar_b3a = s2_b3a + s3_b3a + s4_b3a + s5_b3a;
sidecar_b3b = s2_b3b + s3_b3b + s4_b3b + s5_b3b;
sidecar_dual = 72.0;
tail_ovh = b3b.exec_s - b3b.vlm_busy_s;

styleAx = @(ax) set(ax, 'FontSize', 8.8, 'XColor', cAxis, 'YColor', cAxis, ...
    'GridColor', cGrid, 'GridAlpha', 0.95, 'LineWidth', 0.75, 'TickDir', 'out', 'Box', 'off');

fig5 = figure('Visible', 'off', 'Position', [40 40 1320 820], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

alphaPct = 0:1:60;
alpha = alphaPct / 100.0;
knee1 = (1 - sidecar_b3b / b3b.vlm_busy_s) * 100.0;
kneeA = (1 - sidecar_b3a / b3a.vlm_busy_s) * 100.0;
knee2 = (1 - sidecar_dual / b3b.vlm_busy_s) * 100.0;

% (a) GPU VLM compression vs 90-page E2E execution time
nexttile;
tSerial = b1.vlm_busy_s .* (1 - alpha) + (b1.exec_s - b1.vlm_busy_s);
tCpu    = max(b2.vlm_busy_s .* (1 - alpha), b2.exec_s);
tFpga1  = max(b3b.vlm_busy_s .* (1 - alpha), sidecar_b3b) + tail_ovh;
tFpga2  = max(b3b.vlm_busy_s .* (1 - alpha), sidecar_dual) + tail_ovh;

p1 = plot(alphaPct, tCpu,    '--', 'Color', cRed,   'LineWidth', 1.45); hold on;
p2 = plot(alphaPct, tSerial, '-.', 'Color', cSlate, 'LineWidth', 1.35);
p3 = plot(alphaPct, tFpga1,  '-',  'Color', cBlue,  'LineWidth', 1.75);
p4 = plot(alphaPct, tFpga2,  '-',  'Color', cTeal,  'LineWidth', 1.75);

plot(knee1, sidecar_b3b + tail_ovh, 'o', 'Color', 'w', 'MarkerFaceColor', cBlue, 'MarkerSize', 6.5, 'LineWidth', 1.1);
plot(knee2, sidecar_dual + tail_ovh, 'o', 'Color', 'w', 'MarkerFaceColor', cTeal, 'MarkerSize', 7.2, 'LineWidth', 1.1);
plot([knee1 knee1 + 2.5], [sidecar_b3b + tail_ovh + 6, 206], ':', 'Color', cBlue, 'LineWidth', 0.9);
text(knee1 + 2.5, 218, sprintf('单卡拐点 %.1f%% (%.1fs)', knee1, sidecar_b3b + tail_ovh), ...
    'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cBlue);
text(knee2 - 1.5, 50, sprintf('双卡 8-FFN 拐点 %.1f%% (%.1fs)', knee2, sidecar_dual + tail_ovh), ...
    'HorizontalAlignment', 'right', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cTealTx);
text(30, 318, '纯 CPU 并行: 辅模型反压锁死 339.3s (GPU 加速失效)', ...
    'HorizontalAlignment', 'center', 'FontSize', 8.1, 'Color', cRed);

xlim([0 60]); ylim([28 368]);
xlabel('GPU VLM 关键路径压缩率 (%)', 'FontSize', 9.5, 'Color', cInk);
ylabel('90 页端到端执行耗时 (s)', 'FontSize', 9.5, 'Color', cInk);
title('(a) GPU 关键路径压缩对端到端耗时的传导潜力', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend([p1 p2 p3 p4], {'纯 CPU 并行 (死锁)', '原始串行 (非 VLM 难掩蔽)', ...
    '单卡 FPGA v6 零气泡', '双卡 FPGA + 8-FFN 潜力'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 2, 'Box', 'off', 'FontSize', 8.2);
grid on; styleAx(gca);

% (b) Remaining global Slack Time vs GPU VLM compression
nexttile;
slCpu   = b2.vlm_busy_s .* (1 - alpha) - b2.exec_s;
slFpgaA = b3a.vlm_busy_s .* (1 - alpha) - sidecar_b3a;
slFpgaB = b3b.vlm_busy_s .* (1 - alpha) - sidecar_b3b;
slDual  = b3b.vlm_busy_s .* (1 - alpha) - sidecar_dual;

patch([0 60 60 0], [0 0 120 120], cTeal, 'FaceAlpha', 0.055, 'EdgeColor', 'none'); hold on;
q0 = yline(0, '--', 'Color', cRed, 'LineWidth', 1.05);
q1 = plot(alphaPct, slCpu,   '--', 'Color', cRed,   'LineWidth', 1.45);
q2 = plot(alphaPct, slFpgaA, '-.', 'Color', cAmber, 'LineWidth', 1.50);
q3 = plot(alphaPct, slFpgaB, '-',  'Color', cBlue,  'LineWidth', 1.75);
q4 = plot(alphaPct, slDual,  '-',  'Color', cTeal,  'LineWidth', 1.75);

plot([knee1 kneeA knee2], [0 0 0], 'o', 'Color', cRed, 'MarkerFaceColor', 'w', 'LineWidth', 1.3, 'MarkerSize', 5.5);
plot([knee1 8.5],  [-5 -96],  ':', 'Color', cBlue,    'LineWidth', 0.9);
plot([kneeA 26.5], [-5 -136], ':', 'Color', cAmberTx, 'LineWidth', 0.9);
plot([knee2 51.0], [5 62],    ':', 'Color', cTealTx,  'LineWidth', 0.9);
text(8.5,  -112, sprintf('单卡零气泡 %.1f%%', knee1), 'HorizontalAlignment', 'center', 'FontSize', 8.1, 'FontWeight', 'bold', 'Color', cBlue);
text(26.5, -152, sprintf('单卡基础 %.1f%%', kneeA),   'HorizontalAlignment', 'center', 'FontSize', 8.1, 'FontWeight', 'bold', 'Color', cAmberTx);
text(50.5,   77, sprintf('双卡 8-FFN %.1f%%', knee2), 'HorizontalAlignment', 'center', 'FontSize', 8.1, 'FontWeight', 'bold', 'Color', cTealTx);

xlim([0 60]); ylim([-290 120]);
xlabel('GPU VLM 关键路径压缩率 (%)', 'FontSize', 9.5, 'Color', cInk);
ylabel('全局剩余 Slack Time (s)', 'FontSize', 9.5, 'Color', cInk);
title('(b) GPU 压缩率对非关键路径 Slack Time 裕量的动态影响', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend([q4 q2 q3 q1 q0], {'双卡 8-FFN (+88.3s)', '单卡基础 (+28.9s)', ...
    '单卡零气泡 (+18.6s)', '纯 CPU 并行 (-185.8s)', 'Slack=0 反转墙'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off', 'FontSize', 8.0);
grid on; styleAx(gca);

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

bh = barh(1:4, M, 'stacked', 'BarWidth', 0.46, 'EdgeColor', 'w', 'LineWidth', 1.1);
segCols = {cPink, cAmber, cDeep, cPurp, cBlue, cTeal, cRose};
for k = 1:7, bh(k).FaceColor = segCols{k}; end
hold on;

xline(b3b.vlm_busy_s, '--', 'Color', cBlue, 'LineWidth', 1.15);
text(b3b.vlm_busy_s, 4.64, sprintf('GPU VLM 关键路径窗口 %.1fs', b3b.vlm_busy_s), ...
    'HorizontalAlignment', 'center', 'FontSize', 8.4, 'FontWeight', 'bold', ...
    'Color', cBlue, 'BackgroundColor', 'w', 'Margin', 1);

for r = 1:4
    acc = 0;
    for k = 1:7
        w = M(r, k);
        if w >= 17.5
            txtCol = 'w';
            if k == 2, txtCol = cInk; end
            text(acc + w/2, r, sprintf('%.1fs', w), 'HorizontalAlignment', 'center', ...
                'FontSize', 8.0, 'FontWeight', 'bold', 'Color', txtCol);
        end
        acc = acc + w;
    end
end

text(b2.exec_s + 5, 1, '总 339.3s | Slack = -185.8s (纯 CPU 收尾崩盘)', 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cRed);
text(b3a.vlm_busy_s + 6, 2, sprintf('辅模型 131.2s (FPGA 仅 %.2fs) | 正 Slack +%.1fs', fpga_b3a, sl_pos_a), 'FontSize', 8.2, 'Color', cInk);
text(b3b.vlm_busy_s + 6, 3, sprintf('辅模型 141.8s (FPGA 仅 %.2fs) | 正 Slack +%.1fs', fpga_b3b, sl_pos_b), 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cBlue);
text(b3b.vlm_busy_s + 6, 4, sprintf('辅模型 72.0s (双卡约 2.0s) | 正 Slack +%.1fs', sl_pos_d), 'FontSize', 8.2, 'FontWeight', 'bold', 'Color', cTealTx);

yticks(1:4); yticklabels(rowLabels); xlim([0 495]); ylim([0.45 4.98]);
xlabel('90 页全量非关键路径阶段耗时与 Slack Time 分层分布 (s)', 'FontSize', 9.5, 'Color', cInk);
title('(c) 按 MinerU 步骤分层的非关键路径开销与正 Slack Time 贡献剖析', 'FontSize', 10.6, 'FontWeight', 'bold', 'Color', cInk);
legend({'S2 版面检测', 'S3 非卸载层', 'S3 FPGA 板端', 'S4 PaddleOCR', ...
    'S5/S6 排版', '正 Slack Time 裕量', 'CPU ocr\_rec 反压超时'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'NumColumns', 4, 'Box', 'off', 'FontSize', 8.2);
grid on; styleAx(gca);

exportgraphics(fig5, fullfile(figDir, 'fig5_slack_potential_and_breakdown.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig5);
fprintf('GENERATED fig5 OK\n');
