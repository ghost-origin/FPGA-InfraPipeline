% plot_fig2_fpga_torch_ops.m
% Source: docs/bench_fpga_torch_unit_v4.json, docs/bench_v6_features.json

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
figDir = fullfile(repoRoot, 'docs', 'figures');
u4 = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_fpga_torch_unit_v4.json')));
v6 = jsondecode(fileread(fullfile(repoRoot, 'docs', 'bench_v6_features.json')));

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
cBlue  = [0.231 0.510 0.965]; cTeal  = [0.078 0.722 0.651];
cAmber = [0.961 0.722 0.180]; cPurp  = [0.659 0.333 0.969];
cPink  = [0.957 0.447 0.565]; cRed   = [0.882 0.114 0.282];
cGray  = [0.392 0.455 0.545];

fig3 = figure('Visible', 'off', 'Position', [60 60 1420 500], 'Color', 'w');
tiledlayout(1, 3, 'TileSpacing', 'loose', 'Padding', 'compact');

% (a) Batch-reuse effective bandwidth scaling
nexttile;
gs = u4.gemm_scaling_768x3072;
bLabels = {'Q8 B=1', 'Q8 B=2', 'Q8 B=4', 'Q8 B=8', 'Q8 B=16', 'W4 FFN B=4', 'W4 FFN B=16'};
bwVals = [gs(1).eff_bw_gbps, gs(2).eff_bw_gbps, gs(3).eff_bw_gbps, gs(4).eff_bw_gbps, ...
          gs(5).eff_bw_gbps, u4.fused_ffn_w4a8.b4.equiv_q8_reuse_bw_gbps, u4.fused_ffn_w4a8.b16.equiv_q8_reuse_bw_gbps];
xC = reordercats(categorical(bLabels), bLabels);
bh = bar(xC, bwVals, 0.62, 'FaceColor', 'flat', 'EdgeColor', 'none');
bh.CData = [cGray; cPurp; cBlue; cBlue; cBlue; cAmber; cTeal];
hold on;
l1 = yline(2.10, ':', 'Color', cRed, 'LineWidth', 1.15);
l2 = yline(7.48, '--', 'Color', cPink, 'LineWidth', 1.1);
for i = 1:numel(bwVals)
    text(i, bwVals(i) + 0.45, sprintf('%.2f', bwVals(i)), 'HorizontalAlignment', 'center', ...
        'FontSize', 8.3, 'FontWeight', 'bold');
end
ylim([0 14.5]); ylabel('等效 Q8 复用带宽 (GB/s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) fpga\_torch 批复用与 W4A8 带宽扩展', 'FontSize', 11, 'FontWeight', 'bold');
legend([l2 l1], {'v3 复用目标 7.48 GB/s', 'DDR3 物理上限 2.10 GB/s'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.0);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (b) Fused NEON rx_fp16 vs rx_fp32 wall latency
nexttile;
rx = v6.rx_fp16_sweep;
idxSel = [1 2 4 5]; % B = 1, 4, 64, 256 (clean steady trend)
bNames = arrayfun(@(k) sprintf('B=%d', rx(k).batch), idxSel, 'UniformOutput', false);
w32 = arrayfun(@(k) rx(k).fp32_wall_ms, idxSel);
w16 = arrayfun(@(k) rx(k).fp16_wall_ms, idxSel);
gains = arrayfun(@(k) rx(k).wall_gain_pct, idxSel);
xB = reordercats(categorical(bNames), bNames);
bRx = bar(xB, [w32(:), w16(:)], 'grouped', 'BarWidth', 0.76);
bRx(1).FaceColor = cPurp; bRx(1).EdgeColor = 'none';
bRx(2).FaceColor = cTeal; bRx(2).EdgeColor = 'none';
hold on;
for j = 1:numel(idxSel)
    xm = mean([bRx(1).XEndPoints(j), bRx(2).XEndPoints(j)]);
    ym = max(w32(j), w16(j));
    text(xm, ym + 4.8, sprintf('%+.1f%%', gains(j)), 'HorizontalAlignment', 'center', ...
        'FontSize', 8.5, 'FontWeight', 'bold', 'Color', cBlue);
end
ylim([0 155]); ylabel('端到端墙上耗时 (ms)', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) 第六版融合 NEON rx\_fp16 回传收益', 'FontSize', 11, 'FontWeight', 'bold');
legend({'FP32 回传', '融合 NEON FP16 回传'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; ax = gca; ax.GridAlpha = 0.25; box off;

% (c) CompactSubgraph PreLN-FFN Q8 vs W4 + out_q8 chaining
nexttile;
cw = v6.compact_w4_outq8;
yyaxis left;
xM = reordercats(categorical({'Q8 紧凑子图', 'W4 + out\_q8 直通'}), {'Q8 紧凑子图', 'W4 + out\_q8 直通'});
bC = bar(xM, [cw.q8_wall_ms, cw.w4_wall_ms], 0.48, 'FaceColor', 'flat', 'EdgeColor', 'none');
bC.CData = [cBlue; cTeal];
hold on;
text(1, cw.q8_wall_ms * 0.48, sprintf('%.2f ms', cw.q8_wall_ms), 'HorizontalAlignment', 'center', 'FontSize', 9.2, 'FontWeight', 'bold', 'Color', 'w');
text(2, cw.w4_wall_ms * 0.45, sprintf('%.2f ms\n(%.2fx)', cw.w4_wall_ms, cw.speedup_x), 'HorizontalAlignment', 'center', 'FontSize', 9.0, 'FontWeight', 'bold', 'Color', [0.06 0.14 0.16]);
ylim([0 22]); ylabel('端到端墙上耗时 (ms)', 'FontSize', 10, 'FontWeight', 'bold');
ax = gca; ax.YColor = cBlue;

yyaxis right;
pCma = plot([1 2], [cw.cma_q8_mb, cw.cma_w4_mb], '-o', 'Color', cAmber, 'LineWidth', 1.65, 'MarkerFaceColor', cAmber, 'MarkerSize', 6.5);
text(1, cw.cma_q8_mb + 0.055, sprintf('CMA %.2f MB', cw.cma_q8_mb), 'HorizontalAlignment', 'center', 'FontSize', 8.6, 'FontWeight', 'bold', 'Color', [0.72 0.44 0.02], 'BackgroundColor', 'w', 'Margin', 0.4);
text(2.06, cw.cma_w4_mb + 0.062, sprintf('CMA %.2f MB (-50%%)', cw.cma_w4_mb), 'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold', 'Color', [0.72 0.44 0.02], 'BackgroundColor', 'w', 'Margin', 0.5);
ylim([0 0.72]); ylabel('板端 CMA 权重占用 (MB)', 'FontSize', 10, 'FontWeight', 'bold');
ax.YColor = [0.75 0.45 0.02];
title('(c) 紧凑子图 W4A8+out\_q8 提速与 CMA 减半', 'FontSize', 11, 'FontWeight', 'bold');
legend([bC pCma], {'端到端墙上耗时 (左轴)', '板端 CMA 占用 (右轴)'}, ...
    'Location', 'northoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.2);
grid on; ax.GridAlpha = 0.25; box off;

exportgraphics(fig3, fullfile(figDir, 'fig3_fpga_torch_operator_scaling.png'), 'Resolution', 300, 'BackgroundColor', 'white');
close(fig3);
fprintf('GENERATED fig3 OK\n');
