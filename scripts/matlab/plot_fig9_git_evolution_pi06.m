% plot_fig9_git_evolution_pi06.m
% Strictly uses MATLAB native default multi-color palette (defaultAxesColorOrder).
% Reads docs/git_evolution_pi06/summary_4versions_*.csv and per-version <version>_<timestamp>.csv.

repoRoot = 'G:/EDA exp/exp_final_optimize_workflow';
evoDir = fullfile(repoRoot, 'docs', 'git_evolution_pi06');
figDir = fullfile(repoRoot, 'docs', 'figures');

sumList = dir(fullfile(evoDir, 'summary_4versions_*.csv'));
assert(~isempty(sumList), 'No summary_4versions_*.csv found in docs/git_evolution_pi06');
[~, si] = sort({sumList.name});
sumPath = fullfile(sumList(si(end)).folder, sumList(si(end)).name);
S = readtable(sumPath, 'TextType', 'string');
nVer = height(S);

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
co = get(groot, 'defaultAxesColorOrder'); % Native MATLAB default multi-color scheme

% Load 2 Hz CSV traces and compute statistical analysis per version
traces = cell(nVer, 1);
statRows = table();
v1Exec = S.exec_s(1);
v1Net = S.net_total_mb(1);
allInst = [];
allGrp = [];
shortNames = strings(nVer, 1);

for i = 1:nVer
    T = readtable(fullfile(evoDir, S.csv_file(i)), 'TextType', 'string');
    traces{i} = T;
    runMask = (T.phase == "running") & (T.exec_s > 0.2);
    if ~any(runMask), runMask = T.t_s > 0; end
    instV = T.fpga_inst_pct(runMask);
    cpuV = T.cpu_pct(runMask);
    vramMax = max(T.vram_used_mb);
    if contains(S.version(i), "v4_1")
        shortNames(i) = sprintf('V4.1 (%s)', S.commit(i));
    else
        shortNames(i) = sprintf('V%d (%s)', i, S.commit(i));
    end
    allInst = [allInst; instV]; %#ok<AGROW>
    allGrp = [allGrp; repmat(i, numel(instV), 1)]; %#ok<AGROW>

    r = table( ...
        S.version(i), S.commit(i), S.exec_s(i), v1Exec / S.exec_s(i), ...
        v1Exec - S.exec_s(i), (1 - S.exec_s(i) / v1Exec) * 100, ...
        S.board_duty_pct(i), S.wall_duty_pct(i), S.pc_unhidden_pct(i), S.board_wall_eff_pct(i), ...
        S.net_total_mb(i), (1 - S.net_total_mb(i) / v1Net) * 100, ...
        mean(instV), std(instV), median(instV), iqr(instV), prctile(instV, 95), ...
        mean(cpuV), prctile(cpuV, 95), vramMax, S.formulas(i), S.garble_formulas(i), ...
        'VariableNames', { ...
            'version', 'commit', 'exec_s', 'speedup_vs_v1', 'time_saved_s', 'time_reduction_pct', ...
            'board_duty_pct', 'wall_duty_pct', 'pc_unhidden_pct', 'eff_pct', ...
            'net_total_mb', 'net_reduction_pct', ...
            'inst_duty_mean', 'inst_duty_std', 'inst_duty_median', 'inst_duty_iqr', 'inst_duty_p95', ...
            'cpu_mean_pct', 'cpu_p95_pct', 'vram_max_mb', 'formulas', 'garble_formulas'});
    statRows = [statRows; r]; %#ok<AGROW>
end

statOut = fullfile(evoDir, 'matlab_stats_summary.csv');
writetable(statRows, statOut);
fprintf('STATS WRITTEN: %s\n', statOut);
disp(statRows(:, {'version','exec_s','speedup_vs_v1','board_duty_pct','net_total_mb','inst_duty_mean','inst_duty_std','inst_duty_median','garble_formulas'}));

fig = figure('Visible', 'off', 'Position', [40 40 1420 880], 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'loose', 'Padding', 'compact');

% (a) 4-Version Core Execution Time & Speedup (MATLAB default palette)
nexttile;
xCat = reordercats(categorical(shortNames), shortNames);
bh1 = bar(xCat, S.exec_s, 0.56, 'FaceColor', 'flat');
bh1.CData = co(1:nVer, :);
hold on;
for i = 1:nVer
    text(i, S.exec_s(i) + max(S.exec_s) * 0.055, ...
        sprintf('%.1f s\n(%.2fx)', S.exec_s(i), statRows.speedup_vs_v1(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.5, 'FontWeight', 'bold');
end
ylim([0 max(S.exec_s) * 1.22]);
ylabel('pi0.6 18页核心执行耗时 (s)', 'FontSize', 10, 'FontWeight', 'bold');
title('(a) 四代核心版本 pi0.6 端到端核心耗时与相对 V1 加速比', 'FontSize', 10.8, 'FontWeight', 'bold');
grid on; box off;

% (b) 2 Hz Cumulative FPGA Duty Cycle Waveform from Recorded CSVs (MATLAB default ColorOrder)
nexttile;
hold on;
for i = 1:nVer
    T = traces{i};
    rm = (T.phase == "running") & (T.exec_s > 0.2);
    if any(rm)
        plot(T.exec_s(rm), T.fpga_cum_pct(rm), 'LineWidth', 1.8, 'DisplayName', shortNames(i));
    end
end
xlim([0 max(S.exec_s) * 1.03]); ylim([0 108]);
xlabel('核心执行时间轴 (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('FPGA 累计硬件占空比 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title('(b) 四代版本 2 Hz CSV 实测 FPGA 累计占空比演化轨迹', 'FontSize', 10.8, 'FontWeight', 'bold');
legend('Location', 'southoutside', 'Orientation', 'horizontal', 'Box', 'off', 'FontSize', 8.5);
grid on; box off;

% (c) Statistical Distribution of 2 Hz Instantaneous FPGA Load (Boxchart + Mean)
nexttile;
gCat = categorical(allGrp, 1:nVer, shortNames);
hold on;
for i = 1:nVer
    mi = (allGrp == i);
    bc = boxchart(gCat(mi), allInst(mi), 'BoxFaceColor', co(i, :), 'MarkerColor', co(i, :), 'BoxWidth', 0.48);
    bc.BoxFaceAlpha = 0.55;
    plot(i, statRows.inst_duty_mean(i), 'd', 'MarkerSize', 6.5, 'MarkerFaceColor', 'w', 'MarkerEdgeColor', 'k', 'LineWidth', 1.2);
    text(i, 108, sprintf('均%.1f±%.1f\n中%.1f', statRows.inst_duty_mean(i), statRows.inst_duty_std(i), statRows.inst_duty_median(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 7.6, 'FontWeight', 'bold');
end
ylim([-4 122]);
ylabel('2 Hz 瞬时 FPGA 负载分布 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title('(c) 四代版本 2 Hz 瞬时负载箱线分布与均值/标准差/中位数统计', 'FontSize', 10.8, 'FontWeight', 'bold');
grid on; box off;

% (d) Multi-Metric Percentage Evolution & Network Reduction (MATLAB default grouped bar)
nexttile;
mNames = {'板端占空(%)', '墙钟占空(%)', '板墙效率(%)', 'PC暴露(%)', '网流降幅(%)'};
mCats = reordercats(categorical(mNames), mNames);
M = [S.board_duty_pct, S.wall_duty_pct, S.board_wall_eff_pct, S.pc_unhidden_pct, statRows.net_reduction_pct]';
bh4 = bar(mCats, M, 'grouped', 'BarWidth', 0.82);
for i = 1:nVer
    bh4(i).DisplayName = sprintf('%s (%.0fMB)', shortNames(i), S.net_total_mb(i));
end
ylim([0 112]);
ylabel('百分比指标 (%)', 'FontSize', 10, 'FontWeight', 'bold');
title('(d) 四代版本占空比、效率、主机占比与千兆网流缩减全景', 'FontSize', 10.8, 'FontWeight', 'bold');
legend('Location', 'northoutside', 'NumColumns', 2, 'Box', 'off', 'FontSize', 8.0);
grid on; box off;

outPng = fullfile(figDir, 'fig9_git_evolution_pi06_benchmark.png');
exportgraphics(fig, outPng, 'Resolution', 300);
fprintf('EXPORTED: %s\n', outPng);
close(fig);
