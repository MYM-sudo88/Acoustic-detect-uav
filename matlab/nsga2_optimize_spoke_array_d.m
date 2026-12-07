clc; clear; close all;

%% =========================================================
% NSGA-II optimization for spoke microphone array
% 8 spokes, 4 microphones per spoke
%
% Variables:
%   d1: center -> mic1
%   d2: mic1   -> mic2
%   d3: mic2   -> mic3
%   d4: mic3   -> mic4
%
% Radial positions on each spoke:
%   r1 = d1
%   r2 = d1 + d2
%   r3 = d1 + d2 + d3
%   r4 = d1 + d2 + d3 + d4
%
% Objectives:
%   1) minimize wideband -3 dB beamwidth
%   2) minimize wideband maximum sidelobe level (linear amplitude)
%% =========================================================

%% Basic parameters
c = 343;                 % sound speed (m/s)
f0 = 1200;               % reference frequency for spacing constraint (Hz)

N_spokes = 8;            % number of spokes
N_per_spoke = 4;         % microphones per spoke
steer_az_deg = 0;        % steering azimuth
scan_az_deg = -180:0.2:180;

% Wideband evaluation band
f_min = 500;
f_max = 1950;
N_freq = 50;
freqs = linspace(f_min, f_max, N_freq);

%% Variable bounds
d_upper = c / (2*f0);    % upper bound
d_lower = 0.005;         % lower bound for d2,d3,d4
d1_min  = 0.088;         % d1 >= 88 mm

if d1_min > d_upper
    error('Infeasible bounds: d1_min = %.4f m > d_upper = %.4f m', d1_min, d_upper);
end

lb = [d1_min, d_lower, d_lower, d_lower];
ub = [d_upper, d_upper, d_upper, d_upper];

fprintf('Optimization variables: [d1, d2, d3, d4]\n');
fprintf('Constraint: d1 >= %.4f m (%.1f mm)\n', d1_min, d1_min*1000);
fprintf('Other variable lower bound: %.4f m\n', d_lower);
fprintf('Upper bound from c/(2f0): %.4f m\n', d_upper);
fprintf('No center microphone.\n');

%% Objective function
objFun = @(x) array_objectives_d1234(x, c, freqs, N_spokes, N_per_spoke, ...
                                     steer_az_deg, scan_az_deg);

%% NSGA-II options
opts = optimoptions('gamultiobj', ...
    'PopulationSize', 250, ...
    'MaxGenerations', 150, ...
    'FunctionTolerance', 1e-5, ...
    'UseParallel', true, ...
    'Display', 'iter', ...
    'PlotFcn', {@gaplotpareto});

%% Run NSGA-II
nvars = 4;
[x_opt, fval, exitflag, output, population, scores] = gamultiobj( ...
    objFun, nvars, [], [], [], [], lb, ub, opts);

%% Sort Pareto solutions by total radius r4
R_all = sum(x_opt, 2);     % since r4 = d1+d2+d3+d4
[R_sorted, idx] = sort(R_all);
x_sorted = x_opt(idx, :);
f_sorted = fval(idx, :);

%% Print Pareto results
fprintf('\n================ Pareto Solutions ================\n');
fprintf('%10s %10s %10s %10s %14s %18s %18s\n', ...
    'd1(m)','d2(m)','d3(m)','d4(m)','r4(m)','Beamwidth(deg)','MSL(lin)');

for i = 1:size(x_sorted,1)
    fprintf('%10.5f %10.5f %10.5f %10.5f %14.5f %18.5f %18.5f\n', ...
        x_sorted(i,1), x_sorted(i,2), x_sorted(i,3), x_sorted(i,4), ...
        sum(x_sorted(i,:)), f_sorted(i,1), f_sorted(i,2));
end
fprintf('==================================================\n');

%% Recover dB sidelobe for display
MSL_dB = zeros(size(x_sorted,1),1);
BW_deg = zeros(size(x_sorted,1),1);

for i = 1:size(x_sorted,1)
    metrics = evaluate_array_metrics_d1234(x_sorted(i,:), c, freqs, ...
        N_spokes, N_per_spoke, steer_az_deg, scan_az_deg);
    MSL_dB(i) = metrics.MSL_wide_dB;
    BW_deg(i) = metrics.BW_3dB_wide;
end

%% Pareto plot
figure('Name','Pareto Front');
scatter(f_sorted(:,1), f_sorted(:,2), 45, R_sorted, 'filled');
grid on;
xlabel('-3 dB Beamwidth (deg)');
ylabel('Maximum Sidelobe (linear amplitude)');
title('NSGA-II Pareto Front (No Center Mic)');
cb = colorbar;
cb.Label.String = 'Outer Radius r4 = d1+d2+d3+d4 (m)';

%% Plot outer radius vs metrics
figure('Name','Outer Radius vs Metrics');
yyaxis left
plot(R_sorted, BW_deg, '-o', 'LineWidth', 1.5);
ylabel('-3 dB Beamwidth (deg)');
grid on;

yyaxis right
plot(R_sorted, MSL_dB, '-s', 'LineWidth', 1.5);
ylabel('Maximum Sidelobe Level (dB)');

xlabel('Outer Radius r4 (m)');
title('Outer Radius versus Beamwidth and Sidelobe Level');

%% Choose compromise solution: closest to normalized ideal point
F = f_sorted;
F_norm = (F - min(F,[],1)) ./ (max(F,[],1) - min(F,[],1) + eps);
dist2ideal = sqrt(sum(F_norm.^2, 2));
[~, best_idx] = min(dist2ideal);

x_best = x_sorted(best_idx, :);
metrics_best = evaluate_array_metrics_d1234(x_best, c, freqs, ...
    N_spokes, N_per_spoke, steer_az_deg, scan_az_deg);

r1 = x_best(1);
r2 = x_best(1) + x_best(2);
r3 = x_best(1) + x_best(2) + x_best(3);
r4 = x_best(1) + x_best(2) + x_best(3) + x_best(4);

fprintf('\n=========== Recommended Compromise Solution ===========\n');
fprintf('d1 = %.6f m (%.2f mm)\n', x_best(1), x_best(1)*1000);
fprintf('d2 = %.6f m (%.2f mm)\n', x_best(2), x_best(2)*1000);
fprintf('d3 = %.6f m (%.2f mm)\n', x_best(3), x_best(3)*1000);
fprintf('d4 = %.6f m (%.2f mm)\n', x_best(4), x_best(4)*1000);

fprintf('r1 = %.6f m (%.2f mm)\n', r1, r1*1000);
fprintf('r2 = %.6f m (%.2f mm)\n', r2, r2*1000);
fprintf('r3 = %.6f m (%.2f mm)\n', r3, r3*1000);
fprintf('r4 = %.6f m (%.2f mm)\n', r4, r4*1000);

fprintf('Total mic count = %d\n', size(metrics_best.pos,1));
fprintf('Wideband beamwidth = %.6f deg\n', metrics_best.BW_3dB_wide);
fprintf('Wideband MSL       = %.6f dB\n', metrics_best.MSL_wide_dB);
fprintf('Wideband MSL (lin) = %.6f\n', metrics_best.MSL_wide_lin);
fprintf('=======================================================\n');

%% Plot recommended beam pattern
figure('Name','Recommended Wideband Beam Pattern');
plot(scan_az_deg, metrics_best.B_wide_dB, 'LineWidth', 1.8); hold on;
yline(-3, '--r', '-3 dB');
grid on;
xlabel('Azimuth (deg)');
ylabel('Normalized Response (dB)');
title('Recommended Wideband Beam Pattern (No Center Mic)');
ylim([-60 0]);

%% Plot recommended geometry
figure('Name','Recommended Array Geometry');
plot(metrics_best.pos(:,1), metrics_best.pos(:,2), 'o', ...
    'LineWidth', 1.5, 'MarkerSize', 7);
hold on;

for i = 1:N_spokes
    th = 2*pi*(i-1)/N_spokes;
    plot([0, metrics_best.array_radius*cos(th)], ...
         [0, metrics_best.array_radius*sin(th)], '--');
end

axis equal;
grid on;
xlabel('x (m)');
ylabel('y (m)');
title(sprintf('Recommended Geometry (No Center Mic): [d1,d2,d3,d4] = [%.3f %.3f %.3f %.3f] m', ...
    x_best(1), x_best(2), x_best(3), x_best(4)));
legend('Array mics', 'Spokes', 'Location', 'best');

%% =========================================================
% Local functions
%% =========================================================

function f = array_objectives_d1234(x, c, freqs, N_spokes, N_per_spoke, ...
                                    steer_az_deg, scan_az_deg)

    metrics = evaluate_array_metrics_d1234(x, c, freqs, ...
        N_spokes, N_per_spoke, steer_az_deg, scan_az_deg);

    % Objective 1: minimize wideband -3 dB beamwidth
    f1 = metrics.BW_3dB_wide;

    % Objective 2: minimize wideband maximum sidelobe (linear amplitude)
    f2 = metrics.MSL_wide_lin;

    if isnan(f1) || isnan(f2) || isinf(f1) || isinf(f2)
        f1 = 1e6;
        f2 = 1e6;
    end

    f = [f1, f2];
end

function metrics = evaluate_array_metrics_d1234(x, c, freqs, ...
    N_spokes, N_per_spoke, steer_az_deg, scan_az_deg)

    % x = [d1, d2, d3, d4]
    d1 = x(1);
    d2 = x(2);
    d3 = x(3);
    d4 = x(4);

    r_list = [d1, d1+d2, d1+d2+d3, d1+d2+d3+d4];

    %% Generate geometry
    theta_spokes = linspace(0, 2*pi, N_spokes+1);
    theta_spokes(end) = [];

    pos = zeros(N_spokes * N_per_spoke, 3);
    idx = 1;
    for i = 1:N_spokes
        th = theta_spokes(i);
        for m = 1:N_per_spoke
            r = r_list(m);
            pos(idx,:) = [r*cos(th), r*sin(th), 0];
            idx = idx + 1;
        end
    end

    N = size(pos,1);
    array_radius = r_list(end);

    %% Wideband beamforming
    N_freq = numel(freqs);
    B_all = zeros(N_freq, numel(scan_az_deg));

    for fi = 1:N_freq
        f = freqs(fi);
        lambda = c / f;
        k = 2*pi / lambda;

        a0 = steer_vec(pos, steer_az_deg, k);

        B = zeros(size(scan_az_deg));
        for ii = 1:length(scan_az_deg)
            a = steer_vec(pos, scan_az_deg(ii), k);
            B(ii) = abs((a0' * a) / N);
        end

        B = B / max(B);
        B_all(fi,:) = B;
    end

    %% Incoherent power average
    P_all = B_all.^2;
    P_wide = mean(P_all, 1);
    P_wide = P_wide / max(P_wide);

    B_wide = sqrt(P_wide);
    B_wide_dB = 20*log10(B_wide + 1e-12);

    %% Pattern metrics
    [BW_3dB_wide, MSL_wide_dB, MSL_wide_lin] = ...
        evaluate_pattern_metrics(scan_az_deg, B_wide, steer_az_deg);

    %% Output
    metrics.x = x;
    metrics.r_list = r_list;
    metrics.pos = pos;
    metrics.N_total = N;
    metrics.array_radius = array_radius;
    metrics.B_wide = B_wide;
    metrics.B_wide_dB = B_wide_dB;
    metrics.BW_3dB_wide = BW_3dB_wide;
    metrics.MSL_wide_dB = MSL_wide_dB;
    metrics.MSL_wide_lin = MSL_wide_lin;
end

function a = steer_vec(pos, phi_deg, k)
    u = [cosd(phi_deg); sind(phi_deg); 0];
    a = exp(1j * (pos * u) * k);
end

function [beamwidth_3dB, MSL_dB, MSL_lin] = evaluate_pattern_metrics(scan_deg, B_lin, steer_deg)
    scan_deg = scan_deg(:).';
    B_lin = B_lin(:).';

    B_lin = B_lin / max(B_lin);
    B_dB = 20*log10(B_lin + 1e-12);

    [~, idx0] = min(abs(scan_deg - steer_deg));

    % find left -3 dB crossing
    left_idx = idx0;
    while left_idx > 1 && B_dB(left_idx) > -3
        left_idx = left_idx - 1;
    end

    % find right -3 dB crossing
    right_idx = idx0;
    while right_idx < length(B_dB) && B_dB(right_idx) > -3
        right_idx = right_idx + 1;
    end

    if left_idx == 1 || right_idx == length(B_dB)
        beamwidth_3dB = NaN;
    else
        left_bw = interp1(B_dB(left_idx:left_idx+1), scan_deg(left_idx:left_idx+1), ...
            -3, 'linear', 'extrap');
        right_bw = interp1(B_dB(right_idx-1:right_idx), scan_deg(right_idx-1:right_idx), ...
            -3, 'linear', 'extrap');
        beamwidth_3dB = right_bw - left_bw;
    end

    % find first local minimum to the left of mainlobe
    left_min_idx = 1;
    found_left = false;
    for i = idx0-1:-1:2
        if B_lin(i) < B_lin(i-1) && B_lin(i) < B_lin(i+1)
            left_min_idx = i;
            found_left = true;
            break;
        end
    end

    % find first local minimum to the right of mainlobe
    right_min_idx = length(B_lin);
    found_right = false;
    for i = idx0+1:length(B_lin)-1
        if B_lin(i) < B_lin(i-1) && B_lin(i) < B_lin(i+1)
            right_min_idx = i;
            found_right = true;
            break;
        end
    end

    if ~(found_left && found_right) || left_min_idx >= right_min_idx
        MSL_dB = NaN;
        MSL_lin = NaN;
    else
        mask = true(size(B_lin));
        mask(left_min_idx:right_min_idx) = false;
        side_vals_lin = B_lin(mask);
        side_vals_dB  = B_dB(mask);
        MSL_lin = max(side_vals_lin);
        MSL_dB  = max(side_vals_dB);
    end
end
