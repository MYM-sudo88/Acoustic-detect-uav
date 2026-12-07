function metrics = evaluate_array_metrics_d1234(x, c, freqs, ...
                                                N_spokes, N_per_spoke, ...
                                                steer_az_deg, scan_az_deg)
% x = [d1, d2, d3, d4]
% radial positions:
%   r1 = d1
%   r2 = d1 + d2
%   r3 = d1 + d2 + d3
%   r4 = d1 + d2 + d3 + d4

    d1 = x(1);
    d2 = x(2);
    d3 = x(3);
    d4 = x(4);

    r_list = [d1, d1+d2, d1+d2+d3, d1+d2+d3+d4];

    %% Generate geometry
    theta_spokes = linspace(0, 2*pi, N_spokes+1);
    theta_spokes(end) = [];

    pos = [];
    for i = 1:N_spokes
        th = theta_spokes(i);
        for m = 1:N_per_spoke
            r = r_list(m);
            x_m = r * cos(th);
            y_m = r * sin(th);
            z_m = 0;
            pos = [pos; x_m, y_m, z_m];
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
    metrics.array_radius = array_radius;
    metrics.B_wide = B_wide;
    metrics.B_wide_dB = B_wide_dB;
    metrics.BW_3dB_wide = BW_3dB_wide;
    metrics.MSL_wide_dB = MSL_wide_dB;
    metrics.MSL_wide_lin = MSL_wide_lin;
end

%% Steering vector
function a = steer_vec(pos, phi_deg, k)
    u = [cosd(phi_deg); sind(phi_deg); 0];
    a = exp(1j * k * (pos * u));
end