function f = array_objectives_d1234(x, c, freqs, N_spokes, N_per_spoke, ...
                                    steer_az_deg, scan_az_deg)
% x = [d1, d2, d3, d4]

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