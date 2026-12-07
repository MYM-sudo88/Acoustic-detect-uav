function [beamwidth_3dB, MSL_dB, MSL_lin] = evaluate_pattern_metrics(scan_deg, B_lin, steer_deg)

    scan_deg = scan_deg(:).';
    B_lin = B_lin(:).';

    B_lin = B_lin / max(B_lin);
    B_dB = 20*log10(B_lin + 1e-12);

    [~, idx0] = min(abs(scan_deg - steer_deg));

    %% -3 dB beamwidth
    left_idx = idx0;
    while left_idx > 1 && B_dB(left_idx) > -3
        left_idx = left_idx - 1;
    end

    right_idx = idx0;
    while right_idx < length(B_dB) && B_dB(right_idx) > -3
        right_idx = right_idx + 1;
    end

    if left_idx == 1 || right_idx == length(B_dB)
        beamwidth_3dB = NaN;
    else
        left_bw = interp1(B_dB(left_idx:left_idx+1), ...
                          scan_deg(left_idx:left_idx+1), ...
                          -3, 'linear', 'extrap');
        right_bw = interp1(B_dB(right_idx-1:right_idx), ...
                           scan_deg(right_idx-1:right_idx), ...
                           -3, 'linear', 'extrap');
        beamwidth_3dB = right_bw - left_bw;
    end

    %% first minima around mainlobe
    left_min_idx = 1;
    found_left = false;
    for i = idx0-1:-1:2
        if B_lin(i) < B_lin(i-1) && B_lin(i) < B_lin(i+1)
            left_min_idx = i;
            found_left = true;
            break;
        end
    end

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
        side_vals_dB = B_dB(mask);

        MSL_lin = max(side_vals_lin);
        MSL_dB = max(side_vals_dB);
    end
end