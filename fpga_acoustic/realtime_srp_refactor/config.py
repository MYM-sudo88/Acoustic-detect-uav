from dataclasses import dataclass, field


@dataclass
class RealtimeConfig:
    # Hardware / stream
    serial_number: bytes | None = b"FTADJN4O"
    num_channels: int = 32
    num_spokes: int = 8
    mics_per_spoke: int = 4
    sample_rate: int = 48000
    sound_speed: float = 343.0
    cls_fixed_scale: float = 1.0 / 32768.0
    chunk: int = 65536
    latency_ms: int = 2
    buffer_seconds: float = 8.0

    # Array geometry
    spoke_radii_m: list[float] = field(
        default_factory=lambda: [0.142914, 0.285819, 0.371985, 0.459226]
    )
    channel_map: list[int] = field(
        default_factory=lambda: [
            1, 0, 3, 2,
            5, 4, 7, 6,
            9, 8, 11, 10,
            13, 12, 15, 14,
            17, 16, 19, 18,
            21, 20, 23, 22,
            25, 24, 27, 26,
            29, 28, 31, 30,
        ]
    )
    mic_xyz_m: list[list[float]] | None = None
    array_rotation_offset_deg: float = 0.0
    array_clockwise: bool = False
    steering_delay_sign: float = -1.0
    channel_delay_samples: list[float] = field(default_factory=lambda: [0.0] * 32)
    manual_disabled_channels: list[int] = field(default_factory=list)

    # Detection model
    model_path: str = r".../Models_7_30_fixed/cnn_mfcc.pt"
    npz_path: str = r".../outputs_7_30_fixed/mfcc.npz"
    cnn_channels: int = 128
    cnn_dropout: float = 0.3
    cls_use_bandpass: bool = True
    cls_bp_lo: float = 80.0
    cls_bp_hi: float = 2500.0
    cls_use_preemph: bool = True
    cls_preemph: float = 0.97
    cls_win_dur: float = 0.032
    cls_hop_ratio: float = 0.5
    cls_window: str = "hamming"
    cls_n_fft: int = 4096
    cls_center: bool = False
    cls_n_mfcc: int = 13
    cls_mfcc_top_db: float = 80.0
    cls_mfcc_amin: float = 1e-10
    cls_bad_ch_rms_ratio: float = 6.0
    cls_topk: int = 8

    # Detection fusion
    debug_det_channel_details: bool = False
    # Training used waveform amplitudes directly after PCM scaling. Keep RMS
    # normalization disabled so realtime MFCCs follow the same distribution.
    det_use_rms_norm: bool = False
    det_rms_target: float = 0.0010
    det_rms_gain_max: float = 3.0
    det_rms_gain_min: float = 0.5
    min_rms_for_det: float = 7e-4
    uav_classify_threshold: float = 0.55
    band_ratio_threshold: float = 0.25
    max_det_channels: int = 12
    det_select_mode: str = "fixed_spread"
    det_unweighted_topk: int = 4
    det_min_pos_channels: int = 6
    det_min_topk_mean_prob: float = 0.55
    det_min_topk_mean_band: float = 0.24

    # Startup profiling
    startup_profile_step_sec: float = 0.25
    startup_min_profile_count: int = 6
    startup_rms_high_ratio: float = 8.0
    startup_rms_low_ratio: float = 0.20
    startup_require_fixed_mask: bool = True
    startup_reset_track_after_profile: bool = True
    print_startup_profile: bool = True

    # Processing cadence
    process_interval_sec: float = 0.01
    det_print_interval_sec: float = 0.5
    det_win_sec: float = 0.8
    det_step_sec: float = 0.4
    det_step_sec_when_confirmed: float = 0.4
    det_history_len: int = 6
    det_positive_need: int = 3
    det_hangover_sec: float = 2.0

    # Localization channel selection
    use_fixed_loc_channels: bool = False
    use_dynamic_loc_topk: bool = True
    max_loc_channels: int = 8
    loc_fixed_channels: list[int] | None = None
    loc_fixed_min_channels: int = 8
    loc_bad_ch_rms_ratio: float = 4.0
    min_good_channels: int = 8
    enable_channel_normalize: bool = True
    channel_norm_eps: float = 1e-6

    # Localization preprocessing
    loc_win_sec: float = 0.8
    loc_step_sec: float = 0.4
    bf_low_hz: float = 700.0
    bf_high_hz: float = 2500.0
    bf_filter_order: int = 4
    bf_proc_fs: int = 16000
    loc_resample_before_filter: bool = False

    # SRP / TDOA-CNN
    use_soft_phat: bool = True
    soft_phat_alpha: float = 0.65
    use_multi_alpha_srp: bool = True
    soft_phat_alpha_list: list[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    soft_phat_alpha_weights: list[float] | None = None
    multi_alpha_normalize_each_cc: bool = True
    multi_alpha_normalize_fused_cc: bool = True
    gcc_eps: float = 1e-12
    loc_use_pair_weight: bool = True
    loc_pair_weight_mode: str = "rms_geom"
    loc_pair_weight_eps: float = 1e-6
    srp_interpolate_lag: bool = False
    use_cnn_tdoa_srp: bool = True
    tdoa_cnn_model_path: str = r"../TDOA_Models_hhxx/tdoa_cnn.pt"
    tdoa_cnn_norm_path: str = r"../TDOA_Models_hhxx/tdoa_cnn_norm.npz"
    tdoa_max_lag: int = 48
    tdoa_cnn_batch_size: int = 128
    tdoa_cnn_pair_mode: str = "long_baseline"
    tdoa_cnn_max_pairs: int = 24
    tdoa_cnn_feature_normalization: str = "max_abs"
    tdoa_cnn_feature_clip: float = 8.0
    # Blend the learned TDOA posterior with the alpha=1 PHAT curve. The CNN
    # remains part of the beamformer while PHAT anchors domain-shifted windows.
    tdoa_cnn_phat_fusion_enable: bool = False
    tdoa_cnn_phat_fusion_weight: float = 0.90
    tdoa_cnn_phat_fusion_adaptive: bool = False
    tdoa_cnn_phat_fusion_min_weight: float = 0.80
    tdoa_cnn_phat_fusion_max_weight: float = 0.95
    tdoa_cnn_phat_confidence_low: float = 0.10
    tdoa_cnn_phat_confidence_high: float = 0.35

    # Dual-method runtime policy. Keep the learned beamformer when it is
    # credible, otherwise publish the strict SRP-PHAT result for that frame.
    dual_cnn_fallback_enable: bool = True
    dual_cnn_fallback_require_confident: bool = True
    dual_cnn_fallback_max_az_diff_deg: float = 8.0
    dual_cnn_fallback_max_el_diff_deg: float = 4.0

    # Report a separate angle-level fusion track for A/B validation. This
    # preserves both raw methods while exploiting their complementary biases.
    dual_output_fusion_enable: bool = True
    dual_output_fusion_require_confident: bool = True
    dual_output_fusion_cnn_az_weight: float = 0.0
    dual_output_fusion_cnn_el_weight: float = 0.50
    dual_output_fusion_max_az_diff_deg: float = 8.0
    dual_output_fusion_max_el_diff_deg: float = 15.0
    # Smooth source transitions after output fusion. Raw SRP and CNN tracks
    # remain untouched for comparison and diagnostics.
    dual_output_el_filter_enable: bool = True
    dual_output_el_filter_tau_sec: float = 2.0
    dual_output_el_filter_max_rate_deg_per_sec: float = 4.0
    dual_output_el_filter_reset_gap_sec: float = 8.0

    # Search grids
    az_scan_coarse_start: float = -180.0
    az_scan_coarse_end: float = 180.0
    az_scan_coarse_step: float = 10.0
    el_scan_coarse_start: float = 5.0
    el_scan_coarse_end: float = 60.0
    el_scan_coarse_step: float = 5.0
    az_refine_half_range: float = 8.0
    el_refine_half_range: float = 3.0
    az_scan_fine_step: float = 1.0
    el_scan_fine_step: float = 0.5
    global_coarse_topk: int = 2
    global_coarse_min_sep_az_deg: float = 28.0
    global_coarse_min_sep_el_deg: float = 10.0

    # Near-field search. A planar array still receives useful wavefront
    # curvature information when the target range is comparable to its aperture.
    nearfield_enable: bool = False
    nearfield_range_min_m: float = 3.0
    nearfield_range_max_m: float = 18.0
    nearfield_range_coarse_step_m: float = 3.0
    nearfield_range_refine_half_m: float = 2.0
    nearfield_range_fine_step_m: float = 0.5
    nearfield_track_half_range_m: float = 1.5
    nearfield_track_step_m: float = 0.5
    candidate_range_penalty: float = 0.0020

    # Reuse recent grid scores when a candidate grid overlaps the previous
    # window. This reduces frame-to-frame peak switching without hiding raw CSV
    # angles.
    temporal_score_fusion_enable: bool = False
    temporal_score_current_weight: float = 0.60
    temporal_score_quantize_az_deg: float = 0.5
    temporal_score_quantize_el_deg: float = 0.5
    temporal_score_quantize_range_m: float = 0.5
    temporal_score_cache_max_points: int = 30000

    # CNN-SRP published elevation stabilization. The raw CNN peak remains in
    # el_raw while el_used becomes a causal, rate-limited EMA for tracking.
    dual_cnn_output_el_filter_enable: bool = True
    dual_cnn_output_el_filter_tau_sec: float = 1.2
    dual_cnn_output_el_filter_max_rate_deg_per_sec: float = 4.0
    dual_cnn_output_el_filter_reset_gap_sec: float = 8.0

    # Tracking / accept gates
    track_enable: bool = True
    track_half_range_az: float = 6.0
    track_half_range_el: float = 2.0
    track_step_az: float = 0.5
    track_step_el: float = 0.5
    track_lost_timeout_sec: float = 1.5
    hemisphere_lock_enable: bool = True
    hemisphere_lock_half_range_az: float = 20.0
    hemisphere_lock_step_az: float = 2.0
    hemisphere_lock_force_global_after_rejects: int = 5
    candidate_az_penalty: float = 0.0050
    candidate_el_penalty: float = 0.0040
    bf_score_min: float = 0.04
    bf_peak_ratio_min: float = 1.003
    bf_peak_margin_min: float = 0.003
    track_reacquire_ratio: float = 1.003
    track_reacquire_margin: float = 0.003
    loc_accept_peak_ratio: float = 1.002
    loc_accept_peak_margin: float = 0.002
    loc_accept_score: float = 0.04
    az_jump_reject_deg: float = 20.0
    az_jump_reject_highconf_deg: float = 28.0
    el_jump_reject_deg: float = 10.0
    el_jump_reject_highconf_deg: float = 10.0
    lowconf_follow_gain_az: float = 0.15
    lowconf_follow_gain_el: float = 0.25
    az_smooth_history: int = 7
    el_smooth_history: int = 7
    reject_el_search_boundary_enable: bool = False
    reject_el_search_boundary_margin_deg: float = 0.25

    # Angle output correction
    az_flip_sign: bool = False
    az_offset_deg: float = 0.0
    el_flip_sign: bool = False
    el_offset_deg: float = 0.0
    display_unwrap_enable: bool = False

    # Runtime logging / output
    debug_locate_without_strict_det: bool = True
    locate_without_detector: bool = False
    loc_keep_after_det_sec: float = 3.0
    print_stream_stat: bool = True
    csv_save_path: str = "./save_traj_results/cnn_tdoa_srp_realtime_refactored_6_1.csv"
    csv_save_only_when_det_confirmed: bool = True
    csv_save_only_confident_loc: bool = False
    csv_append_timestamp_to_name: bool = False
    detection_csv_save_path: str = ""
    raw_audio_save_path: str = ""
    raw_audio_time_csv_path: str = ""
    raw_audio_queue_blocks: int = 128
