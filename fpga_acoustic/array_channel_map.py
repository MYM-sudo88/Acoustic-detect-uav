"""FPGA raw-channel to physical microphone mapping.

Each row is one adapter-board socket U1..U8, ordered from inner to outer mic.
U4 and U5 follow the same inner/outer pattern as the six measured spokes.
"""

SPOKE_RAW_CHANNELS = (
    (27, 26, 29, 28),  # U1
    (31, 30, 7, 6),    # U2
    (9, 8, 11, 10),    # U3
    (13, 12, 15, 14),  # U4 (inferred)
    (17, 16, 19, 18),  # U5 (inferred)
    (21, 20, 23, 22),  # U6
    (25, 24, 1, 0),    # U7
    (3, 2, 5, 4),      # U8
)

# U1's extra 31 and U2's extra 1 were duplicated in the reported lists.
PHYSICAL_TO_RAW = tuple(raw for spoke in SPOKE_RAW_CHANNELS for raw in spoke)
if sorted(PHYSICAL_TO_RAW) != list(range(32)):
    raise ValueError("Each raw channel 0..31 must occur exactly once")

_raw_to_physical = [0] * 32
for physical, raw in enumerate(PHYSICAL_TO_RAW):
    _raw_to_physical[raw] = physical
RAW_TO_PHYSICAL = tuple(_raw_to_physical)


def remap_mic_xyz(meta_channel_map, meta_mic_xyz_m):
    """Reindex dataset geometry to match the measured current raw channels."""
    if sorted(meta_channel_map) != list(range(32)) or len(meta_mic_xyz_m) != 32:
        raise ValueError("Dataset channel map and microphone positions must have 32 entries")

    positions_by_physical = [None] * 32
    for old_raw, physical in enumerate(meta_channel_map):
        positions_by_physical[physical] = meta_mic_xyz_m[old_raw]
    return [positions_by_physical[physical] for physical in RAW_TO_PHYSICAL]
