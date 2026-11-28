"""Values fixed by PREREG.md. Section numbers refer to PREREG.

Anything here is part of the pre-registration; do not tune it.
"""
from __future__ import annotations

# 5.1 scene layout
NUM_STEPS = 91            # t = 0..90, 10 Hz
CURRENT_T = 10            # t=10: P1 prediction time, scene-frame origin (4.3)
DT = 0.1                  # seconds per step

# 4.3 slots
MAX_SLOTS_CAP = 300

# 4.4 map
SEG_POINTS = 20           # points per map segment
MAX_MAP_TOKENS = 512
NUM_SIGNAL_STATES = 9     # TrafficSignalLaneState.State 0..8
NO_SIGNAL = 9             # extra embedding id for "segment not controlled by a signal at t"

# 4.2 model
NUM_MODES = 6
FUTURE_STEPS = 80         # 8 s
N_LAYERS = 6
D_MODEL = 256
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2

# 5.2 training occlusion
TRAIN_OCC_P = 0.5
TRAIN_OCC_MIN_LEN = 5     # 0.5 s
TRAIN_OCC_MAX_LEN = 50    # 5 s
TRAIN_OCC_MIN_START = CURRENT_T + 1   # "t=10 이후에 시작"
TRAIN_OCC_MIN_OBS_BEFORE = 10

# 6 trajectory-loss start times
TRAJ_TRAIN_T0 = 10
TRAJ_TRAIN_T1 = 40        # inclusive

# 5.3 evaluation
P1_T = CURRENT_T
P2_T = 40
P2_FUTURE_STEPS = 50      # 5 s (t=41..90)
P2_GAP_STEPS = (5, 10, 15, 20)   # G in {0.5, 1.0, 1.5, 2.0} s
P2_SEED = 0               # fixed seed for the P2 gap assignment (combined with scenario_id)

# 6 losses (λ changed from 1/5/1 to 1/1/1 and EWTA replaced by k=1, PREREG 13)
LAMBDA_GT = 1.0
LAMBDA_TRAJ = 1.0
LAMBDA_MODE = 1.0
WTA_K = 1                 # modes updated by L_traj (hard winner-takes-all)

# 6 optimisation
WEIGHT_DECAY = 0.01
GRAD_CLIP_MULTIPLE = 5.0  # clip = 5 x max over models of the median pre-clip norm (PREREG 13, set in PLAN 3)
BATCH_SIZE = 4
WARMUP_STEPS = 1000

# Object types (Track.ObjectType)
TYPE_UNSET, TYPE_VEHICLE, TYPE_PEDESTRIAN, TYPE_CYCLIST, TYPE_OTHER = range(5)
NUM_AGENT_CLASSES = 5

# 4.4 map element kinds (7) and their sub-types.
MAP_LANE, MAP_ROAD_LINE, MAP_ROAD_EDGE, MAP_CROSSWALK, MAP_SPEED_BUMP, MAP_DRIVEWAY, MAP_STOP_SIGN = range(7)
NUM_MAP_KINDS = 7
# Sub-type vocabulary: per-kind enum values are offset into one table.
#   lane: LaneCenter.LaneType 0..3, road line: RoadLine.RoadLineType 0..8,
#   road edge: RoadEdge.RoadEdgeType 0..2, the other four kinds have no sub-type.
SUBTYPE_OFFSET = {MAP_LANE: 0, MAP_ROAD_LINE: 4, MAP_ROAD_EDGE: 13}
SUBTYPE_SIZE = {MAP_LANE: 4, MAP_ROAD_LINE: 9, MAP_ROAD_EDGE: 3}
SUBTYPE_NONE = 16
NUM_MAP_SUBTYPES = 17
