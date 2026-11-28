"""Scenario protobuf -> plain numpy (world frame, no processing)."""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import constants as C
from . import womd_pb

# ObjectState columns in RawScenario.states
X, Y, Z, LENGTH, WIDTH, HEIGHT, HEADING, VX, VY = range(9)


@dataclasses.dataclass
class MapElement:
    kind: int              # C.MAP_*
    subtype: int           # index into the shared sub-type table (C.SUBTYPE_*)
    feature_id: int
    points: np.ndarray     # [n, 2] float64, world frame
    closed: bool           # polygon (crosswalk / speed bump / driveway)


@dataclasses.dataclass
class RawScenario:
    scenario_id: str
    track_id: np.ndarray          # [A] int64
    object_type: np.ndarray       # [A] int64
    states: np.ndarray            # [A, T, 9] float64 (X..VY columns above)
    valid: np.ndarray             # [A, T] bool
    sdc_index: int
    tracks_to_predict: np.ndarray  # [P] int64 track indices
    map_elements: list[MapElement]
    signal_lane_ids: list[np.ndarray]  # len T, [k] int64 lane feature ids
    signal_states: list[np.ndarray]    # len T, [k] int64 (0..8)

    @property
    def num_agents(self) -> int:
        return len(self.track_id)

    def copy(self) -> "RawScenario":
        return dataclasses.replace(
            self, states=self.states.copy(), valid=self.valid.copy(),
            map_elements=[dataclasses.replace(m, points=m.points.copy()) for m in self.map_elements],
            signal_lane_ids=[a.copy() for a in self.signal_lane_ids],
            signal_states=[a.copy() for a in self.signal_states])


def _subtype(kind: int, value: int) -> int:
    if kind not in C.SUBTYPE_OFFSET:
        return C.SUBTYPE_NONE
    value = int(value)
    if not 0 <= value < C.SUBTYPE_SIZE[kind]:
        value = 0  # unknown enum value -> the kind's "unknown/undefined" entry
    return C.SUBTYPE_OFFSET[kind] + value


def _points(pts) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), np.float64)
    return np.array([(p.x, p.y) for p in pts], np.float64)


def _map_elements(features) -> list[MapElement]:
    out = []
    for mf in features:
        fid = int(mf.id)
        if mf.HasField("lane"):
            out.append(MapElement(C.MAP_LANE, _subtype(C.MAP_LANE, mf.lane.type), fid,
                                  _points(mf.lane.polyline), False))
        elif mf.HasField("road_line"):
            out.append(MapElement(C.MAP_ROAD_LINE, _subtype(C.MAP_ROAD_LINE, mf.road_line.type), fid,
                                  _points(mf.road_line.polyline), False))
        elif mf.HasField("road_edge"):
            out.append(MapElement(C.MAP_ROAD_EDGE, _subtype(C.MAP_ROAD_EDGE, mf.road_edge.type), fid,
                                  _points(mf.road_edge.polyline), False))
        elif mf.HasField("crosswalk"):
            out.append(MapElement(C.MAP_CROSSWALK, C.SUBTYPE_NONE, fid,
                                  _points(mf.crosswalk.polygon), True))
        elif mf.HasField("speed_bump"):
            out.append(MapElement(C.MAP_SPEED_BUMP, C.SUBTYPE_NONE, fid,
                                  _points(mf.speed_bump.polygon), True))
        elif mf.HasField("driveway"):
            out.append(MapElement(C.MAP_DRIVEWAY, C.SUBTYPE_NONE, fid,
                                  _points(mf.driveway.polygon), True))
        elif mf.HasField("stop_sign"):
            if mf.stop_sign.HasField("position"):
                p = mf.stop_sign.position
                out.append(MapElement(C.MAP_STOP_SIGN, C.SUBTYPE_NONE, fid,
                                      np.array([[p.x, p.y]], np.float64), False))
    return [m for m in out if len(m.points) > 0]


def parse_scenario(data: bytes) -> RawScenario:
    sc = womd_pb.Scenario()
    sc.ParseFromString(data)
    T = len(sc.timestamps_seconds)
    if T != C.NUM_STEPS:
        raise ValueError(f"scenario {sc.scenario_id}: {T} steps, expected {C.NUM_STEPS}")
    if sc.current_time_index != C.CURRENT_T:
        raise ValueError(f"scenario {sc.scenario_id}: current_time_index {sc.current_time_index}")

    A = len(sc.tracks)
    states = np.zeros((A, T, 9), np.float64)
    valid = np.zeros((A, T), bool)
    track_id = np.zeros(A, np.int64)
    object_type = np.zeros(A, np.int64)
    for i, tr in enumerate(sc.tracks):
        track_id[i] = tr.id
        object_type[i] = tr.object_type
        if len(tr.states) != T:
            raise ValueError(f"scenario {sc.scenario_id}: track {tr.id} has {len(tr.states)} states")
        states[i] = [(s.center_x, s.center_y, s.center_z, s.length, s.width, s.height,
                      s.heading, s.velocity_x, s.velocity_y) for s in tr.states]
        valid[i] = [s.valid for s in tr.states]
    states[~valid] = 0.0

    lane_ids, sig_states = [], []
    dms = list(sc.dynamic_map_states)
    for t in range(T):
        if t < len(dms):
            ls = dms[t].lane_states
            lane_ids.append(np.array([s.lane for s in ls], np.int64))
            sig_states.append(np.array([s.state for s in ls], np.int64))
        else:
            lane_ids.append(np.zeros(0, np.int64))
            sig_states.append(np.zeros(0, np.int64))

    return RawScenario(
        scenario_id=sc.scenario_id,
        track_id=track_id,
        object_type=object_type,
        states=states,
        valid=valid,
        sdc_index=int(sc.sdc_track_index),
        tracks_to_predict=np.array([r.track_index for r in sc.tracks_to_predict], np.int64),
        map_elements=_map_elements(sc.map_features),
        signal_lane_ids=lane_ids,
        signal_states=sig_states,
    )
