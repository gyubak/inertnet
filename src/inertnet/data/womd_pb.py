"""WOMD v1.3.1 Scenario protobuf classes, built without TensorFlow or protoc.

The message layouts below are a subset of the official
``waymo_open_dataset/protos/scenario.proto`` and ``map.proto`` (field numbers
copied verbatim). Fields we do not use (lane neighbours, boundaries, lidar,
camera tokens, ...) are left out; the protobuf runtime skips them as unknown
fields. Enums are declared as int32, which is wire-compatible.
"""
from __future__ import annotations

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

_F = descriptor_pb2.FieldDescriptorProto
_OPT, _REP = _F.LABEL_OPTIONAL, _F.LABEL_REPEATED
_DOUBLE, _FLOAT, _INT64, _INT32, _BOOL, _STRING, _MSG = (
    _F.TYPE_DOUBLE, _F.TYPE_FLOAT, _F.TYPE_INT64, _F.TYPE_INT32, _F.TYPE_BOOL,
    _F.TYPE_STRING, _F.TYPE_MESSAGE,
)

_PKG = "inertnet.womd"

# name -> [(field name, number, label, type, message type name or None)]
_MESSAGES: dict[str, list[tuple]] = {
    "MapPoint": [("x", 1, _OPT, _DOUBLE, None), ("y", 2, _OPT, _DOUBLE, None),
                 ("z", 3, _OPT, _DOUBLE, None)],
    "TrafficSignalLaneState": [("lane", 1, _OPT, _INT64, None), ("state", 2, _OPT, _INT32, None),
                               ("stop_point", 3, _OPT, _MSG, "MapPoint")],
    "LaneCenter": [("speed_limit_mph", 1, _OPT, _DOUBLE, None), ("type", 2, _OPT, _INT32, None),
                   ("interpolating", 3, _OPT, _BOOL, None),
                   ("polyline", 8, _REP, _MSG, "MapPoint")],
    "RoadLine": [("type", 1, _OPT, _INT32, None), ("polyline", 2, _REP, _MSG, "MapPoint")],
    "RoadEdge": [("type", 1, _OPT, _INT32, None), ("polyline", 2, _REP, _MSG, "MapPoint")],
    "StopSign": [("lane", 1, _REP, _INT64, None), ("position", 2, _OPT, _MSG, "MapPoint")],
    "Crosswalk": [("polygon", 1, _REP, _MSG, "MapPoint")],
    "SpeedBump": [("polygon", 1, _REP, _MSG, "MapPoint")],
    "Driveway": [("polygon", 1, _REP, _MSG, "MapPoint")],
    "MapFeature": [("id", 1, _OPT, _INT64, None),
                   ("lane", 3, _OPT, _MSG, "LaneCenter"),
                   ("road_line", 4, _OPT, _MSG, "RoadLine"),
                   ("road_edge", 5, _OPT, _MSG, "RoadEdge"),
                   ("stop_sign", 7, _OPT, _MSG, "StopSign"),
                   ("crosswalk", 8, _OPT, _MSG, "Crosswalk"),
                   ("speed_bump", 9, _OPT, _MSG, "SpeedBump"),
                   ("driveway", 10, _OPT, _MSG, "Driveway")],
    "ObjectState": [("center_x", 2, _OPT, _DOUBLE, None), ("center_y", 3, _OPT, _DOUBLE, None),
                    ("center_z", 4, _OPT, _DOUBLE, None), ("length", 5, _OPT, _FLOAT, None),
                    ("width", 6, _OPT, _FLOAT, None), ("height", 7, _OPT, _FLOAT, None),
                    ("heading", 8, _OPT, _FLOAT, None), ("velocity_x", 9, _OPT, _FLOAT, None),
                    ("velocity_y", 10, _OPT, _FLOAT, None), ("valid", 11, _OPT, _BOOL, None)],
    "Track": [("id", 1, _OPT, _INT32, None), ("object_type", 2, _OPT, _INT32, None),
              ("states", 3, _REP, _MSG, "ObjectState")],
    "DynamicMapState": [("lane_states", 1, _REP, _MSG, "TrafficSignalLaneState")],
    "RequiredPrediction": [("track_index", 1, _OPT, _INT32, None),
                           ("difficulty", 2, _OPT, _INT32, None)],
    "Scenario": [("scenario_id", 5, _OPT, _STRING, None),
                 ("timestamps_seconds", 1, _REP, _DOUBLE, None),
                 ("current_time_index", 10, _OPT, _INT32, None),
                 ("tracks", 2, _REP, _MSG, "Track"),
                 ("dynamic_map_states", 7, _REP, _MSG, "DynamicMapState"),
                 ("map_features", 8, _REP, _MSG, "MapFeature"),
                 ("sdc_track_index", 6, _OPT, _INT32, None),
                 ("objects_of_interest", 4, _REP, _INT32, None),
                 ("tracks_to_predict", 11, _REP, _MSG, "RequiredPrediction")],
}


def _build():
    fdp = descriptor_pb2.FileDescriptorProto(
        name="inertnet_womd.proto", package=_PKG, syntax="proto2")
    for name, fields in _MESSAGES.items():
        m = fdp.message_type.add(name=name)
        for fname, num, label, ftype, tname in fields:
            f = m.field.add(name=fname, number=num, label=label, type=ftype)
            if tname is not None:
                f.type_name = f".{_PKG}.{tname}"
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return {name: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{_PKG}.{name}"))
            for name in _MESSAGES}


_CLASSES = _build()
Scenario = _CLASSES["Scenario"]
