"""Ghép detector và tracker thành Pipeline theo interface.md (reset / process / finish)."""

from detectors import make_detector
from trackers import ByteTracker, SortTracker


class Pipeline:
    def __init__(self, detector, tracker):
        self.detector = detector
        self.tracker = tracker

    def reset(self):
        self.detector.reset()
        self.tracker.reset()

    def process(self, frame, frame_idx):
        boxes, scores = self.detector.detect(frame)          # khâu 1: phát hiện
        return self.tracker.update(boxes, scores, frame_idx)  # khâu 2: gán và giữ ID

    def finish(self):
        return []


def make_tracker(name, s):
    if name == "sort":
        return SortTracker(det_thresh=s["det_thresh"], iou_thresh=s["match_iou"],
                           max_missed=s["miss_tolerance"], show_lost=s["show_lost"])
    if name == "bytetrack":
        return ByteTracker(high_thresh=s["track_high_thresh"], low_thresh=s["track_low_thresh"],
                           new_track_thresh=s["newborn_thresh"], iou_thresh=s["match_iou"],
                           max_missed=s["miss_tolerance"], show_lost=s["show_lost"])
    if name == "motip":
        raise RuntimeError("MOTIP ID Decoder (TV3) chưa được tích hợp. "
                           "Hãy chọn Kalman filter (SORT) hoặc ByteTrack.")
    raise ValueError(f"Không có phương pháp tracking '{name}'")


def build_pipeline(detector_name, tracker_name, settings):
    tracker = make_tracker(tracker_name, settings)      # kiểm tra tracker trước, đỡ tải mô hình thừa
    return Pipeline(make_detector(detector_name, settings), tracker)