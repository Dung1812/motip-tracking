"""Các detector cho người dùng lựa chọn.

Mọi detector có cùng hàm detect(frame) -> (boxes (N, 4) [x1, y1, x2, y2] pixel, scores (N,)),
nên đổi detector không phải sửa phần tracking.
"""

import numpy as np

DETECTORS = {
    "mock": "Giả lập (không cần mô hình, để thử)",
    "yolo26n": "YOLO26n (nhanh nhất, hợp CPU)",
    "yolo26s": "YOLO26s (chính xác hơn, chậm hơn)",
    "yolo11n": "YOLO11n (thế hệ trước, để so sánh)",
    "rtdetr-l": "RT-DETR-L (họ DETR, chậm trên CPU)",
}


class MockDetector:
    """Detector giả: tạo khung quanh các vật thể chạy ngang màn hình, cố ý thêm "lỗi"
    giống detector thật để thấy khác biệt giữa các phương pháp tracking:
    - khung bị rung nhẹ, đôi khi bỏ sót (miss),
    - đôi khi điểm thấp (người bị che một phần),
    - vật thể 2 bị che hẳn từ frame 30 đến 44, vật thể mới xuất hiện từ frame 60.
    """

    def __init__(self, num_objects=3, seed=0):
        self.num_objects = num_objects
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.frame_idx = 0

    def detect(self, frame):
        self.frame_idx += 1
        f = self.frame_idx
        h, w = frame.shape[:2]
        bw, bh = w // 8, h // 4
        boxes, scores = [], []
        objects = []
        span = w - bw
        for i in range(self.num_objects):
            pos = (f * (3 + 2 * i) + i * w // 3) % (2 * span)
            x1 = pos if pos < span else 2 * span - pos      # chạy tới mép thì quay lại
            y1 = (i + 1) * h // (self.num_objects + 2)
            objects.append((i, x1, y1))
        if f >= 60:
            objects.append((99, w * 0.7, h * 0.1))
        for i, x1, y1 in objects:
            if i == 1 and 30 <= f <= 44:
                continue                                   # bị che hoàn toàn
            r = self.rng.random()
            if r < 0.05:
                continue                                   # detector bỏ sót
            score = self.rng.uniform(0.15, 0.45) if r < 0.20 else self.rng.uniform(0.7, 0.95)
            jitter = self.rng.normal(0, 2, 4)
            boxes.append([x1 + jitter[0], y1 + jitter[1], x1 + bw + jitter[2], y1 + bh + jitter[3]])
            scores.append(score)
        return np.array(boxes, float).reshape(-1, 4), np.array(scores, float)


class UltralyticsDetector:
    """YOLO26, YOLO11, RT-DETR qua thư viện ultralytics (pip install ultralytics).
    Lần đầu dùng, file trọng số (vd yolo26n.pt) được tự tải về, cần có mạng."""

    def __init__(self, weights, conf=0.1, imgsz=640, device="cpu"):
        try:
            from ultralytics import RTDETR, YOLO
        except ImportError:
            raise RuntimeError("Chưa cài thư viện ultralytics. Chạy: pip install ultralytics")
        self.model = RTDETR(weights) if "rtdetr" in weights else YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def reset(self):
        pass

    def detect(self, frame):
        result = self.model.predict(frame, conf=self.conf, classes=[0],   # lớp 0 = người
                                    imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return boxes, scores


def make_detector(name, settings):
    if name == "mock":
        return MockDetector(num_objects=settings["num_objects"])
    weights = settings["det_weights"].strip() or f"{name}.pt"   # admin có thể chỉ định file riêng
    return UltralyticsDetector(weights, conf=settings["track_low_thresh"],
                               imgsz=settings["imgsz"], device=settings["device"])