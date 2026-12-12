"""Các phương pháp tracking cho người dùng lựa chọn.

1. SORT (Kalman filter): dự đoán vị trí mỗi người ở frame sau bằng bộ lọc Kalman,
   rồi ghép với khung phát hiện mới theo độ chồng lấn (IoU).
2. ByteTrack: giống SORT nhưng ghép hai lượt. Lượt 1 dùng khung điểm cao, lượt 2 dùng
   cả khung điểm thấp (người bị che một phần) để không mất dấu.

Cả hai nhận đầu vào: boxes (N, 4) dạng [x1, y1, x2, y2] pixel, scores (N,)
và trả ra danh sách track theo interface.md: {"track_id", "bbox", "score", "state"}.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# =====================================================================
# Bộ lọc Kalman cho một khung
# =====================================================================
class KalmanBox:
    """Theo dõi một khung bằng bộ lọc Kalman, mô hình vận tốc không đổi.

    Trạng thái x = [cx, cy, w, h, vx, vy, vw, vh]  (tâm, kích thước và tốc độ thay đổi)
    Phép đo  z = [cx, cy, w, h]                    (lấy từ khung detector)
    """

    def __init__(self, box):
        dt = 1.0
        # F: ma trận chuyển trạng thái, "vị trí mới = vị trí cũ + vận tốc"
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = dt
        # H: ma trận đo, chỉ đo được 4 giá trị đầu (không đo trực tiếp vận tốc)
        self.H = np.eye(4, 8)
        # Q: nhiễu của chuyển động; R: nhiễu của phép đo (detector không chính xác tuyệt đối)
        self.Q = np.diag([1, 1, 1, 1, 0.5, 0.5, 0.1, 0.1]).astype(float)
        self.R = np.diag([4, 4, 9, 9]).astype(float)
        # P: độ không chắc chắn của trạng thái; vận tốc ban đầu chưa biết nên đặt lớn
        self.P = np.diag([10, 10, 10, 10, 1000, 1000, 1000, 1000]).astype(float)
        self.x = np.zeros(8)
        self.x[:4] = box_to_z(box)

    def predict(self):
        """Bước dự đoán: đoán vị trí ở frame tiếp theo."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)     # rộng, cao không được âm
        return z_to_box(self.x[:4])

    def update(self, box):
        """Bước cập nhật: sửa dự đoán bằng phép đo thật từ detector."""
        z = box_to_z(box)
        y = z - self.H @ self.x                         # sai lệch giữa đo và dự đoán
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)        # K: hệ số Kalman, tin đo hay tin dự đoán
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        return z_to_box(self.x[:4])


def box_to_z(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def z_to_box(z):
    cx, cy, w, h = z
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou_matrix(a, b):
    """IoU giữa từng khung trong a (M, 4) và từng khung trong b (N, 4) -> ma trận (M, N)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def match(track_boxes, det_boxes, iou_thresh):
    """Ghép track với detection bằng thuật toán Hungarian (tổng IoU lớn nhất).
    Trả về (các cặp (i_track, j_det), track chưa ghép, det chưa ghép)."""
    if len(track_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(track_boxes))), list(range(len(det_boxes)))
    iou = iou_matrix(track_boxes, det_boxes)
    rows, cols = linear_sum_assignment(-iou)            # dấu trừ: tìm IoU lớn nhất
    pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= iou_thresh]
    matched_t = {r for r, _ in pairs}
    matched_d = {c for _, c in pairs}
    return (pairs,
            [i for i in range(len(track_boxes)) if i not in matched_t],
            [j for j in range(len(det_boxes)) if j not in matched_d])


class _Track:
    def __init__(self, track_id, box, score):
        self.id = track_id
        self.kf = KalmanBox(box)
        self.score = float(score)
        self.missed = 0           # số frame liên tiếp không ghép được
        self.is_new = True


# =====================================================================
# 1. SORT: Kalman filter + ghép IoU
# =====================================================================
class SortTracker:
    name = "Kalman filter (SORT)"

    def __init__(self, det_thresh=0.3, iou_thresh=0.3, max_missed=30, show_lost=False):
        self.det_thresh = det_thresh      # bỏ khung có điểm thấp hơn ngưỡng
        self.iou_thresh = iou_thresh      # IoU tối thiểu để coi là cùng một người
        self.max_missed = max_missed      # mất quá số frame này thì kết thúc track
        self.show_lost = show_lost
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1

    def _new_track(self, box, score):
        t = _Track(self.next_id, box, score)
        self.next_id += 1
        self.tracks.append(t)

    def _outputs(self):
        out = []
        for t in self.tracks:
            if t.missed == 0:
                out.append(track_dict(t, "new" if t.is_new else "tracked"))
                t.is_new = False
            elif self.show_lost:
                out.append(track_dict(t, "lost"))
        return out

    def update(self, boxes, scores, frame_idx):
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
        keep = scores >= self.det_thresh
        boxes, scores = boxes[keep], scores[keep]

        predicted = [t.kf.predict() for t in self.tracks]          # 1. dự đoán
        pairs, lost_t, new_d = match(predicted, boxes, self.iou_thresh)   # 2. ghép
        for ti, di in pairs:                                       # 3. cập nhật
            self.tracks[ti].kf.update(boxes[di])
            self.tracks[ti].score = scores[di]
            self.tracks[ti].missed = 0
        for ti in lost_t:
            self.tracks[ti].missed += 1
        for di in new_d:                                           # 4. người mới
            self._new_track(boxes[di], scores[di])
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]  # 5. xoá track cũ
        return self._outputs()


# =====================================================================
# 2. ByteTrack: Kalman filter + ghép hai lượt (điểm cao rồi điểm thấp)
# =====================================================================
class ByteTracker(SortTracker):
    name = "ByteTrack"

    def __init__(self, high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6,
                 iou_thresh=0.3, max_missed=30, show_lost=False):
        super().__init__(det_thresh=low_thresh, iou_thresh=iou_thresh,
                         max_missed=max_missed, show_lost=show_lost)
        self.high_thresh = high_thresh            # khung "chắc chắn"
        self.low_thresh = low_thresh              # khung "mờ", chỉ dùng để giữ track cũ
        self.new_track_thresh = new_track_thresh  # điểm tối thiểu để tạo ID mới

    def update(self, boxes, scores, frame_idx):
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
        high = scores >= self.high_thresh
        low = (scores >= self.low_thresh) & ~high
        hb, hs, lb, ls = boxes[high], scores[high], boxes[low], scores[low]

        predicted = [t.kf.predict() for t in self.tracks]

        # Lượt 1: ghép mọi track với khung điểm cao
        pairs1, rest_t, new_d = match(predicted, hb, self.iou_thresh)
        for ti, di in pairs1:
            self.tracks[ti].kf.update(hb[di])
            self.tracks[ti].score, self.tracks[ti].missed = hs[di], 0

        # Lượt 2: track còn lại ghép với khung điểm thấp (người bị che một phần)
        rest_boxes = [predicted[i] for i in rest_t]
        pairs2, still_lost, _ = match(rest_boxes, lb, max(self.iou_thresh, 0.5))
        for k, di in pairs2:
            t = self.tracks[rest_t[k]]
            t.kf.update(lb[di])
            t.score, t.missed = ls[di], 0
        for k in still_lost:
            self.tracks[rest_t[k]].missed += 1

        # Khung điểm cao không ghép được và đủ điểm thì tạo ID mới
        for di in new_d:
            if hs[di] >= self.new_track_thresh:
                self._new_track(hb[di], hs[di])
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self._outputs()


def track_dict(t, state):
    return {"track_id": t.id, "bbox": [float(v) for v in t.kf.box()],
            "score": float(t.score), "state": state}


TRACKERS = {
    "sort": "Kalman filter (SORT)",
    "bytetrack": "ByteTrack (Kalman + ghép hai lượt)",
    "motip": "MOTIP ID Decoder (đang phát triển)",
}