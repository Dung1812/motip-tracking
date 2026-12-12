"""Cấu hình hệ thống do admin chỉnh, người dùng thường không nhìn thấy.

Người dùng tự chọn detector và phương pháp tracking ở trang xử lý video;
admin chỉnh các thông số chi tiết của từng khâu ở đây.
"""

import json
import os

SETTINGS_FILE = "settings.json"

DEFAULTS = {
    # ---- Detector ----
    "det_weights": "",             # để trống: tự dùng file mặc định (vd yolo26n.pt); hoặc file đã huấn luyện thêm
    "imgsz": 640,                  # kích thước ảnh đưa vào mô hình; nhỏ hơn thì nhanh hơn trên CPU
    "device": "cpu",               # "cpu" hoặc "cuda" (GPU NVIDIA)

    # ---- Tracking ----
    "det_thresh": 0.5,             # SORT: bỏ khung có điểm thấp hơn
    "track_high_thresh": 0.5,      # ByteTrack: khung "chắc chắn", dùng ở lượt ghép 1
    "track_low_thresh": 0.1,       # ByteTrack: khung "mờ" thấp nhất, dùng ở lượt ghép 2
    "newborn_thresh": 0.6,         # ByteTrack: điểm tối thiểu để tạo ID mới
    "match_iou": 0.3,              # IoU tối thiểu để coi là cùng một người
    "miss_tolerance": 30,          # số frame giữ một track bị mất trước khi kết thúc
    "show_lost": False,            # vẽ cả track đang tạm mất (màu xám)
    "id_checkpoint": "",           # checkpoint ID Decoder MOTIP (TV3), dùng sau
    "id_thresh": 0.20,             # MOTIP: xác suất tối thiểu để gán vào một ID cũ

    # ---- Hệ thống ----
    "num_objects": 3,              # số đối tượng của detector giả lập
    "allow_register": True,        # cho phép người dùng tự đăng ký
}


def load_settings(path=SETTINGS_FILE):
    """Đọc cấu hình; thiếu mục nào thì lấy giá trị mặc định."""
    settings = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        settings.update({k: v for k, v in saved.items() if k in DEFAULTS})
    return settings


def save_settings(settings, path=SETTINGS_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)