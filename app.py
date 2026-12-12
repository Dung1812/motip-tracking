"""Giao diện MOTIP Tracking bằng Streamlit, có đăng nhập hai vai trò.

Chạy: streamlit run app.py
- Người dùng (user): tải video, chọn detector và phương pháp tracking, xem và tải kết quả.
- Quản trị (admin): thêm trang Quản trị để chỉnh cấu hình và quản lý tài khoản.
Tạo admin đầu tiên: python tao_tai_khoan.py admin --role admin
"""

import os
import tempfile
import time

import cv2
import streamlit as st

from app_settings import load_settings, save_settings
from auth import ROLES, add_user, delete_user, load_users, register_user, verify_login
from detectors import DETECTORS
from pipeline import build_pipeline
from trackers import TRACKERS
from video_export import VideoExporter, output_paths

st.set_page_config(page_title="MOTIP Tracking", page_icon="🎯", layout="wide")


# =====================================================================
# Trang đăng nhập
# =====================================================================
def login_page():
    st.title("MOTIP Tracking")
    st.caption("Hệ thống theo dõi đa đối tượng trong video")

    if not load_users():
        st.warning("Hệ thống chưa có tài khoản nào. Người quản trị cần chạy lệnh:\n\n"
                   "`python tao_tai_khoan.py admin --role admin`")
        return

    if load_settings()["allow_register"]:
        tab_login, tab_register = st.tabs(["Đăng nhập", "Đăng ký"])
    else:
        tab_login, tab_register = st.container(), None

    with tab_login:
        with st.form("login"):
            username = st.text_input("Tên đăng nhập")
            password = st.text_input("Mật khẩu", type="password")
            submitted = st.form_submit_button("Đăng nhập", type="primary")
        if submitted:
            role = verify_login(username, password)
            if role is None:
                st.error("Sai tên đăng nhập hoặc mật khẩu.")
            else:
                st.session_state["user"] = {"username": username.strip(), "role": role}
                st.rerun()                   # chạy lại trang để vào giao diện chính

    if tab_register is not None:
        with tab_register:
            with st.form("register", clear_on_submit=True):
                new_name = st.text_input("Chọn tên đăng nhập",
                                         help="3-30 ký tự: chữ không dấu, số, dấu _ . -")
                new_pass = st.text_input("Mật khẩu (ít nhất 6 ký tự)", type="password")
                new_pass2 = st.text_input("Nhập lại mật khẩu", type="password")
                registered = st.form_submit_button("Tạo tài khoản", type="primary")
            if registered:
                try:
                    register_user(new_name, new_pass, new_pass2)
                    st.success(f"Đã tạo tài khoản '{new_name.strip()}'. "
                               "Chuyển sang tab Đăng nhập để vào hệ thống.")
                except ValueError as e:
                    st.error(str(e))


# =====================================================================
# Trang xử lý video (cả user và admin đều thấy)
# =====================================================================
TRACKER_HELP = {
    "sort": "Dự đoán vị trí tiếp theo của mỗi người bằng bộ lọc Kalman, rồi ghép với khung mới "
            "theo độ chồng lấn. Chỉ dùng khung có điểm cao.",
    "bytetrack": "Giống Kalman filter nhưng ghép hai lượt: lượt 2 dùng cả khung điểm thấp "
                 "(người bị che một phần), nên ít mất dấu hơn.",
    "motip": "Dự đoán ID bằng mô hình học sâu của MOTIP. Đang phát triển.",
}


def process_page(settings):
    st.header("Theo dõi đối tượng trong video")

    c1, c2 = st.columns(2)
    detector_name = c1.selectbox("Detector (phát hiện người)", list(DETECTORS),
                                 format_func=DETECTORS.get, index=1)
    tracker_name = c2.selectbox("Phương pháp tracking (gán và giữ ID)", list(TRACKERS),
                                format_func=TRACKERS.get, index=1)
    c2.caption(TRACKER_HELP[tracker_name])
    show_trajectory = st.checkbox("Vẽ quỹ đạo di chuyển của từng ID", value=True)

    uploaded = st.file_uploader("Tải video lên (trên điện thoại có thể quay mới bằng camera)",
                                type=["mp4", "avi", "mov"])

    if uploaded is not None:
        tmp_dir = tempfile.mkdtemp()
        input_path = os.path.join(tmp_dir, uploaded.name)
        with open(input_path, "wb") as f:
            f.write(uploaded.getbuffer())

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("Không đọc được video. Hãy thử một file khác.")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        m1, m2, m3 = st.columns(3)
        m1.metric("Kích thước", f"{width}x{height}")
        m2.metric("FPS", f"{fps:.0f}")
        m3.metric("Số frame", total)

        if st.button("Chạy tracking", type="primary"):
            video = {"path": input_path, "name": uploaded.name, "dir": tmp_dir,
                     "fps": fps, "width": width, "height": height, "total": total}
            run_tracking(video, detector_name, tracker_name, show_trajectory, settings)

    show_result()
    show_history()


def run_tracking(video, detector_name, tracker_name, show_trajectory, settings):
    out_video, out_txt = output_paths(video["name"], video["dir"])
    try:
        with st.spinner("Đang chuẩn bị mô hình..."):
            pipeline = build_pipeline(detector_name, tracker_name, settings)
    except Exception as e:
        st.error(f"Không khởi tạo được mô hình: {e}")
        return

    pipeline.reset()
    exporter = VideoExporter(out_video, out_txt, video["fps"], video["width"], video["height"],
                             show_trajectory=show_trajectory)
    total = video["total"]
    progress = st.progress(0, text="Đang xử lý...")
    preview = st.empty()
    count_box = st.empty()

    cap = cv2.VideoCapture(video["path"])
    frame_idx = 0
    all_ids, max_count, new_count = set(), 0, 0      # thống kê tracking
    start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            tracks = pipeline.process(frame, frame_idx)
            drawn = exporter.write(frame_idx, frame, tracks)

            active = [t for t in tracks if t["state"] in ("new", "tracked")]
            all_ids.update(t["track_id"] for t in active)
            max_count = max(max_count, len(active))
            new_count += sum(1 for t in active if t["state"] == "new")

            if total > 0:
                progress.progress(min(frame_idx / total, 1.0), text=f"Frame {frame_idx}/{total}")
            if frame_idx % 5 == 0:
                preview.image(drawn, channels="BGR", caption=f"Frame {frame_idx}")
                count_box.write(f"Đang theo dõi **{len(active)}** đối tượng ở frame này")
        pipeline.finish()
    except Exception as e:
        st.error(f"Lỗi khi xử lý ở frame {frame_idx}: {e}")
        return
    finally:
        cap.release()
        exporter.close()

    elapsed = time.time() - start
    progress.progress(1.0, text="Xong")
    result = {"video": out_video, "txt": out_txt, "frames": frame_idx, "codec": exporter.codec,
              "unique_ids": len(all_ids), "max_count": max_count, "new_count": new_count,
              "detector": DETECTORS[detector_name], "tracker": TRACKERS[tracker_name],
              "speed": frame_idx / elapsed if elapsed > 0 else 0.0, "file": video["name"]}
    st.session_state["result"] = result
    st.session_state.setdefault("history", []).append(result)


def show_result():
    result = st.session_state.get("result")
    if not result:
        return
    st.subheader("Kết quả tracking")
    st.success(f"Đã xử lý {result['frames']} frame bằng {result['detector']} + {result['tracker']}.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng số ID khác nhau", result["unique_ids"],
              help="Số đối tượng riêng biệt hệ thống đã theo dõi trong cả video")
    m2.metric("Nhiều nhất trong 1 frame", result["max_count"])
    m3.metric("Số lần tạo ID mới", result["new_count"],
              help="Lớn hơn số người thật trong video nghĩa là có người bị gán lại ID mới")
    m4.metric("Tốc độ xử lý", f"{result['speed']:.1f} frame/giây")
    if result["codec"] == "avc1":
        st.video(result["video"])
    else:
        st.info("Trình duyệt không phát trực tiếp được video này. Hãy tải về để xem.")
    with open(result["video"], "rb") as f:
        st.download_button("Tải video kết quả", f, file_name=os.path.basename(result["video"]),
                           mime="video/mp4")
    with open(result["txt"], "rb") as f:
        st.download_button("Tải file tracking (MOT)", f, file_name=os.path.basename(result["txt"]),
                           mime="text/plain")


def show_history():
    """Bảng so sánh các lần chạy trong phiên đăng nhập này (đổi detector/tracker rồi chạy lại)."""
    history = st.session_state.get("history", [])
    if len(history) < 2:
        return
    st.subheader("So sánh các lần chạy")
    st.table([{"Video": h["file"], "Detector": h["detector"], "Tracking": h["tracker"],
               "Tổng số ID": h["unique_ids"], "Số lần tạo ID mới": h["new_count"],
               "Tốc độ (frame/giây)": round(h["speed"], 1)} for h in history])


# =====================================================================
# Trang quản trị (chỉ admin thấy)
# =====================================================================
def admin_page(settings):
    st.header("Cấu hình hệ thống")
    st.caption("Người dùng tự chọn detector và phương pháp tracking ở trang Xử lý video; "
               "đây là thông số chi tiết của từng khâu.")
    with st.form("settings"):
        st.subheader("1. Detector")
        det_weights = st.text_input("File trọng số riêng (để trống để dùng bản mặc định)",
                                    settings["det_weights"],
                                    help="Ví dụ file YOLO26 TV1 đã huấn luyện thêm trên DanceTrack")
        c1, c2 = st.columns(2)
        imgsz = c1.number_input("Kích thước ảnh đầu vào (pixel)", 320, 1920,
                                int(settings["imgsz"]), 32,
                                help="Giảm xuống để chạy nhanh hơn trên CPU")
        device = c2.selectbox("Thiết bị chạy mô hình", ["cpu", "cuda"],
                              format_func={"cpu": "CPU", "cuda": "GPU (card NVIDIA)"}.get,
                              index=["cpu", "cuda"].index(settings["device"]))

        st.subheader("2. Tracking")
        c3, c4 = st.columns(2)
        det_thresh = c3.slider("Kalman (SORT): ngưỡng nhận khung", 0.0, 1.0,
                               float(settings["det_thresh"]), 0.05)
        match_iou = c4.slider("Độ chồng lấn tối thiểu để ghép (IoU)", 0.05, 0.9,
                              float(settings["match_iou"]), 0.05)
        c5, c6, c7 = st.columns(3)
        track_high = c5.slider("ByteTrack: ngưỡng khung điểm cao", 0.0, 1.0,
                               float(settings["track_high_thresh"]), 0.05)
        track_low = c6.slider("ByteTrack: ngưỡng khung điểm thấp", 0.0, 1.0,
                              float(settings["track_low_thresh"]), 0.05)
        newborn = c7.slider("ByteTrack: ngưỡng tạo ID mới", 0.0, 1.0,
                            float(settings["newborn_thresh"]), 0.05)
        miss_tolerance = st.number_input("Số frame giữ track khi bị mất", 0, 300,
                                         int(settings["miss_tolerance"]),
                                         help="Bị che lâu hơn số frame này thì kết thúc track; "
                                              "khi hiện lại sẽ nhận ID mới")
        show_lost = st.checkbox("Vẽ cả track đang tạm mất (khung xám)", settings["show_lost"])
        c8, c9 = st.columns(2)
        id_checkpoint = c8.text_input("MOTIP: checkpoint ID Decoder", settings["id_checkpoint"])
        id_thresh = c9.slider("MOTIP: ngưỡng gán ID cũ", 0.0, 1.0,
                              float(settings["id_thresh"]), 0.05)

        st.subheader("3. Hệ thống")
        num_objects = st.slider("Số đối tượng của detector giả lập", 1, 6,
                                int(settings["num_objects"]))
        allow_register = st.checkbox("Cho phép người dùng tự đăng ký tài khoản",
                                     settings["allow_register"])

        if st.form_submit_button("Lưu cấu hình", type="primary"):
            save_settings({
                "det_weights": det_weights, "imgsz": int(imgsz), "device": device,
                "det_thresh": det_thresh, "match_iou": match_iou,
                "track_high_thresh": track_high, "track_low_thresh": track_low,
                "newborn_thresh": newborn, "miss_tolerance": int(miss_tolerance),
                "show_lost": show_lost, "id_checkpoint": id_checkpoint, "id_thresh": id_thresh,
                "num_objects": num_objects, "allow_register": allow_register,
            })
            st.success("Đã lưu cấu hình.")

    st.header("Quản lý tài khoản")
    users = load_users()
    st.table([{"Tên đăng nhập": name, "Vai trò": info["role"]} for name, info in users.items()])

    with st.form("add_user", clear_on_submit=True):
        st.write("**Thêm tài khoản / đổi mật khẩu**")
        new_name = st.text_input("Tên đăng nhập")
        new_pass = st.text_input("Mật khẩu (ít nhất 6 ký tự)", type="password")
        new_role = st.selectbox("Vai trò", ROLES)
        if st.form_submit_button("Lưu tài khoản"):
            try:
                add_user(new_name, new_pass, new_role)
                st.success(f"Đã lưu tài khoản '{new_name.strip()}'.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    me = st.session_state["user"]["username"]
    others = [name for name in users if name != me]   # không cho tự xoá tài khoản đang dùng
    if others:
        with st.form("delete_user"):
            st.write("**Xoá tài khoản**")
            target = st.selectbox("Chọn tài khoản", others)
            if st.form_submit_button("Xoá"):
                delete_user(target)
                st.success(f"Đã xoá '{target}'.")
                st.rerun()


# =====================================================================
# Chương trình chính
# =====================================================================
user = st.session_state.get("user")
if user is None:
    login_page()
    st.stop()                                # chưa đăng nhập thì dừng ở đây

with st.sidebar:
    st.write(f"Xin chào, **{user['username']}**")
    st.caption("Quản trị viên" if user["role"] == "admin" else "Người dùng")
    if st.button("Đăng xuất"):
        st.session_state.clear()             # xoá thông tin đăng nhập và kết quả cũ
        st.rerun()

settings = load_settings()
if user["role"] == "admin":
    tab_process, tab_admin = st.tabs(["Xử lý video", "Quản trị"])
    with tab_process:
        process_page(settings)
    with tab_admin:
        admin_page(settings)
else:
    process_page(settings)