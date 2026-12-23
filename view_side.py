from function import *
import cv2
import sys
import os
import csv
import time
import threading
import queue
import pandas as pd

# 定数
ROUND_NUM = 27
RESIZE_SCALE = 1.0
STATUS_THRESHOLD = 15       # 腰のy座標変動量（px）でstatus判定するしきい値
HEAD_ANGLE_THRESHOLD = 5    # 頭と身体の傾き差（度）で警告するしきい値
POINT_HIP_WINDOW = 10       # 腰y座標を保持するフレーム数
GAZE_BOTTOM_THRESHOLD = (30, 47)
TORSO_TOO_UPRIGHT_THRESHOLD = 35
TORSO_TOO_FORWARD_THRESHOLD = 45
CHECK_CAMERA_VIEW_KNEE_DISTANCE_THRESHOLD = 40 # 画角が正しいか否かを判断する閾値：膝の距離の合計
CHECK_CAMERA_VIEW_BODY_DISTANCE_THRESHOLD = 75 # 画角が正しいか否かを判断する閾値：肩・腰・膝の距離の合計
CHECK_CAMERA_VIEW_RELIABILITY_THRESHOLD = 0.03 # 画角が正常か否かを判断する閾値：MediaPipeの信頼度(左膝)
CHECK_CAMERA_VIEW_TILT_THRESHOLD = -0.4 # 画角が正常か否かを判断する閾値：肩、手頸の傾きの絶対値
CHECK_CAMERA_VIEW_BODY_OUTLINE_AREA_THRESHOLD = 45000 # 画角の異常判定に用いる体のアウトラインの面積の閾値

BOTTOM_POSTURE_ACCELERATION_THRESHOLD = [-1, 1] # ボトム姿勢検出に用いる臀部の加速度の値
BOTTOM_POSTURE_VELOCITY_THRESHOLD = [-3, 3] # ボトム姿勢検出に用いる臀部の速度の値

# フラグ
camera_view_ok_flg = False

print("CUDA available:", torch.cuda.is_available())

# 右半身のランドマークインデックス
LANDMARKS_INDICES = [5, 10, 11, 12, 16, 23, 24, 25, 26, 27, 30, 32]

POSE_LANDMARKS = {
    "nose": 0,              # 鼻

    # 左側のキーポイント
    "left_eye_inner": 1,    # 左目（内側）
    "left_eye": 2,          # 左目
    "left_eye_outer": 3,    # 左目（外側）
    "left_ear": 7,          # 左耳
    "left_mouth": 9,        # 口（左側）
    "left_shoulder": 11,    # 左肩
    "left_elbow": 13,       # 左肘
    "left_wrist": 15,       # 左手首
    "left_pinky": 17,       # 左手の小指
    "left_index": 19,       # 左手の人差し指
    "left_thumb": 21,       # 左手の親指
    "left_hip": 23,         # 左股関節
    "left_knee": 25,        # 左膝
    "left_ankle": 27,       # 左足首
    "left_heel": 29,        # 左かかと
    "left_foot_index": 31,  # 左足の人差し指（つま先）

    # 右側のキーポイント
    "right_eye_inner": 4,   # 右目（内側）
    "right_eye": 5,         # 右目
    "right_eye_outer": 6,   # 右目（外側）
    "right_ear": 8,         # 右耳
    "right_mouth": 10,      # 口（右側）
    "right_shoulder": 12,   # 右肩
    "right_elbow": 14,      # 右肘
    "right_wrist": 16,      # 右手首
    "right_pinky": 18,      # 右手の小指
    "right_index": 20,      # 右手の人差し指
    "right_thumb": 22,      # 右手の親指
    "right_hip": 24,        # 右股関節
    "right_knee": 26,       # 右膝
    "right_ankle": 28,      # 右足首
    "right_heel": 30,       # 右かかと
    "right_foot_index": 32, # 右足の人差し指（つま先）

}

RIGHT_CONNECTIONS = [
    (5, 10),
    (12, 24),
    (24, 26),
    (26, 30),
    (30, 32),
    (11, 23),
    (23, 25),
    (25, 27),
]

BODY_OUTLINE = [(12, 10), (10, 32), (32, 30), (30, 24), (24, 12)]

REVIEW_COMMENTS = {
    "deep_depth": "・臀部を下げすぎています。怪我の原因となるので太ももが床と平衡になる程度で止めましょう\n",
    "shallow_depth": "・臀部が下がりきっていません。太ももが床と平行になる程度まで臀部を降ろしましょう\n",
    "gaze_close": "・下を向きすぎています。常に1.2m~1.5m先を見るようにしましょう\n",
    "gaze_far": "・前を向きすぎています。常に1.2m~1.5m先を見るようにしましょう\n",
    "head_unstable": "・下を向き過ぎたり前を見過ぎたりしています。頭の角度と身体の角度が同じになるようにしましょう\n",
    "torso_too_upright": "・体幹が直立すぎるので少し前傾しましょう\n",
    "torso_too_forward": "・体幹が前傾過ぎるので少し後傾しましょう\n"
}

# ------------------------------------------------------------
# 画面表示テキスト（HUD）の座標・色を一元管理
# key: 呼び出し側で使う名前 / value: (x, y, デフォルト色[BGR])
# 座標を変えたい・新しいラベルを増やしたい場合はここだけ編集すればよい
# ------------------------------------------------------------
COLOR_GREEN = [100, 255, 100]
COLOR_MAGENTA = [255, 0, 255]
COLOR_CYAN = [255, 255, 0]
COLOR_RED = [0, 0, 255]

HUD_LAYOUT = {
    "status":                  (30, 30,  COLOR_GREEN),    # down/up/stay ステータス
    "reps":                    (30, 60,  COLOR_GREEN),    # rep回数
    "recording":               (30, 90,  COLOR_MAGENTA),  # rep記録中フラグ("now")
    "bottom_frame":           (120, 90,  COLOR_MAGENTA),  # ボトム姿勢
    "velocity_acceleration":   (380, 120, COLOR_GREEN),   # 臀部の速度と加速度
    "gaze":                    (30, 120, COLOR_CYAN),     # 視線
    "gaze_true":               (30, 150, COLOR_GREEN),    # 視線おｋ
    "gaze_close":              (30, 150, COLOR_RED),      # 視線下すぎ
    "gaze_far":                (30, 150, COLOR_RED),      # 視線前すぎ
    "depth_result":            (30, 180, COLOR_RED),      # rep終了後のしゃがみ深度判定結果
    "torso_too_upright":       (30, 180, COLOR_RED),      # 体幹が直立しすぎ
    "torso_too_forward":       (30, 180, COLOR_RED),      # 体幹が前傾しすぎ
    "torso_ok":                (30, 180, COLOR_GREEN),    # 体幹おｋ
    "camera_view_NG":          (120, 30, COLOR_RED),      # カメラの画角NG
    "camera_view_OK":          (120, 30, COLOR_GREEN),    # カメラの画角OK
}


def draw_label(frame, key: str, text: str, color=None):
    """HUD_LAYOUTに登録された座標にテキストを描画する。
    座標はここでは指定せず、HUD_LAYOUTのキーだけで呼び出す。
    色を一時的に変えたい場合はcolor引数で上書き可能。
    """
    x, y, default_color = HUD_LAYOUT[key]
    draw_text(frame, x, y, text, color if color is not None else default_color)


# ユーティリティクラス
class Points:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __sub__(self, other):
        return Points(self.x - other.x, self.y - other.y)


class AsyncImageWriter:
    """画像書き込みを別スレッドで非同期に行うクラス。
    メインループのI/Oブロッキングを解消する。
    """
    def __init__(self, num_workers: int = 2):
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._workers = [
            threading.Thread(target=self._worker, daemon=True)
            for _ in range(num_workers)
        ]
        for w in self._workers:
            w.start()

    def write(self, path: str, img):
        """書き込みキューに追加する（ブロッキングなし）。"""
        try:
            self._queue.put_nowait((path, img))
        except queue.Full:
            # キューが満杯の場合は同期書き込みにフォールバック
            cv2.imwrite(path, img)

    def _worker(self):
        while True:
            path, img = self._queue.get()
            if path is None:
                break
            cv2.imwrite(path, img)
            self._queue.task_done()

    def join(self):
        """残りすべての書き込みが完了するまで待機する。"""
        self._queue.join()

    def shutdown(self):
        """ワーカースレッドを終了させる。"""
        for _ in self._workers:
            self._queue.put((None, None))
        for w in self._workers:
            w.join()


class RepState:
    """1repごとの状態を管理するクラス。"""
    def __init__(self):
        self.count = 0
        self.frame_count = 0
        self.is_recording = False
        self.bottom_posture = False
        self.bottom_reached = False
        self.review_flg = {k: False for k in REVIEW_COMMENTS}

    def start_rep(self):
        self.count += 1
        self.frame_count = 0
        self.is_recording = True

    def end_rep(self):
        self.bottom_posture = False
        self.bottom_reached = False
        self.is_recording = False

    def tick(self):
        self.frame_count += 1


# CSV書き込みヘルパー（バッファリング）
class CsvBuffer:
    """1repのデータをメモリに蓄積し、rep終了時にまとめて書き込む。"""
    def __init__(self):
        self._point_rows: list = []
        self._theta_rows: list = []

    def append_point(self, *args):
        self._point_rows.append(args)

    def append_theta(self, *args):
        self._theta_rows.append(args)

    def flush(self, point_path: str, theta_path: str, row_num: int = 300):
        self._write_csv(point_path, self._point_rows, num_cols=6, row_num=row_num)
        self._write_csv(theta_path, self._theta_rows, num_cols=2, row_num=row_num)
        self._point_rows = []
        self._theta_rows = []

    @staticmethod
    def _write_csv(path: str, rows: list, num_cols: int, row_num: int):
        """行数をrow_numに固定してゼロ埋めで書き込む。"""
        padded = list(rows)
        while len(padded) < row_num:
            padded.append([0] * num_cols)
        padded = padded[:row_num]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(padded)


# メイン処理
def resolve_video_path(video_path: str) -> str:
    """引数のパスをそのまま使う。存在しない場合はエラー。"""
    if os.path.isfile(video_path):
        return video_path
    raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")


def draw_mediapipe_line_summary(frame, landmarks, frame_shape, COLOR,  LINE_CONNECTIONS: list):
    h, w = frame_shape[:2]
    for start_idx, end_idx in LINE_CONNECTIONS:
        s, e = landmarks[start_idx], landmarks[end_idx]
        x1, y1 = int(s.x * w), int(s.y * h)
        x2, y2 = int(e.x * w), int(e.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), COLOR, 2)


def draw_landmarks(frame, landmarks, frame_shape):
    """右半身の骨格を描画する。"""
    h, w = frame_shape[:2]
    for i in LANDMARKS_INDICES:
        lm = landmarks[i]
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
    
    draw_mediapipe_line_summary(frame, landmarks, frame_shape, (0,255,255), RIGHT_CONNECTIONS)


def get_point(landmarks, key: str, frame_shape) -> Points:
    h, w = frame_shape[:2]
    lm = landmarks[POSE_LANDMARKS[key]]
    return Points(int(lm.x * w), int(lm.y * h))


def get_pentagon_area(point1, point2, point3, point4, point5) -> float:
    """4点から得られる四角形の面積を計算"""
    points = np.array([
        [point1.x, point1.y],
        [point2.x, point2.y],
        [point3.x, point3.y],
        [point4.x, point4.y],
        [point5.x, point5.y]
    ], dtype=np.int32)

    area = cv2.contourArea(points)

    return area


def check_camera_view_from_distance(left_shoulder: Points, right_shoulder: Points, left_hip: Points, right_hip: Points, left_knee: Points, right_knee: Points) -> tuple[bool, float]:
    """両肩・両腰・両膝の位置関係からカメラ画角の正常異常を判定"""
    left_shoulder_points = (left_shoulder.x, left_shoulder.y)
    right_shoulder_points = (right_shoulder.x, right_shoulder.y)
    left_hip_points = (left_hip.x, left_hip.y)
    right_hip_points = (right_hip.x, right_hip.y)
    left_knee_points = (left_knee.x, left_knee.y)
    right_knee_points = (right_knee.x, right_knee.y)

    shoulder_distance = np.linalg.norm(np.array(left_shoulder_points) - np.array(right_shoulder_points))
    hip_distance = np.linalg.norm(np.array(left_hip_points) - np.array(right_hip_points))
    knee_distance = np.linalg.norm(np.array(left_knee_points) - np.array(right_knee_points))

    body_distance = shoulder_distance + hip_distance + knee_distance
    
    if body_distance < CHECK_CAMERA_VIEW_BODY_DISTANCE_THRESHOLD:
        return True, body_distance # 画角OK
    else:
        return False, body_distance # 画角NG


def check_camera_view_from_knee_distance(left_knee: Points, right_knee: Points) -> tuple[bool, float]:
        left_knee_points = (left_knee.x, left_knee.y)
        right_knee_points = (right_knee.x, right_knee.y)

        knee_distance = np.linalg.norm(np.array(left_knee_points) - np.array(right_knee_points))

        if knee_distance < CHECK_CAMERA_VIEW_KNEE_DISTANCE_THRESHOLD:
            return True, knee_distance # 画角OK
        else:
            return False, knee_distance # 画角NG        


def check_camera_view_from_mediapipe_left_knee_reliability(landmarks) -> tuple[bool, float]:
    left_knee_reliability = landmarks[POSE_LANDMARKS["left_knee"]].visibility
    print(f"left_knee_visibility:{left_knee_reliability}")
    
    if left_knee_reliability < CHECK_CAMERA_VIEW_RELIABILITY_THRESHOLD:
        return True, left_knee_reliability # 画角OK
    else:
        return False, left_knee_reliability # 画角NG


def check_camera_view_form_right_shoulder_wrist(right_shoulder: Points, right_wrist: Points) -> tuple[bool, float]:
    right_shoulder_points = (right_shoulder.x, right_shoulder.y)
    right_wrist_points = (right_wrist.x, right_wrist.y)

    shoulder_wrist_tilt = (right_shoulder_points[1] - right_wrist_points[1]) / (right_shoulder_points[0] - right_wrist_points[0] + 1e-9)
    print(f"tilt = {shoulder_wrist_tilt}")

    if CHECK_CAMERA_VIEW_TILT_THRESHOLD < shoulder_wrist_tilt:
        return True, shoulder_wrist_tilt
    else:
        return False, shoulder_wrist_tilt



def determine_status(hip_deque: deque, threshold: int) -> str:
    """腰のy座標の変動量からステータスを返す。"""
    delta = hip_deque[-1] - hip_deque[0]
    if delta >= threshold:
        return "down"
    elif delta <= -threshold:
        return "up"
    return "stay"


def detect_bottom_posture(hip_coordinate: list[int]) -> tuple[int, int, bool]:
    """臀部の速度と、臀部の直近3フレームの情報から算出する加速度からボトム姿勢を見つける"""
    velocity_1 = hip_coordinate[1] - hip_coordinate[0]
    velocity_2 = hip_coordinate[2] - hip_coordinate[1]

    # 判定に用いる速度．複数フレーム間の臀部の座標の変化を使用するのはMediaPipeの検出誤差を考慮するため
    velocity = hip_coordinate[2] - hip_coordinate[0]

    acceleration = velocity_2 - velocity_1

    if (BOTTOM_POSTURE_ACCELERATION_THRESHOLD[0] <= acceleration) and (acceleration <= BOTTOM_POSTURE_ACCELERATION_THRESHOLD[1]) and (BOTTOM_POSTURE_VELOCITY_THRESHOLD[0] <= velocity) and (velocity <= BOTTOM_POSTURE_VELOCITY_THRESHOLD[1]):
        return velocity, acceleration, True
    else:
        return velocity, acceleration, False


def compute_head_angle(p_eye, p_mouth, p_shoulder, p_hip) -> tuple[float, float, float]:
    """顔ベクトルと身体ベクトルの角度差と各傾きを返す。"""
    p0 = np.array([p_eye.x, p_eye.y])
    p1 = np.array([p_mouth.x, p_mouth.y])
    p2 = np.array([p_shoulder.x, p_shoulder.y])
    p3 = np.array([p_hip.x, p_hip.y])

    vec_face = p0 - p1
    vec_body = p2 - p3

    cos_theta = np.dot(vec_face, vec_body) / (
        np.linalg.norm(vec_face) * np.linalg.norm(vec_body) + 1e-9
    )
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.degrees(np.arccos(cos_theta))

    face_tilt = abs(vec_face[1]) / (abs(vec_face[0]) + 1e-9)
    body_tilt = abs(vec_body[1]) / (abs(vec_body[0]) + 1e-9)

    return theta, face_tilt, body_tilt


def ensure_rep_dirs(base: str, round_num: int, mov_name: str, rep_count: int) -> dict:
    """repごとの出力ディレクトリを一度だけ作成し、パスを返す。"""
    dirs = {
        "ori_frame": os.path.join(base, f"ori_frame/{rep_count}"),
        # "skeleton": os.path.join(base, f"skeleton/{rep_count}"),
        "output": os.path.join(base, f"output_{mov_name}/{rep_count}"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def judge_bottom_gaze(eye_point: Points, mouth_point: Points) -> tuple[str, float]:
        dx = eye_point.x - mouth_point.x
        dy = eye_point.y - mouth_point.y # 画像ではy座標は下が正なのでマイナスをつける
    
        angle_rad = math.atan2(dx, -dy)
    
        # ラジアンから度に変換 少数第二位に丸め込み
        angle_deg = round(math.degrees(angle_rad), 2)
    
        if GAZE_BOTTOM_THRESHOLD[0] < angle_deg and angle_deg < GAZE_BOTTOM_THRESHOLD[1]:
            return "gaze_true", angle_deg
        elif angle_deg < GAZE_BOTTOM_THRESHOLD[0]:
            return "gaze_far", angle_deg
        elif GAZE_BOTTOM_THRESHOLD[1] < angle_deg:
            return "gaze_close", angle_deg


def judge_torso_tilt(hip_point: Points, shoulder_point: Points) -> tuple[str, int]:
    dx = abs(shoulder_point.x - hip_point.x)
    dy = abs(shoulder_point.y - hip_point.y)

    angle_rad = math.atan2(dx, dy)

    # ラジアンから度に変換
    angle_deg = int(math.degrees(angle_rad))

    """35度未満は直立すぎ、45度以上は前傾すぎ"""
    if TORSO_TOO_FORWARD_THRESHOLD < angle_deg:
        return "too_forward", angle_deg
    elif angle_deg < TORSO_TOO_UPRIGHT_THRESHOLD:
        return "too_upright", angle_deg
    else:
        return "none", angle_deg

def main():
    if len(sys.argv) < 2:
        print("Usage: python view_side.py <video_path> [output_dir]")
        sys.exit(1)

    video_path = resolve_video_path(sys.argv[1])
    mov_name = os.path.splitext(os.path.basename(video_path))[0]
    user_name = os.path.basename(os.path.dirname(video_path))

    start_time = time.time()

    # ディレクトリ初期化
    # 第2引数で出力先フォルダが渡された場合はそれを使う（「両方」モード用）。省略時は従来どおり
    if len(sys.argv) >= 3:
        base_path = sys.argv[2]
    else:
        base_path = f"../result/{ROUND_NUM}/{mov_name}"
    csv_dir = os.path.join(base_path, "csvfile")
    save_review_path = os.path.join(base_path, "review.txt")
    save_depth_csv_path = os.path.join(base_path, f"{mov_name}_squat_depth_inference.csv")
    for d in [base_path, csv_dir]:
        os.makedirs(d, exist_ok=True)

    # MediaPipe 初期化
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        model_complexity=2,  # モデルの精度を指定 0: Lite, 1: Full, 2: Heavy
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # 動画読み込み
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: 動画を開けませんでした。")
        sys.exit(1)

    # 非同期書き込みワーカー起動
    writer = AsyncImageWriter(num_workers=2)

    # 状態管理
    rep_state = RepState()
    csv_buf = CsvBuffer()
    status = "none"
    before_status = "none"
    recent_status = "none"
    point_hip_10frame: deque = deque(maxlen=POINT_HIP_WINDOW)
    frame_count = 0
    hip_coordinate = [0, 0, 0]
    rep_dirs: dict = {}
    between_rep_active = False
    between_rep_dir = ""
    between_rep_frame_count = 0
    csv_point_path = ""
    csv_theta_path = ""
    depth_inference_log: list = []  # (rep, 深さ判定, 確率, 画角OK/NG)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("動画の読み込み完了。")
            break

        # 縦向き動画の補正
        h, w = frame.shape[:2]
        if h < w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            h, w = frame.shape[:2]

        if RESIZE_SCALE != 1.0:
            frame = cv2.resize(frame, (int(w * RESIZE_SCALE), int(h * RESIZE_SCALE)))

        original_frame = frame.copy()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # input_pose = contrast_custom_tone_curve(frame_rgb)

        # result_pose = pose.process(input_pose)
        result_pose = pose.process(frame_rgb)
        if not result_pose.pose_landmarks:
            frame_count += 1
            continue

        landmarks = result_pose.pose_landmarks.landmark

        # 骨格描画
        draw_landmarks(frame, landmarks, frame.shape)
        frame_skeleton = frame.copy()

        # 各部位の座標取得
        pt = {key: get_point(landmarks, key, frame.shape) for key in POSE_LANDMARKS}

        point_hip_10frame.append(pt["right_hip"].y)

        # ステータス判定（10フレーム以降）
        if frame_count >= POINT_HIP_WINDOW:
            status = determine_status(point_hip_10frame, STATUS_THRESHOLD)
            draw_label(frame, "status", status)

        # ステータス履歴更新
        before_before_status = before_status
        before_status = recent_status
        recent_status = status

        # rep開始検知
        if before_status == "stay" and recent_status == "down":
            if not rep_state.is_recording:
                rep_state.start_rep()
                rep_dirs = ensure_rep_dirs(base_path, ROUND_NUM, mov_name, rep_state.count)
                csv_point_path = os.path.join(csv_dir, f"{mov_name}point{rep_state.count}.csv")
                csv_theta_path = os.path.join(csv_dir, f"{mov_name}theta{rep_state.count}.csv")
                between_rep_active = False

        draw_label(frame, "reps", f"reps:{rep_state.count}")

        """rep中の処理"""
        if rep_state.is_recording:
            rep_state.tick()
            draw_label(frame, "recording", "now")

            """rep開始時の処理"""
            if rep_state.frame_count == 1:
                # 体のアウトラインを描画
                draw_mediapipe_line_summary(frame, landmarks, frame.shape, COLOR_CYAN, BODY_OUTLINE)
                
                # カメラの画角チェック
                camera_view_ok_flg_from_distance, body_distance = check_camera_view_from_knee_distance(pt["left_knee"], pt["right_knee"])
                # camera_view_ok_flg_from_distance, body_distance = check_camera_view_from_distance(pt["left_shoulder"], pt["right_shoulder"], pt["left_hip"], pt["right_hip"], pt["left_knee"], pt["right_knee"])
                camera_view_ok_flg_from_mediapipe_left_knee_reliability, left_elbow_reliability = check_camera_view_from_mediapipe_left_knee_reliability(landmarks)
                camera_view_form_right_shoulder_wrist, tilt = check_camera_view_form_right_shoulder_wrist(pt["right_shoulder"], pt["right_wrist"])

                # 体のアウトラインの面積を計算，描画
                body_outline_area = get_pentagon_area(pt["right_shoulder"], pt["right_mouth"], pt["right_foot_index"], pt["right_heel"], pt["right_hip"])
                draw_text(frame, pt["right_shoulder"].x, (pt["right_shoulder"].y - 30), f"outline_area:{int(body_outline_area)}", COLOR_MAGENTA)
                
                check_camera_view_from_body_outline_area_flg = False
                if CHECK_CAMERA_VIEW_BODY_OUTLINE_AREA_THRESHOLD <= body_outline_area:
                    check_camera_view_from_body_outline_area_flg = True
                
                global camera_view_ok_flg
                """三つのフラグの内二つがたち、かつ体のアウトラインの面積による画角チェックが正常であれば最終的に画角を正常とみなす"""
                if ((camera_view_ok_flg_from_distance == True) and (camera_view_ok_flg_from_mediapipe_left_knee_reliability == True)) or ((camera_view_ok_flg_from_distance == True) and (camera_view_form_right_shoulder_wrist == True)) or ((camera_view_ok_flg_from_mediapipe_left_knee_reliability == True) and (camera_view_form_right_shoulder_wrist == True)):
                    if check_camera_view_from_body_outline_area_flg == True:
                        camera_view_ok_flg = True
                    else:
                        camera_view_ok_flg = False
                else:
                    camera_view_ok_flg = False


            if camera_view_ok_flg == True:
                draw_label(frame, "camera_view_OK", f"camera_view_OK:({body_distance:.2f},{left_elbow_reliability:.3f},{tilt:.1f})")
            elif camera_view_ok_flg == False:
                draw_label(frame, "camera_view_NG", f"camera_view_NG:({body_distance:.2f},{left_elbow_reliability:.3f},{tilt:.1f})")


            """ボトム姿勢判定"""
            # 2フレームごとに処理
            if rep_state.frame_count % 2 == 0:
                hip_coordinate[0] = hip_coordinate[1]
                hip_coordinate[1] = hip_coordinate[2]
                hip_coordinate[2] = pt["right_hip"].y
            # 臀部の速度と加速度を用いたボトム姿勢判定
            if (rep_state.frame_count >= 6) and (rep_state.bottom_reached == False):
                hip_velocity, hip_acceleration, rep_state.bottom_posture = detect_bottom_posture(hip_coordinate)
                draw_label(frame, "velocity_acceleration", f"v, a = {hip_velocity}, {hip_acceleration}")
                # print(rep_state.bottom_posture)


            """ボトム姿勢の処理"""
            if rep_state.bottom_posture == True and rep_state.bottom_reached == False:
                rep_state.bottom_reached = True
                draw_label(frame, "bottom_frame", "bottom")

                # 顔の傾きの良否判定
                bottom_gaze_flg, bottom_gaze = judge_bottom_gaze(pt["right_eye"], pt["right_mouth"])
                
                draw_label(frame, "gaze", f"gaze:{bottom_gaze:.2f}")

                if bottom_gaze_flg == "gaze_true":
                    draw_label(frame, "gaze_true", f"gaze:{bottom_gaze_flg}")
                elif bottom_gaze_flg == "gaze_far":
                    rep_state.review_flg["gaze_far"] = True
                    draw_label(frame, "gaze_far", f"gaze:{bottom_gaze_flg}")
                elif bottom_gaze_flg == "gaze_close":
                    rep_state.review_flg["gaze_close"] = True
                    draw_label(frame, "gaze_close", f"gaze:{bottom_gaze_flg}")


                # 体感前傾角度の良否判定
                torso_tilt_flg, torso_tilt = judge_torso_tilt(pt["right_hip"], pt["right_shoulder"])
                if torso_tilt_flg == "too_upright":
                    rep_state.review_flg["torso_too_upright"] = True
                    draw_label(frame, "torso_too_upright", f"torso_too_upright:{torso_tilt}")
                elif torso_tilt_flg == "too_forward":
                    rep_state.review_flg["torso_too_forward"] = True
                    draw_label(frame, "torso_too_forward", f"torso_too_forward:{torso_tilt}")
                else:
                    draw_label(frame, "torso_ok", f"torso_ok:{torso_tilt}")
                

            # 角度計算
            # theta_hip = calculate_theta(pt["right_knee"], pt["right_hip"], pt["right_shoulder"])
            # theta_knee = calculate_theta(pt["right_hip"], pt["right_knee"], pt["right_heel"])


            # CSVバッファへ追記
            csv_buf.append_point(
                pt["right_shoulder"].x, pt["right_shoulder"].y,
                pt["right_hip"].x, pt["right_hip"].y,
                pt["right_knee"].x, pt["right_knee"].y,
            )
            # csv_buf.append_theta(theta_hip, theta_knee)

            # 画像を非同期書き込みキューへ追加
            fn = rep_state.frame_count
            # writer.write(os.path.join(rep_dirs["ori_frame"], f"{fn}.png"), original_frame)
            # writer.write(os.path.join(rep_dirs["skeleton"], f"{fn}.png"), frame_skeleton)
            writer.write(os.path.join(rep_dirs["output"], f"{fn}.png"), frame)

        # rep終了検知
        if before_status == "up" and recent_status == "stay" and rep_state.is_recording:
            # 先にCSVを書き込む（推論がファイルを必要とするため）
            csv_buf.flush(csv_point_path, csv_theta_path)

            # CSV書き込み完了後に推論
            pred, conf = evaluate_squat_depth(csv_point_path)
            depth_inference_log.append((rep_state.count, pred, conf, camera_view_ok_flg))
            # 信頼度が0.8以上の時に修正点に関与
            if 0.8 <= conf:
                if pred == "shallow":
                    rep_state.review_flg["shallow_depth"] = True
                    rep_state.review_flg["deep_depth"] = False
                elif pred == "deep":
                    rep_state.review_flg["deep_depth"] = True
                    rep_state.review_flg["shallow_depth"] = False
                elif pred == "true":
                    rep_state.review_flg["shallow_depth"] = False
                    rep_state.review_flg["deep_depth"] = False


            rep_state.end_rep()

            # rep終了後～次rep開始前のフレーム保存先を準備
            between_rep_dir = os.path.join(base_path, "between_rep", f"between_rep_{rep_state.count}")
            os.makedirs(between_rep_dir, exist_ok=True)
            between_rep_frame_count = 0
            between_rep_active = True

        if rep_state.is_recording == False and rep_state.count >= 1:
            if rep_state.review_flg["deep_depth"] == True:
                draw_label(frame, "depth_result", f"squat_depth:deep {conf:.4f}")
            elif rep_state.review_flg["shallow_depth"] == True:
                draw_label(frame, "depth_result", f"squat_depth:shallow {conf:.4f}", color=[255, 0, 0])
            elif rep_state.review_flg["deep_depth"] == False and rep_state.review_flg["shallow_depth"] == False:
                draw_label(frame, "depth_result", f"squat_depth:true {conf:.4f}", color=[0, 255, 0])

        # rep間（rep終了後～次rep開始前 or 動画終了まで）の処理後フレームを1枚ずつ保存
        if between_rep_active and between_rep_frame_count == 0:
            between_rep_frame_count += 1
            writer.write(
                os.path.join(between_rep_dir, f"{between_rep_frame_count}.png"),
                frame
            )

        cv2.imshow("view side", frame)
        frame_count += 1


        # レビューコメント書き込み
        if camera_view_ok_flg == True:
            lines = [
                REVIEW_COMMENTS[key]
                for key in rep_state.review_flg
                if rep_state.review_flg[key]
            ]
            with open(save_review_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 27 = ESCキー
            break

    # 非同期書き込み完了待ち
    writer.join()
    writer.shutdown()

    # rep毎のスクワット深さ判定結果と画角判定結果をCSVに書き出す
    # （E列以降の2行目に、画角OK/NGの合計数と shallow / true / deep の合計数も出力する）
    write_inference_csv(save_depth_csv_path, depth_inference_log, ["shallow", "true", "deep"])

    # 後処理
    pose.close()
    cap.release()
    cv2.destroyAllWindows()

    print(f"処理時間: {time.time() - start_time:.2f}秒")


if __name__ == "__main__":
    main()