import os
import time
import h5py
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from facenet_pytorch import MTCNN


# ==========================================
# 1. Configuration
# ==========================================
class Config:
    def __init__(self):
        # [수정 포인트] COHFACE 데이터셋 최상위 경로 (subject 폴더들이 있는 곳)
        self.ROOT_PATH = '/home/neuroai/dataset/cohface'
        self.OUTPUT_PATH = '/home/neuroai/Projects/GLCL/h5_dir/COHFACE'

        self.TARGET_FPS = 30.0  # COHFACE 원본은 20fps이므로 30fps로 업샘플링 권장
        self.IMG_SIZE = (128, 128)
        self.CROP_SCALE = 1.2  # 얼굴 영역 확장 비율
        self.DEVICE = 'cuda:0' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


# ==========================================
# 2. Face Processing Module
# ==========================================
class FaceHandler:
    def __init__(self, config):
        self.cfg = config
        print(f"Loading MTCNN on {self.cfg.DEVICE}...")
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.cfg.DEVICE)

    def get_bbox(self, img_rgb):
        """이미지에서 얼굴 바운딩 박스를 찾아 반환"""
        boxes, _ = self.mtcnn.detect(img_rgb)

        if boxes is None:
            return None

        box = boxes[0]
        x1, y1, x2, y2 = box

        # 정사각형 박스로 변환 및 스케일링
        h = y2 - y1
        box_size = int(h * self.cfg.CROP_SCALE)

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        new_x1 = int(center_x - box_size // 2)
        new_y1 = int(center_y - box_size // 2)

        return [new_x1, new_y1, box_size, box_size]  # x, y, w, h

    def crop_and_resize(self, img_bgr, bbox):
        """Bbox 정보를 기반으로 이미지를 자르고 리사이즈"""
        h_img, w_img = img_bgr.shape[:2]

        if bbox is None:
            return cv2.resize(img_bgr, self.cfg.IMG_SIZE, interpolation=cv2.INTER_AREA)

        x, y, w, h = bbox

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)

        crop_img = img_bgr[y1:y2, x1:x2]

        if crop_img.size == 0:
            return cv2.resize(img_bgr, self.cfg.IMG_SIZE, interpolation=cv2.INTER_AREA)

        return cv2.resize(crop_img, self.cfg.IMG_SIZE, interpolation=cv2.INTER_AREA)


# ==========================================
# 3. Signal Processing Module (HDF5)
# ==========================================
class SignalHandler:
    def __init__(self, target_fps=30.0):
        self.target_fps = target_fps

    def process_cohface_hdf5(self, h5_path, video_duration_sec):
        """
        COHFACE의 .hdf5 파일을 읽어 Target FPS에 맞춰 리샘플링합니다.
        COHFACE는 보통 비디오(20fps)와 신호(256Hz)로 구성됩니다.
        """
        try:
            with h5py.File(h5_path, 'r') as f:
                # 1. 원본 데이터 추출
                # COHFACE HDF5 구조: 'pulse', 'respiration', 'time' (혹은 sample rate 속성)
                ppg_raw = f['pulse'][:]
                resp_raw = f['respiration'][:]

                # 'time' 데이터셋이 있으면 사용하고, 없으면 sample rate로 추정
                if 'time' in f:
                    time_raw = f['time'][:]
                else:
                    # 속성에서 샘플 레이트 가져오기 (보통 256Hz)
                    fs_raw = float(f.attrs.get('sample-rate-hz', [256.0])[0])
                    time_raw = np.arange(len(ppg_raw)) / fs_raw

            # 타임스탬프 0부터 시작하도록 정규화
            time_raw = time_raw - time_raw[0]

            # 2. 보간 (Interpolation) 
            # Target FPS (30Hz)에 맞춰 새로운 시간 축 생성
            # 비디오 길이를 기준으로 하되, 신호 길이가 짧으면 신호 길이에 맞춤
            duration = min(video_duration_sec, time_raw[-1])
            new_time_axis = np.arange(0, duration, 1.0 / self.target_fps)

            # Numpy interp로 리샘플링
            ppg_interp = np.interp(new_time_axis, time_raw, ppg_raw)
            resp_interp = np.interp(new_time_axis, time_raw, resp_raw)

            return ppg_interp, resp_interp, new_time_axis

        except Exception as e:
            print(f"Error processing HDF5 {h5_path}: {e}")
            return None, None, None


# ==========================================
# 4. Main Pipeline
# ==========================================
class COHFACEPipeline:
    def __init__(self):
        self.config = Config()
        self.face_handler = FaceHandler(self.config)
        self.signal_handler = SignalHandler(self.config.TARGET_FPS)
        ensure_dir(self.config.OUTPUT_PATH)

    def run(self):
        if not os.path.exists(self.config.ROOT_PATH):
            print(f"Error: Root path not found: {self.config.ROOT_PATH}")
            return

        subjects = sorted(os.listdir(self.config.ROOT_PATH))
        print(f"Found {len(subjects)} subjects in {self.config.ROOT_PATH}")

        for subject in tqdm(subjects):
            # 숫자가 아닌 폴더(예: protocols) 제외
            if not subject.isdigit(): continue

            subject_dir = os.path.join(self.config.ROOT_PATH, subject)
            if not os.path.isdir(subject_dir): continue

            # COHFACE 구조: Subject/Scenario(0,1,2..)/data.avi & data.hdf5
            scenarios = sorted(os.listdir(subject_dir))

            for scenario in scenarios:
                scenario_dir = os.path.join(subject_dir, scenario)
                if not os.path.isdir(scenario_dir): continue

                vid_path = os.path.join(scenario_dir, 'data.avi')
                h5_path = os.path.join(scenario_dir, 'data.hdf5')

                if not os.path.exists(vid_path) or not os.path.exists(h5_path):
                    continue

                # --- [Step 1] Video Processing ---
                cap = cv2.VideoCapture(vid_path)
                if not cap.isOpened(): continue

                # 원본 FPS 및 프레임 수 확인
                org_fps = cap.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration_sec = frame_count / org_fps if org_fps > 0 else 0

                frames_list = []

                # 첫 프레임에서 얼굴 박스 찾기
                ret, first_frame = cap.read()
                if not ret:
                    cap.release()
                    continue

                bbox = self.face_handler.get_bbox(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))

                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 되감기

                # 프레임 수집
                org_frames = []
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None: break
                    org_frames.append(frame)
                cap.release()

                # --- [Step 2] Frame Rate Conversion (20fps -> 30fps) ---
                # 단순히 OpenCV로 읽는 것보다, 인덱스를 계산하여 프레임을 선택/복제하는 것이 학습 데이터셋엔 유리함
                # 혹은 위에서 처리된 org_frames 리스트를 np.linspace를 통해 리샘플링

                target_frame_count = int(duration_sec * self.config.TARGET_FPS)
                indices = np.linspace(0, len(org_frames) - 1, target_frame_count).astype(int)

                final_frames = []
                for idx in indices:
                    frame = org_frames[idx]
                    processed = self.face_handler.crop_and_resize(frame, bbox)
                    final_frames.append(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))

                np_frames = np.array(final_frames)

                # --- [Step 3] Signal Processing ---
                ppg, resp, timestamps = self.signal_handler.process_cohface_hdf5(h5_path, duration_sec)

                # --- [Step 4] Save Data ---
                if ppg is not None and len(np_frames) > 0:
                    # 길이 맞추기
                    min_len = min(len(np_frames), len(ppg))

                    # 저장 파일명: Subject_Scenario.npz (예: 1_0.npz)
                    output_filename = f"{subject}_{scenario}.npz"
                    output_file = os.path.join(self.config.OUTPUT_PATH, output_filename)

                    np.savez(output_file,
                             video=np_frames[:min_len],  # (T, 128, 128, 3)
                             wave=ppg[:min_len],  # (T,)
                             respiration=resp[:min_len],  # (T,) - COHFACE는 호흡 정보도 있음
                             frame_time=timestamps[:min_len],
                             fs=self.config.TARGET_FPS)


if __name__ == "__main__":
    pipeline = COHFACEPipeline()
    pipeline.run()