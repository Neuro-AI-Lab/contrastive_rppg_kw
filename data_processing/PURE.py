import os
import time
import json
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
        # [수정 포인트] PURE 데이터셋 최상위 경로 (예: /data/PURE)
        self.ROOT_PATH = '/media/neuroai/T7/rPPG/PURE'
        self.OUTPUT_PATH = '/home/neuroai/Projects/GLCL/h5_dir/PURE'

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
        # MTCNN을 메모리에 상주시킴 (속도 향상 핵심)
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.cfg.DEVICE)

    def get_bbox(self, img_rgb):
        """이미지에서 얼굴 바운딩 박스를 찾아 반환"""
        # PURE 데이터는 인물 움직임이 적으므로 첫 프레임 기준 박스를 잡는 것이 안정적임
        boxes, _ = self.mtcnn.detect(img_rgb)

        if boxes is None:
            return None

        box = boxes[0]
        x1, y1, x2, y2 = box

        # 세로 길이 기준으로 정사각형 박스 생성 (Scale 적용)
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

        # 이미지 경계 처리 (Clamping)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)

        crop_img = img_bgr[y1:y2, x1:x2]

        if crop_img.size == 0:
            return cv2.resize(img_bgr, self.cfg.IMG_SIZE, interpolation=cv2.INTER_AREA)

        return cv2.resize(crop_img, self.cfg.IMG_SIZE, interpolation=cv2.INTER_AREA)


# ==========================================
# 3. Signal Processing Module (JSON Sync)
# ==========================================
class SignalHandler:
    def __init__(self):
        pass

    def process_pure_json(self, json_path, num_frames):
        """
        PURE의 JSON 타임스탬프를 사용하여 이미지 프레임과 생체 신호를 동기화합니다.
        단순 리샘플링보다 훨씬 정확합니다.
        """
        try:
            with open(json_path, "r") as f:
                data = json.load(f)

            # 1. 이미지 타임스탬프 가져오기
            # PURE는 각 이미지 파일마다 촬영된 나노초 단위 타임스탬프가 JSON에 기록됨
            img_entries = data['/Image']
            img_timestamps = np.array([x['Timestamp'] for x in img_entries])

            # 실제 읽은 이미지 파일 수와 JSON 정보 매칭
            if len(img_timestamps) > num_frames:
                img_timestamps = img_timestamps[:num_frames]

            # 2. 생체 신호 가져오기
            pkg_entries = data['/FullPackage']
            phys_timestamps = np.array([x['Timestamp'] for x in pkg_entries])
            bvp_raw = np.array([x['Value']['waveform'] for x in pkg_entries])
            hr_raw = np.array([x['Value']['pulseRate'] for x in pkg_entries])

            # 3. 시간 축 정규화 (시작 시간을 0으로, 단위: 초)
            start_time = min(img_timestamps[0], phys_timestamps[0])
            img_time_rel = (img_timestamps - start_time) * 1e-9
            phys_time_rel = (phys_timestamps - start_time) * 1e-9

            # 4. 보간 (Interpolation)
            # 생체 신호(보통 60Hz)를 비디오 프레임 시점(30Hz)에 맞춰 값을 추출
            bvp_interp = np.interp(img_time_rel, phys_time_rel, bvp_raw)
            hr_interp = np.interp(img_time_rel, phys_time_rel, hr_raw)

            return bvp_interp, hr_interp, img_time_rel

        except Exception as e:
            print(f"Error parsing JSON {json_path}: {e}")
            return None, None, None


# ==========================================
# 4. Main Pipeline
# ==========================================
class PUREPipeline:
    def __init__(self):
        self.config = Config()
        self.face_handler = FaceHandler(self.config)
        self.signal_handler = SignalHandler()
        ensure_dir(self.config.OUTPUT_PATH)

    def run(self):
        if not os.path.exists(self.config.ROOT_PATH):
            print(f"Error: Root path not found: {self.config.ROOT_PATH}")
            return

        subjects = sorted(os.listdir(self.config.ROOT_PATH))
        print(f"Found {len(subjects)} subjects in {self.config.ROOT_PATH}")

        for subject in tqdm(subjects):
            subject_dir = os.path.join(self.config.ROOT_PATH, subject)
            if not os.path.isdir(subject_dir): continue

            # PURE 폴더 구조 대응:
            # Case A: subject/subject/image_01.png (이중 폴더)
            # Case B: subject/image_01.png (단일 폴더)
            img_subdir = os.path.join(subject_dir, subject)
            if os.path.exists(img_subdir) and os.path.isdir(img_subdir):
                img_dir = img_subdir
            else:
                img_dir = subject_dir

            # JSON 파일 찾기
            json_path = os.path.join(subject_dir, f"{subject}.json")
            if not os.path.exists(json_path):
                # 가끔 json 이름이 다른 경우가 있어 폴더 내 json 검색
                jsons = [f for f in os.listdir(subject_dir) if f.endswith('.json')]
                if jsons:
                    json_path = os.path.join(subject_dir, jsons[0])
                else:
                    print(f"Skipping {subject}: No JSON found.")
                    continue

            # 이미지 리스트 로드
            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.jpg')])
            if not img_files:
                print(f"Skipping {subject}: No images found.")
                continue

            # --- [Step 1] Video Processing ---
            frames_list = []

            # 첫 프레임 읽어서 얼굴 박스 고정 (속도 최적화 및 떨림 방지)
            first_img_path = os.path.join(img_dir, img_files[0])
            first_img = cv2.imread(first_img_path)
            if first_img is None: continue

            bbox = self.face_handler.get_bbox(cv2.cvtColor(first_img, cv2.COLOR_BGR2RGB))

            # 전체 이미지 순회
            for img_file in img_files:
                img_path = os.path.join(img_dir, img_file)
                frame = cv2.imread(img_path)
                if frame is None: continue

                # 메모리에서 즉시 크롭 & 리사이즈
                processed = self.face_handler.crop_and_resize(frame, bbox)

                # BGR -> RGB 변환 (모델 학습을 위해 RGB 저장)
                frames_list.append(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))

            np_frames = np.array(frames_list)

            # --- [Step 2] Signal Processing ---
            bvp, hr, timestamps = self.signal_handler.process_pure_json(json_path, len(np_frames))

            # --- [Step 3] Save Data ---
            if bvp is not None:
                # 데이터 길이 최소값으로 맞춤 (안전장치)
                min_len = min(len(np_frames), len(bvp))

                output_file = os.path.join(self.config.OUTPUT_PATH, f"{subject}.npz")

                np.savez(output_file,
                         video=np_frames[:min_len],  # (T, 128, 128, 3)
                         wave=bvp[:min_len],  # (T,)
                         hr=hr[:min_len],  # (T,)
                         frame_time=timestamps[:min_len],
                         fs=30.0)  # PURE 카메라는 보통 30fps


if __name__ == "__main__":
    pipeline = PUREPipeline()
    pipeline.run()