import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from facenet_pytorch import MTCNN
from resample import resample_frames


# ==========================================
# 1. Configuration
# ==========================================
class Config:
    def __init__(self):
        # [수정 포인트] UBFC 데이터셋 경로 (vid.avi, ground_truth.txt가 있는 상위 폴더)
        self.ROOT_PATH = '/media/neuroai/T7/rPPG/UBFC-rPPG/DATASET_2'
        self.OUTPUT_PATH = '/home/neuroai/Projects/GLCL/h5_dir/UBFC'

        self.TARGET_FPS = 30.0
        self.IMG_SIZE = (128, 128)
        self.CROP_SCALE = 1.2  # 얼굴 영역 확장 비율
        self.DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'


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
        # MTCNN을 메모리에 상주시켜 속도 최적화
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.cfg.DEVICE)

    def get_bbox(self, img_rgb):
        """이미지에서 얼굴 바운딩 박스를 찾아 반환"""
        boxes, _ = self.mtcnn.detect(img_rgb)

        if boxes is None:
            return None

        # 가장 큰 얼굴 선택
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
# 3. Signal Processing Module
# ==========================================
class SignalHandler:
    def __init__(self, target_fps=30.0):
        self.target_fps = target_fps

    def process_ubfc_gt(self, txt_path, n_frames):
        """
        UBFC의 ground_truth.txt 파일을 읽어 리샘플링합니다.
        Format: 1st row=PPG(BVP), 2nd=HR, 3rd=Timestamp
        """
        try:
            raw_data = []
            with open(txt_path, "r") as f:
                for line in f:
                    raw_data.append([float(x) for x in line.split()])

            raw_data = np.array(raw_data)

            # 데이터 파싱
            bvp_raw = raw_data[0]
            hr_raw = raw_data[1]
            timestamps = raw_data[2]

            # 타임스탬프 정규화 (0부터 시작)
            if len(timestamps) > 0:
                timestamps = timestamps - timestamps[0]

            bvp_raw = bvp_raw[:n_frames]
            hr_raw = hr_raw[:n_frames]
            timestamps = timestamps[:n_frames]

            # 보간 (Interpolation) [Image of signal resampling]
            # 비디오 FPS에 맞춰 신호를 재샘플링
            duration = timestamps[-1]
            new_time_axis = np.arange(0, duration, 1.0 / self.target_fps)

            # Numpy interp 사용 (Pandas보다 빠름)
            bvp_interp = np.interp(new_time_axis, timestamps, bvp_raw)
            hr_interp = np.interp(new_time_axis, timestamps, hr_raw)

            return bvp_interp, hr_interp, new_time_axis, timestamps

        except Exception as e:
            print(f"Error processing GT {txt_path}: {e}")
            return None, None, None, None


# ==========================================
# 4. Main Pipeline
# ==========================================
class UBFCPipeline:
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
            subject_dir = os.path.join(self.config.ROOT_PATH, subject)
            if not os.path.isdir(subject_dir): continue

            # 파일 찾기
            vid_files = [f for f in os.listdir(subject_dir) if f.endswith('.avi')]
            gt_file = os.path.join(subject_dir, 'ground_truth.txt')

            if not vid_files or not os.path.exists(gt_file):
                # 파일이 없으면 스킵
                continue

            vid_path = os.path.join(subject_dir, vid_files[0])

            # --- [Step 1] Video Processing ---
            cap = cv2.VideoCapture(vid_path)
            if not cap.isOpened(): continue

            frames_list = []

            # 첫 프레임에서 얼굴 감지 (속도 최적화를 위해 고정 박스 사용)
            ret, first_frame = cap.read()
            if not ret:
                cap.release()
                continue

            bbox = self.face_handler.get_bbox(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))

            # 비디오 처음으로 되감기
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            while True:
                ret, frame = cap.read()
                # [안전장치] 프레임이 없거나 비디오 끝이면 종료
                if not ret or frame is None:
                    break

                # 메모리에서 즉시 크롭 & 리사이즈
                processed = self.face_handler.crop_and_resize(frame, bbox)

                # BGR -> RGB 변환
                frames_list.append(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))

            cap.release()
            np_frames = np.array(frames_list)

            # --- [Step 2] Signal Processing ---
            bvp, hr, timestamps, t_src = self.signal_handler.process_ubfc_gt(gt_file, len(np_frames))

            # --- [Step 3] Data Saving ---
            if bvp is not None and len(np_frames) > 0:
                n_src = min(len(np_frames), len(t_src))
                np_frames = resample_frames(np_frames[:n_src], t_src[:n_src],
                                            np.clip(timestamps, t_src[0], t_src[n_src - 1]))

                # 비디오 프레임 수와 신호 데이터 길이 맞추기 (짧은 쪽 기준)
                min_len = min(len(np_frames), len(bvp))

                output_file = os.path.join(self.config.OUTPUT_PATH, f"{subject}.npz")

                np.savez(output_file,
                         video=np_frames[:min_len],  # (T, 128, 128, 3)
                         wave=bvp[:min_len],  # (T,)
                         hr=hr[:min_len],  # (T,)
                         frame_time=timestamps[:min_len],
                         fs=self.config.TARGET_FPS)


if __name__ == "__main__":
    pipeline = UBFCPipeline()
    pipeline.run()