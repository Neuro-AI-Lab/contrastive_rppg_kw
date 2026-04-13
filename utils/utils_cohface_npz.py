import numpy as np
import os
import h5py
from torch.utils.data import Dataset
# from scipy.fft import fft
# from scipy import signal
# from scipy.signal import butter, filtfilt

def COHFACE_LU_split():
    h5_dir = '/home/neuroai/Projects/GLCL/dataset/COHFACE'

    train_list = []
    val_list = []

    val_subject = [3, 8, 10, 11, 12, 13, 14, 15, 20, 22, 23, 26, 30, 32, 34, 40]

    if not os.path.exists(h5_dir):
        print(f"Error: Directory not found: {h5_dir}")
        return [], []

    all_files = os.listdir(h5_dir)

    for filename in all_files:
        # .npz 파일만 처리 (혹은 .h5면 .h5로 변경)
        if not filename.endswith('.npz') and not filename.endswith('.h5'):
            continue

        try:
            # 파일명 형식: "1_0.npz" -> "_"로 잘라서 앞부분("1")을 가져옴
            subject_id = int(filename.split('_')[0])
            full_path = os.path.join(h5_dir, filename)

            if subject_id in val_subject:
                val_list.append(full_path)
            else:
                train_list.append(full_path)
        except ValueError:
            # 파일명 형식이 "숫자_숫자"가 아닌 경우 스킵
            print(f"Skipping file with unexpected name format: {filename}")
            continue

    print(f"Split Result: Train {len(train_list)} files, Val {len(val_list)} files")
    return train_list, val_list



class COHFACEdataset(Dataset):

    def __init__(self, train_list, T):
        self.train_list = train_list  # list of .h5 file paths for training
        self.T = T # video clip length

    def __len__(self):
        return len(self.train_list)

    def __getitem__(self, idx):
        # get data from npz files, train data do not need label
        imgs = np.load(self.train_list[idx])

        img_length = imgs['video'].shape[0]

        idx_start = np.random.choice(img_length - self.T)
        idx_end = idx_start + self.T

        img_seq = imgs['video'][idx_start:idx_end]
        bvp_seq = imgs['wave'][idx_start:idx_end]

        img_seq = np.transpose(img_seq, (3, 0, 1, 2)).astype(('float32'))
        bvp_seq = bvp_seq.astype('float32')

        return img_seq, bvp_seq