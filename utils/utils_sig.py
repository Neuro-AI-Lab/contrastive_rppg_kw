import numpy as np
from scipy.fft import fft
from scipy import signal
from scipy.signal import butter, filtfilt

def butter_bandpass(sig, lowcut, highcut, fs, order=2):
    # butterworth bandpass filter
    
    sig = np.reshape(sig, -1)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    
    y = filtfilt(b, a, sig)
    return y

def butter_bandpass_batch(sig_list, lowcut, highcut, fs, order=2):
    # butterworth bandpass filter (batch version)
    # signals are in the sig_list

    y_list = []
    
    for sig in sig_list:
        sig = np.reshape(sig, -1)
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        y = filtfilt(b, a, sig)
        y_list.append(y)
    return np.array(y_list)


def hr_fft(sig, fs, harmonics_removal=True):
    # get heart rate by FFT with Zero-Padding
    # High Resolution Version

    sig = sig.reshape(-1)
    sig = sig * signal.windows.hann(sig.shape[0])

    # [수정 1] Zero-Padding 적용 (N=4096)
    # 300개 데이터를 4096개로 늘려서 FFT 수행 -> 해상도 0.44 BPM
    N_pad = 2048
    sig_f = np.abs(fft(sig, n=N_pad))

    # [수정 2] 인덱스 계산 시 N_pad 기준 사용
    low_idx = np.round(0.6 / fs * N_pad).astype('int')
    high_idx = np.round(4 / fs * N_pad).astype('int')

    sig_f_original = sig_f.copy()
    sig_f[:low_idx] = 0
    sig_f[high_idx:] = 0

    peak_idx, _ = signal.find_peaks(sig_f)

    # Peak가 없을 경우 예외처리
    if len(peak_idx) == 0:
        return 0, sig_f_original, []

    sort_idx = np.argsort(sig_f[peak_idx])
    sort_idx = sort_idx[::-1]

    peak_idx1 = peak_idx[sort_idx[0]]
    # 두 번째 피크가 없으면 첫 번째 피크만 사용
    if len(sort_idx) > 1:
        peak_idx2 = peak_idx[sort_idx[1]]
    else:
        peak_idx2 = peak_idx1

    # [수정 3] 주파수 변환 시 분모를 N_pad로 변경
    f_hr1 = peak_idx1 / N_pad * fs
    hr1 = f_hr1 * 60

    f_hr2 = peak_idx2 / N_pad * fs
    hr2 = f_hr2 * 60

    if harmonics_removal and len(sort_idx) > 1:
        if np.abs(hr1 - 2 * hr2) < 10:
            hr = hr2
        else:
            hr = hr1
    else:
        hr = hr1

    x_hr = np.arange(len(sig_f)) / N_pad * fs * 60
    return hr, sig_f_original, x_hr

# def hr_fft(sig, fs, harmonics_removal=True):
#     # get heart rate by FFT
#     # return both heart rate and PSD
#
#     sig = sig.reshape(-1)
#     sig = sig * signal.windows.hann(sig.shape[0])
#     sig_f = np.abs(fft(sig))
#     low_idx = np.round(0.6 / fs * sig.shape[0]).astype('int')
#     high_idx = np.round(4 / fs * sig.shape[0]).astype('int')
#     sig_f_original = sig_f.copy()
#
#     sig_f[:low_idx] = 0
#     sig_f[high_idx:] = 0
#
#     peak_idx, _ = signal.find_peaks(sig_f)
#     sort_idx = np.argsort(sig_f[peak_idx])
#     sort_idx = sort_idx[::-1]
#
#     peak_idx1 = peak_idx[sort_idx[0]]
#     peak_idx2 = peak_idx[sort_idx[1]]
#
#     f_hr1 = peak_idx1 / sig.shape[0] * fs
#     hr1 = f_hr1 * 60
#
#     f_hr2 = peak_idx2 / sig.shape[0] * fs
#     hr2 = f_hr2 * 60
#     if harmonics_removal:
#         if np.abs(hr1-2*hr2)<10:
#             hr = hr2
#         else:
#             hr = hr1
#     else:
#         hr = hr1
#
#     x_hr = np.arange(len(sig))/len(sig)*fs*60
#     return hr, sig_f_original, x_hr


def hr_fft_batch(sig_list, fs, harmonics_removal=True):
    # Batch version with Zero-Padding

    hr_list = []
    # [수정 1] Zero-Padding 길이 설정
    N_pad = 2048

    for sig in sig_list:
        sig = sig.reshape(-1)
        sig = sig * signal.windows.hann(sig.shape[0])

        # [수정 2] FFT with padding
        sig_f = np.abs(fft(sig, n=N_pad))

        # [수정 3] 인덱스 및 주파수 계산 기준 변경 (sig.shape[0] -> N_pad)
        low_idx = np.round(0.6 / fs * N_pad).astype('int')
        high_idx = np.round(4 / fs * N_pad).astype('int')

        sig_f[:low_idx] = 0
        sig_f[high_idx:] = 0

        peak_idx, _ = signal.find_peaks(sig_f)

        if len(peak_idx) == 0:
            hr_list.append(0)
            continue

        sort_idx = np.argsort(sig_f[peak_idx])
        sort_idx = sort_idx[::-1]

        peak_idx1 = peak_idx[sort_idx[0]]

        if len(sort_idx) > 1:
            peak_idx2 = peak_idx[sort_idx[1]]
        else:
            peak_idx2 = peak_idx1

        # [수정 4] 분모를 N_pad로!
        f_hr1 = peak_idx1 / N_pad * fs
        hr1 = f_hr1 * 60

        f_hr2 = peak_idx2 / N_pad * fs
        hr2 = f_hr2 * 60

        if harmonics_removal and len(sort_idx) > 1:
            if np.abs(hr1 - 2 * hr2) < 10:
                hr = hr2
            else:
                hr = hr1
        else:
            hr = hr1

        hr_list.append(hr)
    return np.array(hr_list)

# def hr_fft_batch(sig_list, fs, harmonics_removal=True):
#     # get heart rate by FFT (batch version)
#     # return both heart rate and PSD
#
#     hr_list = []
#     for sig in sig_list:
#         sig = sig.reshape(-1)
#         sig = sig * signal.windows.hann(sig.shape[0])
#         sig_f = np.abs(fft(sig))
#         low_idx = np.round(0.6 / fs * sig.shape[0]).astype('int')
#         high_idx = np.round(4 / fs * sig.shape[0]).astype('int')
#         sig_f_original = sig_f.copy()
#
#         sig_f[:low_idx] = 0
#         sig_f[high_idx:] = 0
#
#         peak_idx, _ = signal.find_peaks(sig_f)
#         sort_idx = np.argsort(sig_f[peak_idx])
#         sort_idx = sort_idx[::-1]
#
#         peak_idx1 = peak_idx[sort_idx[0]]
#         peak_idx2 = peak_idx[sort_idx[1]]
#
#         f_hr1 = peak_idx1 / sig.shape[0] * fs
#         hr1 = f_hr1 * 60
#
#         f_hr2 = peak_idx2 / sig.shape[0] * fs
#         hr2 = f_hr2 * 60
#         if harmonics_removal:
#             if np.abs(hr1-2*hr2)<10:
#                 hr = hr2
#             else:
#                 hr = hr1
#         else:
#             hr = hr1
#
#         # x_hr = np.arange(len(sig))/len(sig)*fs*60
#         hr_list.append(hr)
#     return np.array(hr_list)

def normalize(x):
    return (x-x.mean())/x.std()


def sig_out_hr_batch(sig_list, lowcut, highcut, fs, order=2):
    bvp_filter = butter_bandpass_batch(sig_list, lowcut, highcut, fs, order)
    hr = hr_fft_batch(bvp_filter, fs, harmonics_removal=False)
    return hr


def rmse(l1, l2):
    return np.sqrt(np.mean((l1-l2)**2))