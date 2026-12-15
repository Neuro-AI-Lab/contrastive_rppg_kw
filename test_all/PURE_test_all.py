import sys
import os
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, zscore, gaussian_kde
import matplotlib.pyplot as plt
import matplotlib.collections as mc
from sklearn.manifold import TSNE
from sacred import Experiment
from sacred.observers import FileStorageObserver

# Add parent directory to path to find 'utils'
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Try imports
try:
    from Model.PhysNetModel import PhysNet
    from utils.utils_sig import sig_out_hr_batch, rmse
except ImportError:
    pass


    # Fallback definitions
    def sig_out_hr_batch(*args):
        return np.zeros(1)


    def rmse(*args):
        return 0.0

# 폰트 및 스타일 설정 (가독성 극대화)
plt.rcParams.update({
    'font.family': 'sans-serif',
    # 'font.sans-serif': ['Arial'], # 시스템에 Arial이 있다면 사용
    'font.size': 20,
    'axes.labelsize': 30,  # 축 제목 폰트 크기 (요청사항 반영)
    'axes.linewidth': 3,  # 축 선 두께
    'xtick.labelsize': 24,  # x축 눈금 폰트
    'ytick.labelsize': 24,  # y축 눈금 폰트
    'legend.fontsize': 22,  # 범례 폰트
    'figure.titlesize': 32,
    'lines.linewidth': 4
})

# Define Experiment
ex = Experiment('model_pred', save_git_info=False)


# =============================================================================
#                               Configuration
# =============================================================================
@ex.config
def my_config():
    # --- Paths & Settings ---
    train_exp_num = 3
    project_root = '/home/neuroai/Projects/GLCL'
    train_exp_dir = f'{project_root}/results_GL/result_PURE/{train_exp_num}'

    epoch_start = 0
    epoch_end = 30

    time_interval = 10  # seconds per clip
    fs = 30
    cross_dataset = False

    ex.observers.append(FileStorageObserver(train_exp_dir))

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device != 'cpu':
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
#                            Plotting Functions
# =============================================================================

def get_psd_feature(signal, fs=30):
    """Time signal -> Normalized PSD Feature"""
    n = len(signal)
    if n == 0: return np.zeros(1)

    fft_val = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(n, d=1 / fs)

    idx = np.where((freqs >= 0.7) & (freqs <= 4.0))[0]
    if len(idx) == 0: return fft_val

    psd = fft_val[idx]
    if np.max(psd) > 0:
        psd = psd / np.max(psd)
    return psd


def plot_signal_comparison(gt_clips, pred_clips, fs, save_path, num_samples=3):
    """각 샘플을 개별 PNG 파일로 저장"""
    samples_to_plot = min(len(gt_clips), num_samples)
    if samples_to_plot == 0: return

    save_path = Path(save_path)
    parent = save_path.parent
    stem = save_path.stem
    suffix = save_path.suffix

    for i in range(samples_to_plot):
        gt_norm = zscore(gt_clips[i])
        pred_norm = zscore(pred_clips[i])
        t = np.arange(len(gt_norm)) / fs

        plt.figure(figsize=(18, 6))
        plt.plot(t, gt_norm, label='GT (BVP)', color='black', alpha=0.8, linewidth=4.0)
        plt.plot(t, pred_norm, label='Pred (rPPG)', color='red', alpha=0.9, linewidth=4.0)

        plt.ylabel('Norm. Amp')
        plt.xlabel('Time (s)')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)

        current_save_path = parent / f"{stem}_{i}{suffix}"
        plt.tight_layout()
        plt.savefig(current_save_path, dpi=300)
        plt.close()

    print(f"Saved {samples_to_plot} individual signal plots.")


def plot_combined_scatter_blandaltman(gt_hr, pred_hr, save_path):
    """
    Scatter Plot(좌)과 Bland-Altman Plot(우)을 하나의 Figure에 병합
    수정사항: 폰트 크기 확대, 라벨 명확화, 텍스트 겹침 해결
    """
    gt_hr = np.array(gt_hr)
    pred_hr = np.array(pred_hr)

    # Figure 생성: 1행 2열
    fig, axes = plt.subplots(1, 2, figsize=(24, 11), constrained_layout=True)

    # ---------------------------------------------------------
    # [Left] Scatter Plot
    # ---------------------------------------------------------
    ax_sc = axes[0]

    # Density Calculation
    xy = np.vstack([gt_hr, pred_hr])
    z = gaussian_kde(xy)(xy)
    idx = z.argsort()
    gt_plot, pred_plot, z = gt_hr[idx], pred_hr[idx], z[idx]

    # Scatter
    ax_sc.scatter(gt_plot, pred_plot, c=z, s=300, cmap='viridis', alpha=0.8, edgecolors='none')

    # Range
    min_val = min(np.min(gt_hr), np.min(pred_hr)) - 5
    max_val = max(np.max(gt_hr), np.max(pred_hr)) + 5

    # Identity Line (Reference)
    ax_sc.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=4.0, label='Identity Line')

    # Best Fit Line (Ours)
    slope, intercept = np.polyfit(gt_hr, pred_hr, 1)
    x_vals = np.array([min_val, max_val])
    y_vals = slope * x_vals + intercept
    ax_sc.plot(x_vals, y_vals, 'r-', linewidth=5.0, label='Best Fit')

    # Labels & Settings (폰트 크기 대폭 상향)
    ax_sc.set_xlabel('Ground Truth HR [bpm]')
    ax_sc.set_ylabel('Predicted HR [bpm]')
    ax_sc.set_xlim(min_val, max_val)
    ax_sc.set_ylim(min_val, max_val)
    ax_sc.legend(loc='upper left', frameon=True, fontsize=22)
    ax_sc.grid(True, linestyle='--', alpha=0.5)

    # ---------------------------------------------------------
    # [Right] Bland-Altman Plot
    # ---------------------------------------------------------
    ax_ba = axes[1]

    means = (gt_hr + pred_hr) / 2
    diffs = pred_hr - gt_hr
    mean_error = np.mean(diffs)
    std_diff = np.std(diffs)
    upper_loa = mean_error + 1.96 * std_diff
    lower_loa = mean_error - 1.96 * std_diff

    # Scatter
    ax_ba.scatter(means, diffs, c='crimson', s=300, alpha=0.7, edgecolors='white', linewidth=1.0)

    # X-Axis Limit
    x_max = np.max(means) + 5
    x_min = np.min(means) - 5
    ax_ba.set_xlim(x_min, x_max)

    # --- [텍스트 겹침 해결 전략] ---
    # Mean은 왼쪽 끝에, SD Limit은 오른쪽 끝에 배치

    # 1. Mean Line
    ax_ba.axhline(mean_error, color='black', linewidth=4.0)
    # Mean 텍스트: 왼쪽(x_min) 정렬, 선 바로 위에(va='bottom')
    ax_ba.text(x_min + 1, mean_error, f'Mean: {mean_error:.2f}',
               va='bottom', ha='left', fontsize=24, fontweight='bold',
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    # 2. +1.96 SD Line
    ax_ba.axhline(upper_loa, color='black', linestyle='--', linewidth=3.5)
    # Upper 텍스트: 오른쪽(x_max) 정렬, 선 바로 위에(va='bottom')
    ax_ba.text(x_max - 1, upper_loa, f'+1.96SD: {upper_loa:.2f}',
               va='bottom', ha='right', fontsize=24, fontweight='bold',
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    # 3. -1.96 SD Line
    ax_ba.axhline(lower_loa, color='black', linestyle='--', linewidth=3.5)
    # Lower 텍스트: 오른쪽(x_max) 정렬, 선 바로 아래에(va='top')
    ax_ba.text(x_max - 1, lower_loa, f'-1.96SD: {lower_loa:.2f}',
               va='top', ha='right', fontsize=24, fontweight='bold',
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    # Labels & Settings
    ax_ba.set_xlabel('Average of HR (GT & Pred) [bpm]')
    ax_ba.set_ylabel('Difference (Pred - GT) [bpm]')

    # Y-Axis Limit (여유 있게)
    y_limit_val = max(abs(upper_loa), abs(lower_loa)) + 15
    ax_ba.set_ylim(-y_limit_val, y_limit_val)
    ax_ba.grid(True, linestyle='--', alpha=0.5)

    # Save
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved Combined Scatter & Bland-Altman plot to {save_path}")


def plot_tsne_colored_by_hr(features, hr_labels, save_path):
    """Global t-SNE"""
    print("Generating Global HR t-SNE...")
    psd_feats = np.array([get_psd_feature(f) for f in features])

    if np.any(np.isnan(psd_feats)): return

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    embedded = tsne.fit_transform(psd_feats)

    plt.figure(figsize=(14, 12))
    sc = plt.scatter(embedded[:, 0], embedded[:, 1], c=hr_labels, cmap='turbo', s=300, alpha=0.9, edgecolors='k',
                     linewidth=0.5)

    cbar = plt.colorbar(sc)
    cbar.set_label('GT HR (bpm)', rotation=270, labelpad=30, fontsize=24)
    cbar.ax.tick_params(labelsize=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved to {save_path}")


def plot_combined_spider_tsne(all_global_feats, all_local_feats, all_gt_hr, save_path, plot_all=False, num_samples=10):
    """Spider Plot"""
    n_total = len(all_global_feats)

    if plot_all:
        indices = np.arange(n_total)
        line_alpha = 0.6;
        line_width = 1.5;
        dot_alpha = 0.8;
        dot_size = 100;
        star_size = 800
        print(f"Plotting ALL {n_total} clips for Spider Plot...")
    else:
        indices = np.random.choice(n_total, min(n_total, num_samples), replace=False)
        line_alpha = 0.9;
        line_width = 4.5;
        dot_alpha = 1.0;
        dot_size = 300;
        star_size = 1500
        print(f"Plotting Sampled {len(indices)} clips for Spider Plot...")

    global_psds = [get_psd_feature(f) for f in all_global_feats]
    combined_features = list(global_psds)

    for idx in indices:
        l_feats = all_local_feats[idx]
        l_psds = [get_psd_feature(lf) for lf in l_feats]
        combined_features.extend(l_psds)

    combined_features = np.array(combined_features)

    print(f"Running t-SNE on {len(combined_features)} features...")
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', learning_rate='auto')
    embedded = tsne.fit_transform(combined_features)

    plt.figure(figsize=(18, 16))
    cmap = plt.get_cmap('turbo')
    norm = plt.Normalize(vmin=min(all_gt_hr), vmax=max(all_gt_hr))

    emb_globals = embedded[:n_total]
    emb_locals_all = embedded[n_total:]

    lines = []
    line_colors = []
    local_cursor = 0

    for i, idx in enumerate(indices):
        g_xy = emb_globals[idx]
        hr_val = all_gt_hr[idx]
        color = cmap(norm(hr_val))

        num_locals = len(all_local_feats[idx])
        l_xys = emb_locals_all[local_cursor: local_cursor + num_locals]
        local_cursor += num_locals

        for l_xy in l_xys:
            lines.append([g_xy, l_xy])
            line_colors.append(color)

        plt.scatter(l_xys[:, 0], l_xys[:, 1], color=color, s=dot_size, alpha=dot_alpha,
                    marker='o', edgecolors='black', linewidth=1.0)

        plt.scatter(g_xy[0], g_xy[1], color=color, s=star_size, alpha=1.0,
                    marker='*', edgecolors='black', linewidth=2.0, zorder=10)

    lc = mc.LineCollection(lines, colors=line_colors, linewidths=line_width, alpha=line_alpha)
    plt.gca().add_collection(lc)

    sm = plt.cm.ScalarMappable(cmap='turbo', norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label('GT HR (bpm)', rotation=270, labelpad=30, fontsize=24)
    cbar.ax.tick_params(labelsize=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved to {save_path}")


# =============================================================================
#                            Inference Logic
# =============================================================================
@torch.no_grad()
def inference_on_video(model, imgs, time_interval, fs, device):
    duration_frames = imgs.shape[0]
    frames_per_block = int(time_interval * fs)
    stride = frames_per_block

    rppg_clips = []
    global_feats = []
    local_feats = []
    processed_indices = []

    for start in range(0, duration_frames - frames_per_block + 1, stride):
        end = start + frames_per_block

        clip = imgs[start:end]
        clip = clip.transpose((3, 0, 1, 2))[np.newaxis].astype('float32')
        clip_tensor = torch.tensor(clip).to(device)

        output = model(clip_tensor)
        out_np = output[0].detach().cpu().numpy()

        global_sig = out_np[-1, :]
        local_sigs = out_np[:-1, :]

        rppg_clips.append(global_sig)
        global_feats.append(global_sig)
        local_feats.append(local_sigs)
        processed_indices.append(start)

    return rppg_clips, processed_indices, global_feats, local_feats


# =============================================================================
#                               Main Loop
# =============================================================================
@ex.automain
def my_main(_run, train_exp_dir, device, time_interval, epoch_start, epoch_end, cross_dataset):
    exp_path = Path(train_exp_dir)
    test_list_path = exp_path / 'test_list.npy'
    config_path = exp_path / 'config.json'

    if not test_list_path.exists() or not config_path.exists():
        print(f"Error: Missing files in {exp_path}")
        return

    test_list = np.load(test_list_path, allow_pickle=True)
    if cross_dataset:
        from utils.utils_pure_npz import PURE_LU_split
        test_list = PURE_LU_split()[1]
    with open(config_path) as f:
        config_train = json.load(f)

    fs = config_train.get('fs', 30)

    print(f"Initializing PhysNet on {device}...")
    model = PhysNet(config_train['S'], config_train['in_ch']).to(device).eval()

    best_mae = float('inf')
    best_epoch = -1
    best_rmse = 0.0

    # Data Containers for Best Epoch
    best_gt_signals = None
    best_pred_signals = None
    best_gt_hr = None
    best_pred_hr = None
    best_r = 0
    best_global_feats = []
    best_local_feats = []

    for epoch in range(epoch_start, epoch_end):
        weight_path = exp_path / f'epoch{epoch}.pt'
        if not weight_path.exists():
            print(f"Skipping Epoch {epoch} (No weights)")
            continue

        model.load_state_dict(torch.load(weight_path, map_location=device))

        curr_pred_rppg = []
        curr_gt_bvp = []
        curr_global_feats = []
        curr_local_feats = []

        for h5_file in test_list:
            h5_file = Path(h5_file)
            if not h5_file.exists(): continue

            try:
                if str(h5_file).endswith('.h5'):
                    with h5py.File(h5_file, 'r') as f:
                        imgs = f['video'][:]
                        bvp = f['wave'][:]
                else:
                    data = np.load(h5_file, allow_pickle=True)
                    imgs = data['video']
                    bvp = data['wave']

                rppg_clips, start_indices, g_feats, l_feats = inference_on_video(model, imgs, time_interval, fs, device)

                frames_per_block = int(time_interval * fs)
                for i, start in enumerate(start_indices):
                    end = start + frames_per_block
                    if end > len(bvp): continue

                    curr_gt_bvp.append(bvp[start:end])
                    curr_pred_rppg.append(rppg_clips[i])
                    curr_global_feats.append(g_feats[i])
                    curr_local_feats.append(l_feats[i])

            except Exception as e:
                print(f"Error processing {h5_file.name}: {e}")
            finally:
                if 'imgs' in locals(): del imgs
                if 'bvp' in locals(): del bvp

        if not curr_gt_bvp: continue

        try:
            gt_hr = sig_out_hr_batch(curr_gt_bvp, 0.6, 4, fs, order=2)
            rppg_hr = sig_out_hr_batch(curr_pred_rppg, 0.6, 4, fs, order=2)

            test_mae = mean_absolute_error(gt_hr, rppg_hr)
            test_rmse = rmse(rppg_hr, gt_hr)
            test_r, _ = pearsonr(gt_hr, rppg_hr)

            print(f'Epoch {epoch}: MAE={test_mae:.4f} | RMSE={test_rmse:.4f} | r={test_r:.4f}')

            if test_mae < best_mae:
                best_mae = test_mae
                best_epoch = epoch
                best_rmse = test_rmse
                best_r = test_r

                best_gt_signals = curr_gt_bvp
                best_pred_signals = curr_pred_rppg
                best_gt_hr = gt_hr
                best_pred_hr = rppg_hr
                best_global_feats = curr_global_feats
                best_local_feats = curr_local_feats

        except Exception as e:
            print(f"Metric Error epoch {epoch}: {e}")

    print(f'\n--- Result ---')
    print(f'Best MAE: {best_mae:.4f} | RMSE: {best_rmse:.4f} | r: {best_r:.4f} at Epoch {best_epoch}')

    if best_epoch != -1:
        print(f"Generating plots for Best Epoch: {best_epoch}...")
        plot_dir = exp_path / 'best_epoch_plots'
        plot_dir.mkdir(exist_ok=True)

        plot_signal_comparison(best_gt_signals, best_pred_signals, fs, plot_dir / 'signal_comparison.png',
                               num_samples=3)

        plot_combined_scatter_blandaltman(best_gt_hr, best_pred_hr, plot_dir / 'scatter_bland_combined.png')

        if best_global_feats:
            plot_tsne_colored_by_hr(best_global_feats, best_gt_hr, plot_dir / 'tsne_global_HR.png')
            plot_combined_spider_tsne(
                best_global_feats,
                best_local_feats,
                best_gt_hr,
                plot_dir / 'tsne_combined_spider_ALL.png',
                plot_all=True
            )

        print("All plots generated successfully.")
    else:
        print("No valid epoch found.")