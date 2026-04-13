import torch
import torch.nn as nn
import torch.nn.functional as F


class CalculateNormPSD(nn.Module):
    def __init__(self, Fs, high_pass, low_pass):
        super().__init__()
        self.Fs = Fs
        self.high_pass = high_pass
        self.low_pass = low_pass

    def forward(self, x, zero_pad=0):
        if x.dim() == 2:
            x = x - x.mean(dim=-1, keepdim=True)
        else:
            raise ValueError("Input shape must be (1, T)")

        if zero_pad > 0:
            L = x.shape[-1]
            pad_len = int(zero_pad / 2 * L)
            x = F.pad(x, (pad_len, pad_len), mode='constant', value=0)

        x_fft = torch.fft.rfft(x, dim=-1, norm='forward')
        psd = x_fft.real ** 2 + x_fft.imag ** 2

        Fn = self.Fs / 2
        freqs = torch.linspace(0, Fn, psd.shape[-1], device=x.device)
        mask = (freqs >= self.high_pass / 60) & (freqs <= self.low_pass / 60)
        psd = psd[..., mask]
        psd = psd / (psd.sum(dim=-1, keepdim=True) + 1e-8)
        return psd

class ST_sampling_per_patch_K(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass):
        super().__init__()
        self.delta_t = delta_t
        self.K = K
        self.norm_psd = CalculateNormPSD(Fs, high_pass, low_pass)

    def forward(self, x):  # x: (B, N, T)
        B, N, T = x.shape
        psd_list = []
        label_info_list = []

        for b in range(B):
            for n in range(N):
                for _ in range(self.K):
                    offset = torch.randint(0, T - self.delta_t + 1, (1,), device=x.device)
                    segment = x[b, n, offset:offset + self.delta_t]
                    psd = self.norm_psd(segment.unsqueeze(0))
                    psd_list.append(psd.squeeze(0))
                    label_info_list.append((b, n))

        psd_all = torch.stack(psd_list)
        labels = torch.tensor(label_info_list, device=x.device)
        return psd_all, labels


class ContrastLoss_InfoNCE_GL(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.st_sampler = ST_sampling_per_patch_K(delta_t, K, Fs, high_pass, low_pass)

    def forward(self, model_output):  # model_output: (B, N, T)
        B, N, T = model_output.shape
        global_vector_idx = N - 1
        psd_all, labels = self.st_sampler(model_output)
        M = psd_all.size(0)

        psd_all = F.normalize(psd_all, dim=-1)
        sim_matrix = torch.matmul(psd_all, psd_all.T) / self.temperature

        video_labels = labels[:, 0]  # 영상 인덱스 (b)
        patch_labels = labels[:, 1]  # 패치 인덱스 (n)

        label_matrix = video_labels.unsqueeze(0) == video_labels.unsqueeze(1)
        mask_self = torch.eye(M, dtype=torch.bool, device=psd_all.device)
        mask_pos = label_matrix & ~mask_self


        inter_video_mask = ~label_matrix
        is_global_mask = (patch_labels == global_vector_idx)
        mask_neg = inter_video_mask & is_global_mask
        exp_logits = torch.exp(sim_matrix)

        denominator_mask = mask_pos | mask_neg

        pos_sum = (exp_logits * mask_pos).sum(dim=1)

        denominator_sum = (exp_logits * denominator_mask).sum(dim=1)

        loss = -torch.log(pos_sum / (denominator_sum + 1e-8)).mean()

        neg_sum = (exp_logits * mask_neg).sum(dim=1)
        return loss, pos_sum.mean(), neg_sum.mean()