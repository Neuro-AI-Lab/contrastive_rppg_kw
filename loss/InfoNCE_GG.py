import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------
# 1. Vectorized PSD Calculation
# ------------------------------
class CalculateNormPSD(nn.Module):
    def __init__(self, Fs, high_pass, low_pass):
        super().__init__()
        self.Fs = Fs
        self.high_pass = high_pass
        self.low_pass = low_pass

    def forward(self, x, zero_pad=0):
        """
        Args:
            x: Input signal tensor of shape (Batch_Size, T)
        """
        # 1. Detrend (Center the signal)
        x = x - x.mean(dim=-1, keepdim=True)

        # 2. Zero Padding (optional)
        if zero_pad > 0:
            L = x.shape[-1]
            pad_len = int(zero_pad / 2 * L)
            x = F.pad(x, (pad_len, pad_len), mode='constant', value=0)

        # 3. FFT and PSD Calculation
        # rfft is more efficient for real inputs
        x_fft = torch.fft.rfft(x, dim=-1, norm='forward')
        psd = x_fft.real ** 2 + x_fft.imag ** 2

        # 4. Frequency Masking
        Fn = self.Fs / 2
        freqs = torch.linspace(0, Fn, psd.shape[-1], device=x.device)
        mask = (freqs >= self.high_pass / 60) & (freqs <= self.low_pass / 60)

        psd = psd[..., mask]

        # 5. L1 Normalization (Sum to 1)
        # Clamp denominator to prevent division by zero
        psd_sum = psd.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        psd = psd / psd_sum

        return psd


# ------------------------------
# 2. Vectorized Sampling (No Loops)
# ------------------------------
class ST_sampling_vectorized(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass):
        super().__init__()
        self.delta_t = delta_t
        self.K = K
        self.norm_psd = CalculateNormPSD(Fs, high_pass, low_pass)

    def forward(self, x):
        """
        Args:
            x: Input feature map (B, 1, T) or (B, T)
        Returns:
            psd_all: (B*K, Freq_Bins)
        """
        # Ensure input is (B, T)
        if x.dim() == 3:
            # Assuming we want the last channel or the only channel
            x = x[:, -1, :]

        B, T = x.shape
        K = self.K
        delta_t = self.delta_t
        device = x.device

        # 1. Generate Random Offsets for all samples at once
        # Shape: (B, K) - one random offset per sample per batch
        offsets = torch.randint(0, T - delta_t + 1, (B, K), device=device)

        # 2. Create Gather Indices
        # We want to extract K segments of length delta_t for each item in batch.
        # Base range: 0, 1, ..., delta_t-1
        range_vec = torch.arange(delta_t, device=device).view(1, 1, -1)
        # Add offsets: indices[b, k, t] = offset[b, k] + t
        gather_indices = offsets.unsqueeze(-1) + range_vec  # Shape: (B, K, delta_t)

        # 3. Gather Segments
        # Expand x to (B, 1, T) -> broadcast to (B, K, T) implicitly via gather?
        # No, gather requires matching dims.
        # Expand x to (B, K, T) first.
        x_expanded = x.unsqueeze(1).expand(-1, K, -1)
        segments = torch.gather(x_expanded, 2, gather_indices)  # Shape: (B, K, delta_t)

        # 4. Compute PSD (Flatten batch dims first: B*K)
        segments_flat = segments.view(-1, delta_t)
        psd_all = self.norm_psd(segments_flat)

        return psd_all


# ------------------------------
# 3. Contrastive Loss (InfoNCE)
# ------------------------------
class ContrastLoss_InfoNCE_GG(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass, temperature=0.07):
        super().__init__()
        self.K = K
        self.temperature = temperature
        # Use vectorized sampler
        self.st_sampler = ST_sampling_vectorized(delta_t, K, Fs, high_pass, low_pass)

    def forward(self, model_output):
        B = model_output.shape[0]
        BK = B * self.K

        # 1. Get Samples (Vectorized)
        psd_all = self.st_sampler(model_output)  # [BK, D]

        # 2. Compute Similarity Matrix
        # Normalize -> Dot Product = Cosine Similarity
        psd_norm = F.normalize(psd_all, p=2, dim=-1)
        sim_matrix = torch.matmul(psd_norm, psd_norm.T) / self.temperature

        # Stabilize logits (Subtract max for numerical stability)
        sim_matrix_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_matrix_max.detach()

        # 3. Create Masks
        # Labels: [0, 0, ..., 1, 1, ...] (each ID repeats K times)
        labels = torch.arange(B, device=model_output.device).repeat_interleave(self.K)

        # Positive Mask: Same video ID
        is_same_video = labels.unsqueeze(0) == labels.unsqueeze(1)
        # Self Mask: Diagonal
        mask_self = torch.eye(BK, dtype=torch.bool, device=model_output.device)

        # Valid Positives: Same Video AND Not Self
        mask_pos = is_same_video & ~mask_self

        # 4. InfoNCE Calculation
        exp_logits = torch.exp(sim_matrix)

        # Numerator: Sum of Exponentials of Positives
        pos_sum = (exp_logits * mask_pos).sum(dim=1)

        # Denominator: Sum of Exponentials of All valid pairs (excluding self)
        all_sum = (exp_logits * (~mask_self)).sum(dim=1)

        # Loss = -log( Sum_Pos / Sum_All )
        # Clamp inputs to log to prevent NaN
        log_prob = torch.log(pos_sum.clamp(min=1e-8) / all_sum.clamp(min=1e-8))
        loss = -log_prob.mean()

        return loss, pos_sum.mean(), all_sum.mean()