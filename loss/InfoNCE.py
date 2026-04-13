import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------
# Refactored: Vectorized PSD Calculation
# ---------------------------------------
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

        # 2. Zero Padding (if requested)
        if zero_pad > 0:
            L = x.shape[-1]
            pad_len = int(zero_pad / 2 * L)
            x = F.pad(x, (pad_len, pad_len), mode='constant', value=0)

        # 3. FFT and PSD Calculation
        # rfft is efficient for real-valued inputs
        x_fft = torch.fft.rfft(x, dim=-1, norm='forward')
        psd = x_fft.real ** 2 + x_fft.imag ** 2

        # 4. Frequency Masking
        Fn = self.Fs / 2
        freqs = torch.linspace(0, Fn, psd.shape[-1], device=x.device)
        mask = (freqs >= self.high_pass / 60) & (freqs <= self.low_pass / 60)

        psd = psd[..., mask]

        # 5. L1 Normalization
        # Clamp denominator to prevent division by zero
        psd = psd / (psd.sum(dim=-1, keepdim=True).clamp(min=1e-8))

        return psd


# ---------------------------------------
# Refactored: Vectorized Sampling (No Loops)
# ---------------------------------------
class ST_sampling_vectorized(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass):
        super().__init__()
        self.delta_t = delta_t
        self.K = K
        self.norm_psd = CalculateNormPSD(Fs, high_pass, low_pass)

    def forward(self, x):
        """
        Vectorized sampling logic.
        Args:
            x: (B, N, T)
        Returns:
            psd_all: (B*N*K, Freq_Bins)
            labels: (B*N*K,) -> Video Batch Index
        """
        B, N, T = x.shape
        K = self.K
        delta_t = self.delta_t
        device = x.device

        # 1. Flatten Input to (B*N, T)
        x_flat = x.view(-1, T)  # Shape: (Total_Patches, T)

        # 2. Generate Random Offsets
        # Shape: (Total_Patches, K)
        offsets = torch.randint(0, T - delta_t + 1, (B * N, K), device=device)

        # 3. Create Gather Indices
        # We need to broadcast offsets to shape (B*N, K, delta_t)
        # Base range: 0, 1, ..., delta_t-1
        range_vec = torch.arange(delta_t, device=device).view(1, 1, -1)
        # Add offsets: indices[i, j, t] = offset[i, j] + t
        gather_indices = offsets.unsqueeze(-1) + range_vec

        # 4. Gather Segments
        # Expand input to (B*N, 1, T) to broadcast against K dimension
        x_expanded = x_flat.unsqueeze(1).expand(-1, K, -1)
        segments = torch.gather(x_expanded, 2, gather_indices)  # Shape: (B*N, K, delta_t)

        # 5. Compute PSD (Flatten to B*N*K)
        segments_flat = segments.view(-1, delta_t)
        psd_all = self.norm_psd(segments_flat)

        # 6. Create Labels (Video ID)
        # We need labels like [0, 0, ..., 1, 1, ...]
        # Each video (b) has N patches, and each patch has K samples -> N*K samples per video
        labels = torch.arange(B, device=device).view(B, 1).expand(B, N * K).reshape(-1)

        return psd_all, labels


# ---------------------------------------
# Refactored: Contrastive Loss (InfoNCE)
# ---------------------------------------
class ContrastLoss_InfoNCE_GL(nn.Module):
    def __init__(self, delta_t, K, Fs, high_pass, low_pass, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.st_sampler = ST_sampling_vectorized(delta_t, K, Fs, high_pass, low_pass)

    def forward(self, model_output):
        # 1. Get Samples (Vectorized)
        psd_all, labels = self.st_sampler(model_output)
        M = psd_all.size(0)

        # 2. Compute Similarity Matrix
        # Normalize vectors to unit length -> Dot product becomes Cosine Similarity
        psd_norm = F.normalize(psd_all, p=2, dim=-1)
        sim_matrix = torch.matmul(psd_norm, psd_norm.T) / self.temperature

        # Stabilize logits (Subtract max for numerical stability)
        sim_matrix_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_matrix_max.detach()

        # 3. Define Masks
        # Positive Mask: Samples from the SAME video
        is_same_video = labels.unsqueeze(0) == labels.unsqueeze(1)
        # Self Mask: Diagonal elements
        mask_self = torch.eye(M, dtype=torch.bool, device=model_output.device)

        # Valid Positives: Same Video AND Not Self
        mask_pos = is_same_video & ~mask_self
        # Negatives: Different Video
        mask_neg = ~is_same_video

        # 4. InfoNCE Calculation
        exp_logits = torch.exp(sim_matrix)

        # Sum of Positives (Numerator part)
        pos_sum = (exp_logits * mask_pos).sum(dim=1)

        # Sum of All (Denominator part = Pos + Neg)
        # Note: We exclude self-similarity from the denominator usually
        all_sum = (exp_logits * (~mask_self)).sum(dim=1)

        # Loss = -log( Sum_Pos / Sum_All )
        # Clamp for safety against log(0)
        loss = -torch.log(pos_sum.clamp(min=1e-8) / all_sum.clamp(min=1e-8)).mean()

        # 5. Return stats for logging
        # Calculate mean positive/negative score for monitoring
        neg_sum = (exp_logits * mask_neg).sum(dim=1)

        return loss, pos_sum.mean(), neg_sum.mean()