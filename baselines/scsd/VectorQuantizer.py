import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from einops import rearrange, repeat
except ImportError:
    rearrange = None
    repeat = None

def l2norm(t):
    return F.normalize(t, p = 2, dim = -1)

def ema_inplace(moving_avg, new, decay):
    moving_avg.data.mul_(decay).add_(new, alpha = (1 - decay))

def sample_vectors(samples, num):
    num_samples, device = samples.shape[0], samples.device

    if num_samples >= num:
        indices = torch.randperm(num_samples, device = device)[:num]
    else:
        indices = torch.randint(0, num_samples, (num,), device = device)

    return samples[indices]

def kmeans(samples, num_clusters, num_iters = 10, use_cosine_sim = False):
    dim, dtype, device = samples.shape[-1], samples.dtype, samples.device

    means = sample_vectors(samples, num_clusters)

    for _ in range(num_iters):
        if use_cosine_sim:
            dists = samples @ means.t()
        else:
            if rearrange is not None:
                diffs = rearrange(samples, 'n d -> n () d') \
                        - rearrange(means, 'c d -> () c d')
            else:
                diffs = samples.unsqueeze(1) - means.unsqueeze(0)
            dists = -(diffs ** 2).sum(dim = -1)

        buckets = dists.max(dim = -1).indices

        bins = torch.bincount(buckets, minlength = num_clusters)
        zero_mask = bins == 0
        bins_min_clamped = bins.masked_fill(zero_mask, 1)

        new_means = buckets.new_zeros(num_clusters, dim, dtype = dtype)


        buckets_cpu = buckets.cpu()
        samples_cpu = samples.cpu()
        new_means_cpu = torch.zeros(num_clusters, dim, device='cpu')
        index_cpu = repeat(buckets_cpu, 'n -> n d', d=dim) if repeat is not None else buckets_cpu.unsqueeze(1).expand(-1, dim)
        new_means_cpu.scatter_add_(0, index_cpu, samples_cpu)
        new_means = new_means_cpu.to(samples.device)

        new_means = new_means / bins_min_clamped[..., None]

        if use_cosine_sim:
            new_means = l2norm(new_means)

        means = torch.where(zero_mask[..., None], means, new_means)

    return means, bins


class EmbeddingEMA(nn.Module):
    def __init__(self, num_tokens, codebook_dim, decay=0.99, eps=1e-5, kmeans_init=True, codebook_init_path=''):
        super().__init__()
        self.num_tokens = num_tokens
        self.codebook_dim = codebook_dim
        self.decay = decay
        self.eps = eps

        if codebook_init_path == '':
            if not kmeans_init:
                weight = torch.randn(num_tokens, codebook_dim)
                weight = l2norm(weight)
            else:
                weight = torch.zeros(num_tokens, codebook_dim)
            self.register_buffer('initted', torch.Tensor([not kmeans_init]))
        else:
            codebook_ckpt_weight = torch.load(codebook_init_path, map_location='cpu')
            weight = codebook_ckpt_weight.clone()
            self.register_buffer('initted', torch.Tensor([True]))

        self.weight = nn.Parameter(weight, requires_grad=False)
        self.cluster_size = nn.Parameter(torch.zeros(num_tokens), requires_grad=False)
        self.embed_avg = nn.Parameter(weight.clone(), requires_grad=False)
        self.update = True

    @torch.jit.ignore
    def init_embed_(self, data):
        if self.initted:
            return
        embed, cluster_size = kmeans(data, self.num_tokens, 10, use_cosine_sim = True)
        self.weight.data.copy_(embed)
        self.cluster_size.data.copy_(cluster_size)
        self.initted.data.copy_(torch.Tensor([True]))

    def forward(self, embed_id):
        return F.embedding(embed_id, self.weight)

def norm_ema_inplace(moving_avg, new, decay):
    moving_avg.data.mul_(decay).add_(new, alpha = (1 - decay))
    moving_avg.data.copy_(l2norm(moving_avg.data))

class NormEMAVectorQuantizer(nn.Module):
    def __init__(self, num_embed, embedding_dim, decay=0.99, eps=1e-5, statistic_code_usage=True,
                 kmeans_init=False, codebook_init_path=''):
        super().__init__()
        self.num_tokens = num_embed
        self.codebook_dim = embedding_dim
        self.decay = decay

        self.embedding = EmbeddingEMA(self.num_tokens, self.codebook_dim, decay, eps, kmeans_init, codebook_init_path)

        self.statistic_code_usage = statistic_code_usage
        if statistic_code_usage:
            self.register_buffer('cluster_size', torch.zeros(num_embed))

    def reset_cluster_size(self, device):
        if self.statistic_code_usage:
            self.register_buffer('cluster_size', torch.zeros(self.num_tokens))
            self.cluster_size = self.cluster_size.to(device)

    def forward(self, z):
        z = l2norm(z)
        z_flattened = z.reshape(-1, self.codebook_dim)

        with torch.no_grad():
            self.embedding.init_embed_(z_flattened)

            w = self.embedding.weight
            w_sq = w.pow(2).sum(dim=1)
            n_flat = z_flattened.size(0)
            encoding_indices = torch.empty(n_flat, dtype=torch.long, device=z.device)
            chunk_size = 8192
            for start in range(0, n_flat, chunk_size):
                zf = z_flattened[start:start + chunk_size]
                d_chunk = zf.pow(2).sum(dim=1, keepdim=True) + w_sq - 2.0 * torch.mm(zf, w.t())
                encoding_indices[start:start + chunk_size] = torch.argmin(d_chunk, dim=1)
            z_q = self.embedding(encoding_indices).view(z.shape)

            bins = torch.bincount(encoding_indices, minlength=self.num_tokens).to(z.dtype)

            if not self.training:
                ema_inplace(self.cluster_size, bins, self.decay)

            if self.training and self.embedding.update:
                ema_inplace(self.cluster_size, bins, self.decay)

                zero_mask = (bins == 0)
                bins_safe = bins.masked_fill(zero_mask, 1.)

                embed_sum = torch.zeros(
                    self.num_tokens, self.codebook_dim, device=z.device, dtype=z.dtype
                )
                embed_sum.index_add_(0, encoding_indices, z_flattened)
                embed_normalized = l2norm(embed_sum / bins_safe.unsqueeze(1))

                embed_normalized = torch.where(zero_mask[..., None], self.embedding.weight, embed_normalized)
                norm_ema_inplace(self.embedding.weight, embed_normalized, self.decay)

        loss = F.mse_loss(z_q.detach(), z)

        z_q = z + (z_q - z).detach()

        return z_q, loss, encoding_indices