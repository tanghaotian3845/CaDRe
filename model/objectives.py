import torch
import torch.nn.functional as F


def compute_sdm(image_features, text_features, pid, logit_scale, epsilon=1e-8):
    """Similarity Distribution Matching with multiple positives per identity."""
    image_norm = F.normalize(image_features.float(), dim=-1)
    text_norm = F.normalize(text_features.float(), dim=-1)

    scale = logit_scale.float().exp().clamp(max=100.0)
    t2i_cosine_theta = text_norm @ image_norm.t()
    text_proj_image = scale * t2i_cosine_theta
    image_proj_text = text_proj_image.t()

    labels = pid[:, None].eq(pid[None, :]).float()
    labels_distribute = labels / labels.sum(dim=1, keepdim=True).clamp_min(1.0)
    labels_distribute_t = labels.t() / labels.t().sum(dim=1, keepdim=True).clamp_min(1.0)

    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))
    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute_t + epsilon))

    return torch.sum(t2i_loss, dim=1).mean() + torch.sum(i2t_loss, dim=1).mean()
