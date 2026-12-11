import logging

import torch
import torch.nn.functional as F
from prettytable import PrettyTable


def rank(similarity, q_pids, g_pids, max_rank=10, get_mAP=True):
    if get_mAP:
        indices = torch.argsort(similarity, dim=1, descending=True)
    else:
        # acclerate sort with topk
        _, indices = torch.topk(
            similarity, k=max_rank, dim=1, largest=True, sorted=True
        )  # q * topk
    pred_labels = g_pids[indices.cpu()]  # q * k
    matches = pred_labels.eq(q_pids.view(-1, 1))  # q * k

    all_cmc = matches[:, :max_rank].cumsum(1)  # cumulative sum
    all_cmc[all_cmc > 1] = 1
    all_cmc = all_cmc.float().mean(0) * 100

    if not get_mAP:
        return all_cmc, indices

    num_rel = matches.sum(1)  # q
    tmp_cmc = matches.cumsum(1)  # q * k

    inp = [tmp_cmc[i][match_row.nonzero()[-1]] / (match_row.nonzero()[-1] + 1.) for i, match_row in enumerate(matches)]
    mINP = torch.cat(inp).mean() * 100

    tmp_cmc = [tmp_cmc[:, i] / (i + 1.0) for i in range(tmp_cmc.shape[1])]
    tmp_cmc = torch.stack(tmp_cmc, 1) * matches
    AP = tmp_cmc.sum(1) / num_rel  # q
    mAP = AP.mean() * 100

    return all_cmc, mAP, mINP, indices


def get_metrics(similarity, qids, gids, n_, retur_indices=False):
    t2i_cmc, t2i_mAP, t2i_mINP, indices = rank(similarity=similarity, q_pids=qids, g_pids=gids, max_rank=10, get_mAP=True)
    t2i_cmc, t2i_mAP, t2i_mINP = t2i_cmc.numpy(), t2i_mAP.numpy(), t2i_mINP.numpy()
    row = [n_, t2i_cmc[0], t2i_cmc[4], t2i_cmc[9], t2i_mAP, t2i_mINP, t2i_cmc[0] + t2i_cmc[4] + t2i_cmc[9]]
    if retur_indices:
        return row, indices
    return row


class Evaluator():
    """Ranks gallery images by 0.5 * cos(GRE) + 0.5 * cos(TRE)."""

    def __init__(self, img_loader, txt_loader):
        self.img_loader = img_loader  # gallery
        self.txt_loader = txt_loader  # query
        self.logger = logging.getLogger("CaDRe.eval")

    def _compute_embedding(self, model):
        """One forward per batch yields both readouts."""
        model = model.eval()

        qids, gids, q_gre, q_tre, g_gre, g_tre = [], [], [], [], [], []
        # text
        for pid, caption in self.txt_loader:
            with torch.no_grad():
                gre, tre = model.encode_text(caption)
            qids.append(pid.view(-1))  # flatten
            q_gre.append(gre.cpu())
            q_tre.append(tre.cpu())

        # image
        for pid, img in self.img_loader:
            with torch.no_grad():
                gre, tre = model.encode_image(img)
            gids.append(pid.view(-1))  # flatten
            g_gre.append(gre.cpu())
            g_tre.append(tre.cpu())

        return (torch.cat(q_gre).float(), torch.cat(q_tre).float(),
                torch.cat(g_gre).float(), torch.cat(g_tre).float(),
                torch.cat(qids), torch.cat(gids))

    def eval(self, model, i2t_metric=False):
        q_gre, q_tre, g_gre, g_tre, qids, gids = self._compute_embedding(model)
        # GRE is L2-normalised inside the backbone already.
        sims_gre = q_gre @ g_gre.t()
        sims_tre = F.normalize(q_tre, p=2, dim=1) @ F.normalize(g_tre, p=2, dim=1).t()

        sims_dict = {
            'GRE': sims_gre,
            'TRE': sims_tre,
            'GRE+TRE': 0.5 * sims_gre + 0.5 * sims_tre,
        }

        table = PrettyTable(["task", "R1", "R5", "R10", "mAP", "mINP", "rSum"])

        for key in sims_dict.keys():
            sims = sims_dict[key]
            rs = get_metrics(sims, qids, gids, f'{key}-t2i', False)
            table.add_row(rs)
            if i2t_metric:
                i2t_cmc, i2t_mAP, i2t_mINP, _ = rank(similarity=sims.t(), q_pids=gids, g_pids=qids, max_rank=10, get_mAP=True)
                i2t_cmc, i2t_mAP, i2t_mINP = i2t_cmc.numpy(), i2t_mAP.numpy(), i2t_mINP.numpy()
                table.add_row(['i2t', i2t_cmc[0], i2t_cmc[4], i2t_cmc[9], i2t_mAP, i2t_mINP, i2t_cmc[0] + i2t_cmc[4] + i2t_cmc[9]])

        for name in ("R1", "R5", "R10", "mAP", "mINP", "rSum"):
            table.custom_format[name] = lambda f, v: f"{v:.2f}"
        self.logger.info('\n' + str(table))

        return rs[1]
