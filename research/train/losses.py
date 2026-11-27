"""Causal-GLA Composite Losses (PyTorch).

Composite Objective:
    L = L_GLA(z_fg, y; pi_src)
        + lambda_inv * ||sg(f_theta(e_fg)) - f_theta(e_full)||_2^2
        + lambda_cf  * KL(U || softmax(z_ctx))
        + lambda_ood * L_energy(z_id, z_ood)

Every term has an explicit ablation weight (set lambda_* = 0 to disable).
"""
import torch
import torch.nn.functional as F


def gla_cross_entropy(logits_known, targets, log_prior_src=None, gamma_src=1.0):
    """Generalized Logit Adjustment (GLA) training cross-entropy loss.

    Adding +gamma_src * log(pi_src) during training aligns the learned posterior
    with the balanced Bayes-optimal boundary when source class counts are skewed.
    """
    adj = logits_known
    if log_prior_src is not None and gamma_src != 0.0:
        adj = adj + float(gamma_src) * log_prior_src.unsqueeze(0)
    return F.cross_entropy(adj, targets)


def causal_invariance_loss(emb_fg, emb_full):
    """Distill foreground-invariant representation into single-view full-image branch.

        L_inv = mean( ||sg(f_theta(e_fg)) - f_theta(e_full)||_2^2 )

    Stop-gradient on the clean foreground target prevents collapsing both views
    toward noisy background features.
    """
    diff = emb_fg.detach() - emb_full
    return torch.mean(torch.sum(diff * diff, dim=-1))


def counterfactual_entropy_loss(logits_ctx):
    """Maximize predictive entropy on foreground-erased counterfactual background views.

        L_cf = KL( U || softmax(z_ctx) ) = -mean_k log_softmax(z_ctx)_k - log(K)

    Forces the adapter to assign uniform probability across product categories when
    only human/scene context is visible.
    """
    log_probs = F.log_softmax(logits_ctx, dim=-1)
    k = logits_ctx.shape[-1]
    return -torch.mean(torch.mean(log_probs, dim=-1)) - torch.log(torch.tensor(float(k), device=logits_ctx.device))


def ood_energy_margin_loss(logits_id, logits_ood, m_in=-6.0, m_out=-2.0):
    """Squared-hinge energy margin regularization separating Known vs Near-OOD.

    Free energy E(x) = -logsumexp_k(z_k). Known samples are pushed below m_in;
    OOD samples are pushed above m_out.
    """
    loss = logits_id.new_tensor(0.0)
    if logits_id.numel() > 0:
        e_in = -torch.logsumexp(logits_id, dim=-1)
        loss = loss + torch.mean(F.relu(e_in - float(m_in)) ** 2)
    if logits_ood.numel() > 0:
        e_out = -torch.logsumexp(logits_ood, dim=-1)
        loss = loss + torch.mean(F.relu(float(m_out) - e_out) ** 2)
    return loss


def causal_gla_total_loss(
    logits_fg,
    logits_full,
    logits_ctx,
    emb_fg,
    emb_full,
    targets,
    is_known,
    log_prior_src=None,
    gamma_src=1.0,
    lambda_inv=1.0,
    lambda_cf=0.25,
    lambda_ood=0.1,
    m_in=-6.0,
    m_out=-2.0,
):
    """Compute composite Causal-GLA loss and return (total_loss, components_dict)."""
    known_mask = is_known.bool()
    ood_mask = ~known_mask

    l_gla = logits_fg.new_tensor(0.0)
    l_inv = logits_fg.new_tensor(0.0)
    l_cf = logits_fg.new_tensor(0.0)
    l_ood = logits_fg.new_tensor(0.0)

    if known_mask.any():
        l_gla = gla_cross_entropy(logits_fg[known_mask], targets[known_mask], log_prior_src, gamma_src=gamma_src)
        # Also supervise full-view directly with small weight for stability
        l_gla = 0.7 * l_gla + 0.3 * gla_cross_entropy(
            logits_full[known_mask], targets[known_mask], log_prior_src, gamma_src=gamma_src
        )
        if lambda_inv > 0.0:
            l_inv = causal_invariance_loss(emb_fg[known_mask], emb_full[known_mask])
        if lambda_cf > 0.0:
            l_cf = counterfactual_entropy_loss(logits_ctx[known_mask])

    if lambda_ood > 0.0 and (known_mask.any() or ood_mask.any()):
        l_ood = ood_energy_margin_loss(
            logits_full[known_mask] if known_mask.any() else logits_full[:0],
            logits_full[ood_mask] if ood_mask.any() else logits_full[:0],
            m_in=m_in,
            m_out=m_out,
        )

    total = l_gla + float(lambda_inv) * l_inv + float(lambda_cf) * l_cf + float(lambda_ood) * l_ood
    parts = {
        "total": float(total.detach().item()),
        "gla": float(l_gla.detach().item()),
        "inv": float(l_inv.detach().item()),
        "cf": float(l_cf.detach().item()),
        "ood": float(l_ood.detach().item()),
    }
    return total, parts
