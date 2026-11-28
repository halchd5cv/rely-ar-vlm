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

# Pure non-fashion scene/body confounder prototypes (strictly disjoint from Near-OOD fashion items)
SCENE_CONFOUNDER_PROMPTS = [
    "a photo of a person standing outdoors",
    "a portrait of a human face",
    "a closeup of a human hand and fingers",
    "a photo of a busy city street and sidewalk",
    "a photo of an indoor room wall and furniture",
    "a photo of a wooden table surface",
    "a photo of outdoor grass, trees, and sunlight",
    "a photo of a person walking in a park",
    "a photo of a dim indoor studio shadow",
    "a photo of a museum display case",
    "a photo of a person's arm and shoulder",
    "a photo of asphalt pavement and concrete",
]


def sample_hypersphere_cci(emb_fg, scene_embeds, eta_min=0.15, eta_max=0.40):
    """Language-Guided Counterfactual Context Intervention (LG-CCI) on the CLIP hypersphere.

        e_mix = unit( (1 - eta) * e_fg + eta * e_scene ),   eta ~ Uniform(eta_min, eta_max)

    Constructs manifold-preserving cluttered embeddings without pixel copy-paste artifacts
    and without Near-OOD fashion donor contamination.
    """
    bsz = emb_fg.shape[0]
    idx = torch.randint(0, scene_embeds.shape[0], (bsz,), device=emb_fg.device)
    e_scene = scene_embeds[idx]
    eta = torch.empty((bsz, 1), device=emb_fg.device, dtype=emb_fg.dtype).uniform_(eta_min, eta_max)
    e_mix = F.normalize((1.0 - eta) * emb_fg + eta * e_scene, dim=-1)
    return e_mix, e_scene


def lg_cci_loss(adapter, emb_fg, targets, scene_embeds, text_embeds, offsets, known_dim, eta_min=0.15, eta_max=0.40):
    """Compute LG-CCI invariance + scene neutralization + known-vs-other margin loss."""
    e_mix, e_scene = sample_hypersphere_cci(emb_fg, scene_embeds, eta_min=eta_min, eta_max=eta_max)
    with torch.no_grad():
        h_fg_target = adapter(emb_fg)
    z_mix_all, h_mix = adapter.category_logits(e_mix, text_embeds, offsets)
    z_scene_all, _ = adapter.category_logits(e_scene, text_embeds, offsets)

    # 1. Project out scene/body confounder subspace so h_mix aligns with clean h_fg
    l_inv = causal_invariance_loss(h_fg_target, h_mix)
    # 2. Pure scene/body confounders must not activate any specific product class
    l_scene_ent = counterfactual_entropy_loss(z_scene_all[:, :known_dim])
    # 3. Preserve known-class accuracy and prevent 'other' ('a person without...') from dominating e_mix
    l_mix_ce = F.cross_entropy(z_mix_all[:, :known_dim], targets)
    other_idx = known_dim
    l_not_other = torch.mean(F.relu(z_mix_all[:, other_idx] - torch.logsumexp(z_mix_all[:, :known_dim], dim=-1) + 1.0))
    return l_inv + 0.25 * l_scene_ent + 0.25 * l_mix_ce + 0.15 * l_not_other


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


def relative_ood_energy_loss(
    logits_id,
    logits_id_other,
    logits_ood,
    logits_ood_other,
    m_id=0.04,
    m_ood=-0.01,
    ref_scale=100.0,
):
    """Scale-invariant relative energy margin loss against the 'other' reference prompt.

        Delta_E(x) = (logsumexp_k(z_k(x)) - z_other(x)) / ref_scale
        L_ood_rel  = E_id[max(0, m_id - Delta_E)^2] + E_ood[max(0, Delta_E - m_ood)^2]

    Unlike absolute energy thresholds (which collapse visual-text cosine norms when
    logit_scale ~ 100), this loss only widens the known-vs-other gap in cosine-equivalent
    units while preserving zero-shot embedding geometry.
    """
    scale = max(float(ref_scale), 1e-6)
    loss = logits_id.new_tensor(0.0)
    if logits_id.numel() > 0:
        delta_id = (torch.logsumexp(logits_id, dim=-1) - logits_id_other) / scale
        loss = loss + torch.mean(F.relu(float(m_id) - delta_id) ** 2)
    if logits_ood.numel() > 0:
        delta_ood = (torch.logsumexp(logits_ood, dim=-1) - logits_ood_other) / scale
        loss = loss + torch.mean(F.relu(delta_ood - float(m_ood)) ** 2)
    return loss


def anchor_preservation_loss(emb_adapted, emb_zs):
    """Zero-shot semantic anchor regularizer preventing studio-domain drift.

        L_anchor = mean( 1 - cos(f_theta(e_full), e_full) )
    """
    cos_sim = torch.clamp(torch.sum(emb_adapted * emb_zs.detach(), dim=-1), -1.0, 1.0)
    return torch.mean(1.0 - cos_sim)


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
    ood_mode="abs",
    logits_other_full=None,
    m_rel_id=0.04,
    m_rel_ood=-0.01,
    ref_scale=100.0,
    emb_zs_full=None,
    lambda_anchor=0.0,
):
    """Compute composite Causal-GLA loss and return (total_loss, components_dict)."""
    known_mask = is_known.bool()
    ood_mask = ~known_mask

    l_gla = logits_fg.new_tensor(0.0)
    l_inv = logits_fg.new_tensor(0.0)
    l_cf = logits_fg.new_tensor(0.0)
    l_ood = logits_fg.new_tensor(0.0)
    l_anchor = logits_fg.new_tensor(0.0)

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
        if lambda_anchor > 0.0 and emb_zs_full is not None:
            l_anchor = anchor_preservation_loss(emb_full[known_mask], emb_zs_full[known_mask])

    if lambda_ood > 0.0 and (known_mask.any() or ood_mask.any()):
        if ood_mode == "relative" and logits_other_full is not None:
            l_ood = relative_ood_energy_loss(
                logits_full[known_mask] if known_mask.any() else logits_full[:0],
                logits_other_full[known_mask] if known_mask.any() else logits_other_full[:0],
                logits_full[ood_mask] if ood_mask.any() else logits_full[:0],
                logits_other_full[ood_mask] if ood_mask.any() else logits_other_full[:0],
                m_id=m_rel_id,
                m_ood=m_rel_ood,
                ref_scale=ref_scale,
            )
        else:
            l_ood = ood_energy_margin_loss(
                logits_full[known_mask] if known_mask.any() else logits_full[:0],
                logits_full[ood_mask] if ood_mask.any() else logits_full[:0],
                m_in=m_in,
                m_out=m_out,
            )

    total = (
        l_gla
        + float(lambda_inv) * l_inv
        + float(lambda_cf) * l_cf
        + float(lambda_ood) * l_ood
        + float(lambda_anchor) * l_anchor
    )
    parts = {
        "total": float(total.detach().item()),
        "gla": float(l_gla.detach().item()),
        "inv": float(l_inv.detach().item()),
        "cf": float(l_cf.detach().item()),
        "ood": float(l_ood.detach().item()),
        "anchor": float(l_anchor.detach().item()),
    }
    return total, parts
