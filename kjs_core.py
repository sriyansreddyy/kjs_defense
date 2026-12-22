from __future__ import annotations

import contextlib
import inspect
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KJSConfig:
    semantic_layers: tuple[int, ...] = (8, 9, 10, 11)

    huber_c_delta: float = 1.6
    huber_eta: float = 4.0
    huber_c_eff: float = 2.5
    huber_cap_min: float = 0.02
    huber_cap_max: float = 0.25
    huber_iters: int = 3

    num_mask_views: int = 8
    mask_views_per_bucket: int = 3
    view_stride: int = 5
    view_huber_delta: float = 1.0
    view_huber_iters: int = 3

    adv_steps: int = 2
    adv_init_mag: float = 0.05
    adv_lr: float = 0.08
    adv_tok_eps: float = 0.14
    adv_max_tok_norm: float = 0.90
    train_mask_min: float = 0.20
    train_mask_max: float = 0.45

    lambda_cov: float = 0.01
    lambda_adv: float = 1.0
    lambda_adv_kl: float = 0.30
    lambda_mask: float = 0.80
    lambda_mask_kl: float = 0.30
    lambda_aux: float = 0.15

    depth_weights: tuple[float, float, float] = (0.10, 0.20, 0.70)
    base_temp: float = 1.0


class KJSBertSelfAttention(nn.Module):
    def __init__(self, orig_self_attn: nn.Module, cfg: KJSConfig):
        super().__init__()
        self.orig = orig_self_attn
        self.cfg = cfg

        sig = inspect.signature(orig_self_attn.forward)
        self.always_returns_tuple2 = "output_attentions" not in sig.parameters

        self.num_attention_heads = orig_self_attn.num_attention_heads
        self.attention_head_size = orig_self_attn.attention_head_size
        self.all_head_size = orig_self_attn.all_head_size
        self.scaling = 1.0 / math.sqrt(self.attention_head_size)

        self.huber_enabled: bool = True
        self.last_cov_loss: Optional[torch.Tensor] = None

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*new_shape).permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        past_key_value=None,
        output_attentions: bool = False,
        **kwargs,
    ):
        if encoder_hidden_states is not None:
            return self.orig(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                **kwargs,
            )

        B, S, _ = hidden_states.shape
        q = self._transpose_for_scores(self.orig.query(hidden_states))
        k = self._transpose_for_scores(self.orig.key(hidden_states))
        v = self._transpose_for_scores(self.orig.value(hidden_states))

        if (not self.training) and (not output_attentions) and (head_mask is None) and (S > 1):
            self.last_cov_loss = None
            q_cls = q[:, :, :1, :]
            q_rest = q[:, :, 1:, :]
            m_cls = attention_mask[:, :, :1, :] if (attention_mask is not None and attention_mask.ndim == 4 and attention_mask.shape[-2] > 1) else attention_mask
            m_rest = attention_mask[:, :, 1:, :] if (attention_mask is not None and attention_mask.ndim == 4 and attention_mask.shape[-2] > 1) else attention_mask
            if m_rest is not None and m_rest.is_floating_point() and m_rest.dtype != q_rest.dtype:
                m_rest = m_rest.to(q_rest.dtype)

            ctx_rest = F.scaled_dot_product_attention(q_rest, k, v, attn_mask=m_rest, dropout_p=0.0, scale=self.scaling)

            scores_cls = torch.matmul(q_cls, k.transpose(-1, -2)) * self.scaling
            if m_cls is not None:
                if m_cls.dtype == torch.bool:
                    scores_cls = scores_cls.masked_fill(~m_cls, -1e4)
                else:
                    scores_cls = scores_cls + m_cls
            a_cls = F.softmax(scores_cls.float(), dim=-1).squeeze(2)
            v_f32 = v.float()

            if self.huber_enabled:
                if attention_mask is not None:
                    if attention_mask.dtype == torch.bool:
                        valid_mask = attention_mask[:, 0, 0, :].float() if attention_mask.ndim == 4 else (a_cls.mean(dim=1) > 1e-8).float()
                    else:
                        m0 = attention_mask[:, 0, 0, :] if attention_mask.ndim == 4 else attention_mask
                        valid_mask = (m0 > -1.0).float()
                else:
                    valid_mask = torch.ones((B, S), device=hidden_states.device, dtype=torch.float32)

                n_valid = valid_mask.sum(dim=-1).clamp(min=1.0)
                ent = -(a_cls * torch.log(a_cls.clamp(min=1e-9))).sum(dim=-1)
                n_eff = torch.exp(ent).clamp(min=1.0)
                c_max = torch.maximum(
                    self.cfg.huber_eta / n_valid.view(B, 1),
                    self.cfg.huber_c_eff / n_eff,
                ).clamp(min=self.cfg.huber_cap_min, max=self.cfg.huber_cap_max)

                base_w = torch.minimum(a_cls, c_max.unsqueeze(-1)) * valid_mask.unsqueeze(1)
                base_w_norm = base_w / base_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

                v_bar = torch.einsum("bhs,bhsd->bhd", a_cls, v_f32)
                v_cent = v_f32 - v_bar.unsqueeze(2)
                var_v = (a_cls * v_cent.pow(2).sum(dim=-1)).sum(dim=-1).clamp(min=1e-6)
                delta = (self.cfg.huber_c_delta * torch.sqrt(var_v)).unsqueeze(-1)

                z_cls = torch.einsum("bhs,bhsd->bhd", base_w_norm, v_f32)
                for _ in range(self.cfg.huber_iters):
                    diff_sq = (v_f32 - z_cls.unsqueeze(2)).pow(2).sum(dim=-1)
                    psi = torch.rsqrt(1.0 + diff_sq / (delta.pow(2) + 1e-8))
                    w_irls = base_w * psi
                    w_irls = w_irls / w_irls.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    z_cls = torch.einsum("bhs,bhsd->bhd", w_irls, v_f32)
            else:
                z_cls = torch.einsum("bhs,bhsd->bhd", a_cls, v_f32)

            context = torch.cat([z_cls.unsqueeze(2).to(ctx_rest.dtype), ctx_rest], dim=2)
            context = context.to(hidden_states.dtype).permute(0, 2, 1, 3).contiguous()
            attn_output = context.view(*context.size()[:-2], self.all_head_size)
            if self.always_returns_tuple2:
                return attn_output, None
            return (attn_output,)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, -1e4)
            else:
                scores = scores + attention_mask

        attn_probs_raw = F.softmax(scores.float(), dim=-1)
        if self.training and hasattr(self.orig, "dropout") and self.orig.dropout is not None:
            attn_probs_drop = self.orig.dropout(attn_probs_raw)
        else:
            attn_probs_drop = attn_probs_raw

        if head_mask is not None:
            attn_probs_drop = attn_probs_drop * head_mask

        v_f32 = v.float()
        k_f32 = k.float()
        context = torch.matmul(attn_probs_drop, v_f32)

        a_cls = attn_probs_raw[:, :, 0, :]
        k_bar = torch.einsum("bhs,bhsd->bhd", a_cls, k_f32)
        v_bar = torch.einsum("bhs,bhsd->bhd", a_cls, v_f32)
        k_cent = k_f32 - k_bar.unsqueeze(2)
        v_cent = v_f32 - v_bar.unsqueeze(2)

        if self.training:
            jq = torch.einsum("bhs,bhsd,bhse->bhde", a_cls, v_cent, k_cent) * self.scaling
            self.last_cov_loss = (jq.pow(2).sum(dim=(-2, -1))).mean()
        else:
            self.last_cov_loss = None

        if self.huber_enabled:
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    valid_mask = attention_mask[:, 0, 0, :].float() if attention_mask.ndim == 4 else (a_cls.mean(dim=1) > 1e-8).float()
                else:
                    m0 = attention_mask[:, 0, -1, :] if attention_mask.ndim == 4 else attention_mask
                    valid_mask = (m0 > -1.0).float()
            else:
                valid_mask = torch.ones((B, S), device=hidden_states.device, dtype=torch.float32)

            n_valid = valid_mask.sum(dim=-1).clamp(min=1.0)
            ent = -(a_cls * torch.log(a_cls.clamp(min=1e-9))).sum(dim=-1)
            n_eff = torch.exp(ent).clamp(min=1.0)
            c_max = torch.maximum(
                self.cfg.huber_eta / n_valid.view(B, 1),
                self.cfg.huber_c_eff / n_eff,
            ).clamp(min=self.cfg.huber_cap_min, max=self.cfg.huber_cap_max)

            base_w = torch.minimum(a_cls, c_max.unsqueeze(-1)) * valid_mask.unsqueeze(1)
            base_w_norm = base_w / base_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            var_v = (a_cls * v_cent.pow(2).sum(dim=-1)).sum(dim=-1).clamp(min=1e-6)
            delta = (self.cfg.huber_c_delta * torch.sqrt(var_v)).unsqueeze(-1)

            z_cls = torch.einsum("bhs,bhsd->bhd", base_w_norm, v_f32)
            for _ in range(self.cfg.huber_iters):
                diff_sq = (v_f32 - z_cls.unsqueeze(2)).pow(2).sum(dim=-1)
                psi = torch.rsqrt(1.0 + diff_sq / (delta.pow(2) + 1e-8))
                w_irls = base_w * psi
                w_irls = w_irls / w_irls.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                z_cls = torch.einsum("bhs,bhsd->bhd", w_irls, v_f32)

            context = context.clone()
            context[:, :, 0, :] = z_cls
            if self.always_returns_tuple2 or output_attentions:
                eff_attn_probs = attn_probs_raw.clone()
                eff_attn_probs[:, :, 0, :] = w_irls
            else:
                eff_attn_probs = None
        else:
            eff_attn_probs = attn_probs_raw if (self.always_returns_tuple2 or output_attentions) else None

        context = context.to(hidden_states.dtype).permute(0, 2, 1, 3).contiguous()
        attn_output = context.view(*context.size()[:-2], self.all_head_size)

        if eff_attn_probs is not None:
            return attn_output, eff_attn_probs.to(hidden_states.dtype)
        return (attn_output,)


class KJSWrapper(nn.Module):
    def __init__(
        self,
        clf_model: nn.Module,
        tokenizer,
        cfg: Optional[KJSConfig] = None,
    ):
        super().__init__()
        self.clf = clf_model
        self.tokenizer = tokenizer
        self.cfg = cfg or KJSConfig()

        hidden_size = clf_model.config.hidden_size
        num_labels = clf_model.config.num_labels
        vocab_size = clf_model.config.vocab_size

        self.aux_head_8 = nn.Linear(hidden_size, num_labels)
        self.aux_head_10 = nn.Linear(hidden_size, num_labels)

        is_subword = torch.zeros(vocab_size, dtype=torch.bool)
        is_special = torch.zeros(vocab_size, dtype=torch.bool)
        for tok, tid in tokenizer.get_vocab().items():
            if 0 <= tid < vocab_size and tok.startswith("##"):
                is_subword[tid] = True
        for sid in [
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.pad_token_id,
            tokenizer.mask_token_id,
            tokenizer.unk_token_id,
        ]:
            if sid is not None and 0 <= sid < vocab_size:
                is_special[sid] = True
        self.register_buffer("is_subword_vocab", is_subword)
        self.register_buffer("is_special_vocab", is_special)

        self.semantic_attns: dict[int, KJSBertSelfAttention] = {}
        encoder_layers = self.clf.bert.encoder.layer
        for l_idx in self.cfg.semantic_layers:
            if l_idx < len(encoder_layers):
                orig_sa = encoder_layers[l_idx].attention.self
                if not isinstance(orig_sa, KJSBertSelfAttention):
                    wrapped = KJSBertSelfAttention(orig_sa, self.cfg)
                    encoder_layers[l_idx].attention.self = wrapped
                    self.semantic_attns[l_idx] = wrapped
                else:
                    self.semantic_attns[l_idx] = orig_sa

    def set_huber_enabled(self, enabled: bool):
        for sa in self.semantic_attns.values():
            sa.huber_enabled = enabled

    def get_cov_loss(self) -> torch.Tensor:
        losses = [sa.last_cov_loss for sa in self.semantic_attns.values() if sa.last_cov_loss is not None]
        if not losses:
            return torch.tensor(0.0, device=next(self.clf.parameters()).device)
        return torch.stack(losses).mean()

    def compute_depth_logits(self, hidden_states: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx8 = min(8, len(hidden_states) - 1)
        idx10 = min(10, len(hidden_states) - 1)
        idx12 = len(hidden_states) - 1
        logits_8 = self.aux_head_8(hidden_states[idx8][:, 0, :])
        logits_10 = self.aux_head_10(hidden_states[idx10][:, 0, :])
        logits_12 = self.clf.classifier(self.clf.bert.pooler(hidden_states[idx12]))
        return logits_8, logits_10, logits_12

    def _combine_depth_logits(self, l8: torch.Tensor, l10: torch.Tensor, l12: torch.Tensor, use_multi_depth: bool) -> torch.Tensor:
        if not use_multi_depth:
            return l12
        w8, w10, w12 = self.cfg.depth_weights
        return w8 * l8 + w10 * l10 + w12 * l12

    def _word_span_indices(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        maskable = (attention_mask > 0) & (~self.is_special_vocab[input_ids])
        is_start = maskable & (~self.is_subword_vocab[input_ids])
        word_idx = (torch.cumsum(is_start.long(), dim=1) - 1).clamp(min=0)
        return word_idx, maskable

    def make_random_whole_word_masked_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        device = input_ids.device
        word_idx, maskable = self._word_span_indices(input_ids, attention_mask)

        rates = torch.empty((B, 1), device=device).uniform_(self.cfg.train_mask_min, self.cfg.train_mask_max)
        word_rand = torch.rand((B, S), device=device)
        tok_rand = torch.gather(word_rand, 1, word_idx)
        drop_mask = maskable & (tok_rand < rates)

        out_ids = input_ids.clone()
        out_ids[drop_mask] = self.tokenizer.mask_token_id
        return out_ids

    def make_stratified_masked_views(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_views: Optional[int] = None,
        masks_per_bucket: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K = num_views or self.cfg.num_mask_views
        m = masks_per_bucket or self.cfg.mask_views_per_bucket
        B, S = input_ids.shape
        device = input_ids.device

        word_idx, maskable = self._word_span_indices(input_ids, attention_mask)
        buckets = (word_idx * self.cfg.view_stride + 3) % K
        views_ids = input_ids.unsqueeze(0).expand(K, B, S).clone()
        mask_id = self.tokenizer.mask_token_id
        for v in range(K):
            drop_v = torch.zeros_like(maskable)
            for off in range(m):
                drop_v |= buckets == ((v + off) % K)
            drop_v &= maskable
            views_ids[v][drop_v] = mask_id

        views_ids = views_ids.permute(1, 0, 2).reshape(B * K, S)
        views_mask = attention_mask.unsqueeze(1).expand(B, K, S).reshape(B * K, S)
        return views_ids, views_mask

    @staticmethod
    def huber_consensus_logits(view_logits: torch.Tensor, delta_min: float = 1.0, iters: int = 3) -> torch.Tensor:
        B, K, C = view_logits.shape
        if K == 1:
            return view_logits[:, 0, :]

        z = view_logits.float()
        med = z.median(dim=1, keepdim=True).values
        mad = (z - med).abs().median(dim=1, keepdim=True).values
        delta = torch.clamp(1.4826 * mad, min=delta_min)

        mu = med
        for _ in range(iters):
            diff_sq = (z - mu).pow(2)
            w = torch.rsqrt(1.0 + diff_sq / (delta.pow(2) + 1e-8))
            mu = (w * z).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return mu.squeeze(1)

    def forward_single(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_multi_depth: bool = True,
        use_huber: bool = True,
    ) -> dict[str, torch.Tensor]:
        self.set_huber_enabled(use_huber)
        out = self.clf.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        l8, l10, l12 = self.compute_depth_logits(out.hidden_states)
        logits = self._combine_depth_logits(l8, l10, l12, use_multi_depth)
        probs = F.softmax(logits.float() / max(self.cfg.base_temp, 0.5), dim=-1)
        return {"probs": probs, "logits": logits, "logits_12": l12}

    def forward_consensus(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_stratified_mask: bool = True,
        use_multi_depth: bool = True,
        use_huber: bool = True,
        num_views: Optional[int] = None,
        random_mask_views: bool = False,
        mask_rate: Optional[float] = None,
        consensus_mode: str = "huber",
        sub_batch_size: int = 32,
    ) -> dict[str, torch.Tensor]:
        if not use_stratified_mask:
            return self.forward_single(input_ids, attention_mask, use_multi_depth=use_multi_depth, use_huber=use_huber)

        B, S = input_ids.shape
        K = num_views or self.cfg.num_mask_views
        self.set_huber_enabled(use_huber)

        if random_mask_views:
            rate = mask_rate if mask_rate is not None else (self.cfg.mask_views_per_bucket / float(self.cfg.num_mask_views))
            word_idx, maskable = self._word_span_indices(input_ids, attention_mask)
            views_ids = input_ids.unsqueeze(1).expand(B, K, S).clone()
            mask_id = self.tokenizer.mask_token_id
            word_rand = torch.rand((B, K, S), device=input_ids.device)
            tok_rand = torch.gather(word_rand, 2, word_idx.unsqueeze(1).expand(B, K, S))
            views_ids[maskable.unsqueeze(1).expand(B, K, S) & (tok_rand < rate)] = mask_id
            views_ids = views_ids.reshape(B * K, S)
            views_mask = attention_mask.unsqueeze(1).expand(B, K, S).reshape(B * K, S)
        else:
            views_ids, views_mask = self.make_stratified_masked_views(input_ids, attention_mask, num_views=K)

        total_views = B * K
        cur_sub = max(1, int(sub_batch_size))
        logits_chunks = []
        s_idx = 0
        while s_idx < total_views:
            e_idx = min(total_views, s_idx + cur_sub)
            oom_retry = False
            try:
                out = self.clf.bert(
                    input_ids=views_ids[s_idx:e_idx],
                    attention_mask=views_mask[s_idx:e_idx],
                    output_hidden_states=True,
                )
                l8, l10, l12 = self.compute_depth_logits(out.hidden_states)
                logits_chunks.append(self._combine_depth_logits(l8, l10, l12, use_multi_depth).float())
                del out, l8, l10, l12
                s_idx = e_idx
            except RuntimeError as exc:
                if (not torch.is_grad_enabled()) and ("out of memory" in str(exc).lower()) and cur_sub > 8:
                    oom_retry = True
                else:
                    raise
            if oom_retry:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_sub = max(8, cur_sub // 2)

        all_logits = torch.cat(logits_chunks, dim=0).view(B, K, -1)
        cons_logits = self.huber_consensus_logits(
            all_logits,
            delta_min=self.cfg.view_huber_delta,
            iters=self.cfg.view_huber_iters,
        )
        if consensus_mode == "vote":
            preds = all_logits.argmax(dim=-1)
            probs = F.one_hot(preds, num_classes=all_logits.shape[-1]).float().mean(dim=1)
        elif consensus_mode == "prob":
            probs = F.softmax(all_logits / max(self.cfg.base_temp, 0.5), dim=-1).mean(dim=1)
        else:
            probs = F.softmax(cons_logits / max(self.cfg.base_temp, 0.5), dim=-1)
        return {"probs": probs, "logits": cons_logits, "view_logits": all_logits}

    def training_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        scaler=None,
        grad_accum: int = 1,
        amp_ctx_fn=None,
    ) -> dict[str, float]:
        B, S = input_ids.shape
        device = input_ids.device
        self.set_huber_enabled(True)

        def _ctx():
            return amp_ctx_fn() if amp_ctx_fn is not None else contextlib.nullcontext()

        def _backward(loss_tensor: torch.Tensor):
            scaled_loss = loss_tensor / grad_accum
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        with _ctx():
            out_clean = self.clf.bert(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            c8, c10, c12 = self.compute_depth_logits(out_clean.hidden_states)
            loss_ce = F.cross_entropy(c12, labels)
            loss_aux = 0.5 * (F.cross_entropy(c8, labels) + F.cross_entropy(c10, labels))
            loss_cov = self.get_cov_loss()
            loss_clean = loss_ce + self.cfg.lambda_aux * loss_aux + self.cfg.lambda_cov * loss_cov
            clean_probs_ref = F.softmax(c12.detach().float(), dim=-1)
        _backward(loss_clean)
        ce_val = float(loss_ce.detach().item())
        cov_val = float(loss_cov.detach().item())
        del out_clean, c8, c10, c12, loss_clean, loss_ce, loss_aux, loss_cov

        masked_ids = self.make_random_whole_word_masked_ids(input_ids, attention_mask)
        with _ctx():
            out_mask = self.clf.bert(input_ids=masked_ids, attention_mask=attention_mask, output_hidden_states=True)
            m8, m10, m12 = self.compute_depth_logits(out_mask.hidden_states)
            mask_ce = F.cross_entropy(m12, labels)
            mask_aux = 0.5 * (F.cross_entropy(m8, labels) + F.cross_entropy(m10, labels))
            mask_kl = F.kl_div(F.log_softmax(m12.float(), dim=-1), clean_probs_ref, reduction="batchmean")
            loss_mask = self.cfg.lambda_mask * (
                mask_ce + self.cfg.lambda_aux * mask_aux + self.cfg.lambda_mask_kl * mask_kl
            )
        _backward(loss_mask)
        mask_val = float(mask_ce.detach().item())
        del out_mask, m8, m10, m12, loss_mask, mask_ce, mask_aux, mask_kl

        word_emb = self.clf.bert.embeddings.word_embeddings(input_ids).detach()
        adv_mask = ((attention_mask > 0) & (~self.is_special_vocab[input_ids])).unsqueeze(-1).float()
        n_valid_seq = adv_mask.sum(dim=(1, 2)).clamp(min=1.0)
        sqrt_n = torch.sqrt(n_valid_seq).view(B, 1, 1)
        d_emb = word_emb.shape[-1]

        init_scale = self.cfg.adv_init_mag / math.sqrt(d_emb)
        delta = torch.empty(word_emb.shape, device=device, dtype=torch.float32).uniform_(-init_scale, init_scale) * adv_mask

        adv_val_acc = 0.0
        K_adv = max(1, self.cfg.adv_steps)
        for step_k in range(K_adv):
            delta_req = delta.clone().detach().requires_grad_(True)
            with _ctx():
                inp_adv = word_emb + delta_req.to(word_emb.dtype)
                out_adv = self.clf.bert(inputs_embeds=inp_adv, attention_mask=attention_mask, output_hidden_states=True)
                a8, a10, a12 = self.compute_depth_logits(out_adv.hidden_states)
                adv_ce = F.cross_entropy(a12, labels)
                adv_aux = 0.5 * (F.cross_entropy(a8, labels) + F.cross_entropy(a10, labels))
                adv_kl = F.kl_div(F.log_softmax(a12.float(), dim=-1), clean_probs_ref, reduction="batchmean")
                adv_cov = self.get_cov_loss()
                loss_adv = (
                    self.cfg.lambda_adv * (adv_ce + self.cfg.lambda_adv_kl * adv_kl)
                    + self.cfg.lambda_aux * adv_aux
                    + self.cfg.lambda_cov * adv_cov
                ) / float(K_adv)
            _backward(loss_adv)
            adv_val_acc += float(adv_ce.detach().item()) / float(K_adv)
            del out_adv, a8, a10, a12, loss_adv, adv_ce, adv_aux, adv_kl, adv_cov

            if step_k < K_adv - 1 and delta_req.grad is not None and torch.isfinite(delta_req.grad).all():
                grad = delta_req.grad.detach().float() * adv_mask
                g_norm = grad.flatten(1).norm(p=2, dim=1).view(B, 1, 1).clamp(min=1e-8)
                delta = delta.detach() + self.cfg.adv_lr * sqrt_n * (grad / g_norm)
                max_seq_norm = self.cfg.adv_tok_eps * sqrt_n
                seq_norm = delta.flatten(1).norm(p=2, dim=1).view(B, 1, 1).clamp(min=1e-8)
                delta = delta * torch.clamp(max_seq_norm / seq_norm, max=1.0)
                tok_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                delta = delta * torch.clamp(self.cfg.adv_max_tok_norm / tok_norm, max=1.0)
                delta = delta * adv_mask

        return {"ce": ce_val, "mask_ce": mask_val, "adv_ce": adv_val_acc, "cov": cov_val}

    def save_checkpoint(self, save_dir):
        import json
        from pathlib import Path

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        encoder_layers = self.clf.bert.encoder.layer

        for l_idx, wrapped in self.semantic_attns.items():
            encoder_layers[l_idx].attention.self = wrapped.orig
        try:
            self.clf.save_pretrained(save_dir / "clf_model")
            self.tokenizer.save_pretrained(save_dir / "clf_model")
        finally:
            for l_idx, wrapped in self.semantic_attns.items():
                encoder_layers[l_idx].attention.self = wrapped

        torch.save(
            {"aux_head_8": self.aux_head_8.state_dict(), "aux_head_10": self.aux_head_10.state_dict()},
            save_dir / "aux_heads.pt",
        )
        cfg_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in self.cfg.__dict__.items()}
        with open(save_dir / "kjs_config.json", "w") as f:
            json.dump(cfg_dict, f, indent=2)

    @classmethod
    def from_checkpoint(cls, save_dir, device="cpu"):
        import json
        from pathlib import Path
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        save_dir = Path(save_dir)
        with open(save_dir / "kjs_config.json") as f:
            cfg_dict = json.load(f)
        cfg_dict["semantic_layers"] = tuple(cfg_dict["semantic_layers"])
        cfg_dict["depth_weights"] = tuple(cfg_dict["depth_weights"])
        cfg = KJSConfig(**cfg_dict)

        tokenizer = AutoTokenizer.from_pretrained(save_dir / "clf_model", use_fast=True)
        try:
            clf_model = AutoModelForSequenceClassification.from_pretrained(
                save_dir / "clf_model", attn_implementation="sdpa"
            )
        except Exception:
            clf_model = AutoModelForSequenceClassification.from_pretrained(save_dir / "clf_model")
        wrapper = cls(clf_model, tokenizer, cfg).to(device)
        aux_sd = torch.load(save_dir / "aux_heads.pt", map_location=device, weights_only=True)
        wrapper.aux_head_8.load_state_dict(aux_sd["aux_head_8"])
        wrapper.aux_head_10.load_state_dict(aux_sd["aux_head_10"])
        wrapper.eval()
        return wrapper
