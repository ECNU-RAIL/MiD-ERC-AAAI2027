import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from myMiD.third_party.dialoguernn import DialogueRNN


class DialogueRNNContextEncoder(nn.Module):
    """Speaker-aware context encoder used by MiD-ERC.

    The InstructERC feature dataset left-pads context windows. DialogueRNN expects
    valid utterances to start from timestep 0, so this wrapper packs valid
    timesteps, runs bidirectional DialogueRNN, and restores outputs to the
    original left-padded positions.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        n_speakers=2,
        listener_state=False,
        context_attention="simple",
        dropout_rec=0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dialog_rnn_f = DialogueRNN(
            input_dim,
            hidden_dim,
            hidden_dim,
            hidden_dim,
            listener_state,
            context_attention,
            hidden_dim,
            dropout_rec,
        )
        self.dialog_rnn_r = DialogueRNN(
            input_dim,
            hidden_dim,
            hidden_dim,
            hidden_dim,
            listener_state,
            context_attention,
            hidden_dim,
            dropout_rec,
        )
        self.output_dim = hidden_dim * 2
        self.n_speakers = n_speakers

    def _pack_valid_prefix(self, U, qmask, umask, seq_lengths):
        max_len = max(seq_lengths) if seq_lengths else 0
        if max_len <= 0:
            raise ValueError(
                "DialogueRNNContextEncoder received an empty sequence batch."
            )
        packed_U = U.new_zeros(max_len, U.size(1), U.size(2))
        packed_qmask = qmask.new_zeros(max_len, qmask.size(1), qmask.size(2))
        valid_indices_per_batch = []
        for batch_idx, length in enumerate(seq_lengths):
            valid_indices = torch.nonzero(umask[batch_idx] > 0, as_tuple=False).squeeze(
                -1
            )
            if valid_indices.numel() != length:
                raise ValueError(
                    f"feature_mask and seq_lengths mismatch for batch item {batch_idx}: expected {length} valid steps, found {valid_indices.numel()}."
                )
            valid_indices_per_batch.append(valid_indices)
            if length <= 0:
                continue
            packed_U[:length, batch_idx] = U[valid_indices, batch_idx]
            packed_qmask[:length, batch_idx] = qmask[valid_indices, batch_idx]
        return (packed_U, packed_qmask, valid_indices_per_batch)

    def _reverse_seq(self, X, mask):
        X_ = X.transpose(0, 1)
        mask_sum = torch.sum(mask, 1).int()
        xfs = []
        for x, c in zip(X_, mask_sum):
            xfs.append(torch.flip(x[:c], [0]))
        return pad_sequence(xfs)

    def _restore_to_mask_positions(
        self, packed_contextual, umask, valid_indices_per_batch
    ):
        batch_size = umask.size(0)
        full_seq_len = umask.size(1)
        output = packed_contextual.new_zeros(
            full_seq_len, batch_size, packed_contextual.size(-1)
        )
        for batch_idx, valid_indices in enumerate(valid_indices_per_batch):
            valid_len = int(valid_indices.numel())
            if valid_len == 0:
                continue
            output[valid_indices, batch_idx] = packed_contextual[:valid_len, batch_idx]
        return output

    def forward(self, U, qmask, umask, seq_lengths):
        (packed_U, packed_qmask, valid_indices_per_batch) = self._pack_valid_prefix(
            U, qmask, umask, seq_lengths
        )
        packed_umask = U.new_zeros(umask.size(0), packed_U.size(0))
        for batch_idx, length in enumerate(seq_lengths):
            if length > 0:
                packed_umask[batch_idx, :length] = 1
        (emotions_f, _) = self.dialog_rnn_f(packed_U, packed_qmask)
        rev_U = self._reverse_seq(packed_U, packed_umask)
        rev_qmask = self._reverse_seq(packed_qmask, packed_umask)
        (emotions_b, _) = self.dialog_rnn_r(rev_U, rev_qmask)
        emotions_b = self._reverse_seq(emotions_b, packed_umask)
        contextual = torch.cat([emotions_f, emotions_b], dim=-1)
        restored = self._restore_to_mask_positions(
            contextual, umask, valid_indices_per_batch
        )
        return restored * umask.transpose(0, 1).unsqueeze(-1).to(restored.dtype)


class SpeakerAwareCausalGCN(nn.Module):
    """MiD-ERC speaker-aware causal graph propagation."""

    def __init__(self, hidden_dim, window_past=12, edge_hidden_dim=64, dropout=0.1):
        super().__init__()
        self.window_past = window_past
        self.edge_score = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 2, edge_hidden_dim),
            nn.GELU(),
            nn.Linear(edge_hidden_dim, 1),
        )
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.intra_msg = nn.Linear(hidden_dim, hidden_dim)
        self.inter_msg = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _speaker_id(self, speaker_qmask, batch_idx, step):
        return torch.argmax(speaker_qmask[batch_idx, step]).item()

    def _apply_gcn_one_modality(
        self, features, node_context, feature_mask, speaker_qmask
    ):
        output = self.self_proj(features)
        batch_size = features.size(0)
        for batch_idx in range(batch_size):
            valid_steps = torch.nonzero(
                feature_mask[batch_idx] > 0, as_tuple=False
            ).squeeze(-1)
            valid_set = set(valid_steps.tolist())
            for target in valid_steps.tolist():
                source_start = max(0, target - self.window_past)
                sources = [
                    step for step in range(source_start, target) if step in valid_set
                ]
                if not sources:
                    continue
                target_speaker = self._speaker_id(speaker_qmask, batch_idx, target)
                edge_scores = []
                messages = []
                for source in sources:
                    source_speaker = self._speaker_id(speaker_qmask, batch_idx, source)
                    same_speaker = float(source_speaker == target_speaker)
                    rel_distance = float(target - source) / max(
                        float(self.window_past), 1.0
                    )
                    edge_feature = torch.cat(
                        [
                            node_context[batch_idx, source],
                            node_context[batch_idx, target],
                            features.new_tensor([same_speaker, rel_distance]),
                        ],
                        dim=0,
                    )
                    edge_scores.append(self.edge_score(edge_feature).squeeze(-1))
                    msg_layer = self.intra_msg if same_speaker else self.inter_msg
                    messages.append(msg_layer(features[batch_idx, source]))
                edge_weights = torch.softmax(torch.stack(edge_scores, dim=0), dim=0)
                stacked_messages = torch.stack(messages, dim=0)
                output[batch_idx, target] = output[batch_idx, target] + (
                    edge_weights.unsqueeze(-1) * stacked_messages
                ).sum(dim=0)
        output = self.norm(features + self.dropout(output))
        return output * feature_mask.unsqueeze(-1).to(output.dtype)

    def forward(
        self,
        text_features,
        audio_features,
        visual_features,
        feature_mask,
        speaker_qmask,
        modality_availability=None,
    ):
        if modality_availability is None:
            modality_availability = text_features.new_ones((text_features.size(0), 3))
        modality_availability = modality_availability.to(
            device=text_features.device, dtype=text_features.dtype
        )
        modality_mask = modality_availability[:, :, None, None]
        context_numerator = (
            text_features * modality_mask[:, 0]
            + audio_features * modality_mask[:, 1]
            + visual_features * modality_mask[:, 2]
        )
        context_denominator = modality_availability.sum(dim=-1).clamp_min(1.0)
        node_context = context_numerator / context_denominator[:, None, None]
        text_out = self._apply_gcn_one_modality(
            text_features,
            node_context,
            feature_mask * modality_availability[:, 0:1],
            speaker_qmask,
        )
        audio_out = self._apply_gcn_one_modality(
            audio_features,
            node_context,
            feature_mask * modality_availability[:, 1:2],
            speaker_qmask,
        )
        visual_out = self._apply_gcn_one_modality(
            visual_features,
            node_context,
            feature_mask * modality_availability[:, 2:3],
            speaker_qmask,
        )
        return (text_out, audio_out, visual_out)

    def forward_text_only(self, text_features, feature_mask, speaker_qmask):
        """Apply the trained speaker-aware GCN to text nodes only."""
        input_dtype = text_features.dtype
        with torch.autocast(device_type=text_features.device.type, enabled=False):
            text_fp32 = text_features.float()
            output = self._apply_gcn_one_modality(
                text_fp32, text_fp32, feature_mask.float(), speaker_qmask.float()
            )
        return output.to(input_dtype)


class DualSourceCrossAttention(nn.Module):
    """Cross-modal message extractor with two source modalities."""

    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn_source1 = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attn_source2 = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.merge = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _cross_attend(self, attn, query, memory, memory_mask):
        memory_mask = memory_mask > 0
        has_memory = memory_mask.any(dim=1)
        safe_memory = memory
        safe_mask = memory_mask
        if not has_memory.all():
            safe_memory = memory.clone()
            safe_mask = memory_mask.clone()
            safe_memory[~has_memory] = 0
            safe_mask[~has_memory, 0] = True
        key_padding_mask = ~safe_mask
        (attended, _) = attn(
            query,
            safe_memory,
            safe_memory,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return attended * has_memory[:, None, None].to(attended.dtype)

    def forward(self, query, source1, source2, source1_mask, source2_mask):
        attended_1 = self._cross_attend(self.attn_source1, query, source1, source1_mask)
        attended_2 = self._cross_attend(self.attn_source2, query, source2, source2_mask)
        return self.dropout(self.merge(torch.cat([attended_1, attended_2], dim=-1)))


class DivergenceGatedCrossModalAttention(nn.Module):
    """Cross-modal attention gated by prediction-space divergence."""

    def __init__(
        self,
        hidden_dim,
        num_heads=4,
        dropout=0.1,
        gate_hidden_dim=64,
        gate_prior_beta=2.0,
        gate_logit_scale=1.0,
        gate_logit_bias=0.0,
        disable_gate=False,
    ):
        super().__init__()
        self.disable_gate = disable_gate
        self.text_cross = DualSourceCrossAttention(
            hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.audio_cross = DualSourceCrossAttention(
            hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.visual_cross = DualSourceCrossAttention(
            hidden_dim, num_heads=num_heads, dropout=dropout
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(3, gate_hidden_dim), nn.GELU(), nn.Linear(gate_hidden_dim, 1)
        )
        self.text_norm = nn.LayerNorm(hidden_dim)
        self.audio_norm = nn.LayerNorm(hidden_dim)
        self.visual_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate_prior_beta = gate_prior_beta
        self.gate_logit_scale = gate_logit_scale
        self.gate_logit_bias = gate_logit_bias

    def forward(
        self,
        text_features,
        audio_features,
        visual_features,
        feature_mask,
        divergence,
        reliability,
        modality_availability=None,
    ):
        if modality_availability is None:
            modality_availability = text_features.new_ones((text_features.size(0), 3))
        modality_availability = modality_availability.to(
            device=text_features.device, dtype=text_features.dtype
        )
        text_mask = feature_mask * modality_availability[:, 0:1]
        audio_mask = feature_mask * modality_availability[:, 1:2]
        visual_mask = feature_mask * modality_availability[:, 2:3]
        cross_text = self.text_cross(
            text_features, audio_features, visual_features, audio_mask, visual_mask
        )
        cross_audio = self.audio_cross(
            audio_features, visual_features, text_features, visual_mask, text_mask
        )
        cross_visual = self.visual_cross(
            visual_features, text_features, audio_features, text_mask, audio_mask
        )
        present_count = modality_availability.sum(dim=-1).clamp_min(1.0)
        if self.disable_gate:
            gate = torch.ones_like(divergence).unsqueeze(-1)
        else:
            reliability_mean = (reliability * modality_availability).sum(
                dim=-1
            ) / present_count
            reliability_disagreement = (
                torch.abs(reliability - reliability_mean.unsqueeze(-1))
                * modality_availability
            ).sum(dim=-1) / present_count
            gate_input = torch.stack(
                [divergence, reliability_mean, reliability_disagreement], dim=-1
            )
            gate_logits = self.gate_mlp(gate_input)
            gate = torch.sigmoid(
                self.gate_logit_scale * (gate_logits - self.gate_logit_bias)
            )
        has_cross_modal_evidence = modality_availability.sum(dim=-1) > 1
        gate = gate.squeeze(-1) * has_cross_modal_evidence.to(gate.dtype)
        gate_seq = gate[:, None, None]
        text_candidate = self.text_norm(
            text_features + gate_seq * self.dropout(cross_text)
        )
        audio_candidate = self.audio_norm(
            audio_features + gate_seq * self.dropout(cross_audio)
        )
        visual_candidate = self.visual_norm(
            visual_features + gate_seq * self.dropout(cross_visual)
        )
        has_cross = has_cross_modal_evidence[:, None, None]
        text_out = torch.where(has_cross, text_candidate, text_features)
        audio_out = torch.where(has_cross, audio_candidate, audio_features)
        visual_out = torch.where(has_cross, visual_candidate, visual_features)
        text_out = text_out * text_mask.unsqueeze(-1).to(text_out.dtype)
        audio_out = audio_out * audio_mask.unsqueeze(-1).to(audio_out.dtype)
        visual_out = visual_out * visual_mask.unsqueeze(-1).to(visual_out.dtype)
        gate_prior = torch.exp(-self.gate_prior_beta * divergence)
        return (text_out, audio_out, visual_out, gate, gate_prior)


class ReliabilityHead(nn.Module):
    """Predicts per-sample modality reliability from modality, context, and divergence cues."""

    def __init__(self, hidden_dim, num_classes, hidden_size=128, context_dim=None):
        super().__init__()
        context_dim = hidden_dim if context_dim is None else context_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + context_dim + num_classes + 3, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward_with_components(
        self, feature, probs, shared_context, confidence, entropy, divergence
    ):
        return torch.sigmoid(
            self.mlp(
                torch.cat(
                    [
                        feature,
                        shared_context,
                        probs,
                        confidence,
                        entropy,
                        divergence.unsqueeze(-1),
                    ],
                    dim=-1,
                )
            )
        ).squeeze(-1)

    def forward(self, feature, probs, shared_context, divergence):
        confidence = probs.max(dim=-1, keepdim=True).values
        entropy = -(probs * torch.log(probs.clamp_min(1e-08))).sum(dim=-1, keepdim=True)
        return self.forward_with_components(
            feature, probs, shared_context, confidence, entropy, divergence
        )


class ReliabilityDivergenceFusion(nn.Module):
    """Fuses modality features using reliability scores with divergence-modulated temperature."""

    def __init__(self, hidden_dim, tau0=0.5, alpha=2.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.log_tau0 = nn.Parameter(torch.log(torch.tensor(float(tau0))))
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(float(alpha))))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, modality_features, reliability, divergence, modality_availability=None
    ):
        tau0 = self.log_tau0.exp()
        alpha = self.log_alpha.exp()
        tau = tau0 * (1.0 + alpha * divergence)
        scores = reliability / tau.unsqueeze(-1)
        if modality_availability is not None:
            modality_availability = modality_availability.to(
                device=scores.device, dtype=torch.bool
            )
            if not modality_availability.any(dim=-1).all():
                raise ValueError("Every sample must provide at least one modality.")
            scores = scores.masked_fill(
                ~modality_availability, torch.finfo(scores.dtype).min
            )
        weights = torch.softmax(scores, dim=-1)
        fused = torch.sum(weights.unsqueeze(-1) * modality_features, dim=1)
        fused = self.norm(fused)
        return (fused, weights, tau)
