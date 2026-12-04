"""MiD-ERC multimodal SFT model, specialized to the released main configs."""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from myMiD.common.registry import registry
from myMiD.models.blip2 import Blip2Base
from myMiD.models.checkpoint_compat import remap_legacy_mid_key
from myMiD.models.tokenizer import load_tokenizer_from_LLM
from myMiD.models.mid_context import (
    DialogueRNNContextEncoder,
    SpeakerAwareCausalGCN,
    ReliabilityHead,
    DivergenceGatedCrossModalAttention,
    ReliabilityDivergenceFusion,
)
import config


@registry.register_model("mid")
class MiD(Blip2Base):
    """MiD-ERC model: divergence-guided reliability-aware fusion with adaptive LLM prompting."""

    PRETRAINED_MODEL_CONFIG_DICT = {"pretrain_vicuna": "configs/models/mid.yaml"}

    @staticmethod
    def _resolve_lm_backbone(llm):
        current = llm
        for attr in ("model", "base_model"):
            while hasattr(current, attr):
                next_obj = getattr(current, attr)
                if next_obj is current:
                    break
                current = next_obj
        return current

    @classmethod
    def _get_embed_tokens_module(cls, llm):
        backbone = cls._resolve_lm_backbone(llm)
        embed_tokens = getattr(backbone, "embed_tokens", None)
        if embed_tokens is None:
            raise AttributeError(
                "Unable to locate embed_tokens on the loaded LLM backbone."
            )
        return embed_tokens

    @classmethod
    def _embed_input_ids(cls, llm, token_ids):
        return cls._get_embed_tokens_module(llm)(token_ids)

    @classmethod
    def _get_decoder_layers(cls, llm):
        backbone = cls._resolve_lm_backbone(llm)
        layers = getattr(backbone, "layers", None)
        if layers is None:
            raise AttributeError(
                "Unable to locate decoder layers on the loaded LLM backbone."
            )
        return layers

    def __init__(
        self,
        llama_model_name,
        frozen_llm,
        lora_r,
        num_video_query_token,
        num_audio_query_token,
        num_multi_query_token,
        num_image_query_token,
        use_precomputed_features=False,
        precomputed_text_dim=1024,
        precomputed_audio_dim=1582,
        precomputed_visual_dim=342,
        precomputed_text_mode="sum4",
        modality_mode="multimodal",
        include_multi_token=True,
        include_text_token=False,
        num_text_query_token=1,
        dialoguegcn_window_past=12,
        dialoguegcn_n_speakers=2,
        use_mid_context=False,
        mid_text_only_gcn=False,
        mid_hidden_dim=128,
        mid_attention_heads=4,
        mid_dropout=0.1,
        mid_gate_hidden_dim=64,
        mid_graph_hidden_dim=64,
        mid_tau0=0.5,
        mid_alpha=2.0,
        mid_gate_prior_beta=2.0,
        mid_gate_logit_scale=1.0,
        mid_gate_logit_bias=0.0,
        mid_disable_gate=False,
        mid_uni_loss_weight=0.5,
        mid_rel_loss_weight=0.1,
        mid_ent_loss_weight=0.1,
        mid_gate_loss_weight=0.0,
        include_symbol_token=False,
        num_symbol_query_token=2,
        include_relation_token=False,
        num_relation_query_token=48,
        relation_div_threshold=0.5,
        num_emotion_classes=7,
        llm_torch_dtype="float16",
        joint_audio_adapter=False,
        joint_audio_dim=512,
        iemocap_audio_dim=1582,
        meld_audio_dim=300,
    ):
        super().__init__()
        self.use_precomputed_features = use_precomputed_features
        self.precomputed_audio_dim = int(precomputed_audio_dim)
        self.precomputed_visual_dim = int(precomputed_visual_dim)
        self.joint_audio_adapter_enabled = bool(joint_audio_adapter)
        self.joint_audio_dim = int(joint_audio_dim)
        self.joint_audio_input_dims = {
            "iemocap": int(iemocap_audio_dim),
            "meld": int(meld_audio_dim),
        }
        self.joint_audio_adapters = nn.ModuleDict()
        self.precomputed_text_mode = precomputed_text_mode
        self.use_text_only = modality_mode == "text_only"
        self.use_audio = modality_mode != "text_visual"
        self.use_visual = modality_mode != "text_audio"
        self.include_multi_token = include_multi_token
        self.include_text_token = include_text_token
        self.num_text_query_token = num_text_query_token
        self.num_symbol_query_token = num_symbol_query_token
        self.num_relation_query_token = num_relation_query_token
        self.use_mid_context = use_mid_context
        self.include_symbol_token = (
            include_symbol_token and use_mid_context and (not self.use_text_only)
        )
        self.include_relation_token = (
            include_relation_token and use_mid_context and (not self.use_text_only)
        )
        self.relation_div_threshold = relation_div_threshold
        self.mid_uni_loss_weight = mid_uni_loss_weight
        self.mid_rel_loss_weight = mid_rel_loss_weight
        self.mid_ent_loss_weight = mid_ent_loss_weight
        self.mid_gate_loss_weight = mid_gate_loss_weight
        self.mid_text_only_gcn = bool(mid_text_only_gcn)
        self._mid_logits = None
        self._symbol_llms = None
        self._relation_llms = None
        self._mid_aux = None
        self._mid_label_token_cache = {}
        print("====== Loading LLM ======")
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if isinstance(llm_torch_dtype, str):
            llama_torch_dtype = dtype_map.get(llm_torch_dtype.lower())
        else:
            llama_torch_dtype = llm_torch_dtype
        if llama_torch_dtype is None:
            raise ValueError(f"Unsupported llm_torch_dtype: {llm_torch_dtype}")
        self.llama_tokenizer = load_tokenizer_from_LLM(llama_model_name)
        DEFAULT_IMAGE_PATCH_TOKEN = config.DEFAULT_IMAGE_PATCH_TOKEN
        DEFAULT_AUDIO_PATCH_TOKEN = config.DEFAULT_AUDIO_PATCH_TOKEN
        DEFAULT_FRAME_PATCH_TOKEN = config.DEFAULT_FRAME_PATCH_TOKEN
        DEFAULT_FACE_PATCH_TOKEN = config.DEFAULT_FACE_PATCH_TOKEN
        DEFAULT_TEXT_PATCH_TOKEN = config.DEFAULT_TEXT_PATCH_TOKEN
        DEFAULT_MULTI_PATCH_TOKEN = config.DEFAULT_MULTI_PATCH_TOKEN
        DEFAULT_SYMBOL_PATCH_TOKEN = config.DEFAULT_SYMBOL_PATCH_TOKEN
        DEFAULT_RELATION_PATCH_TOKEN = config.DEFAULT_RELATION_PATCH_TOKEN
        self.IMAGE_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_IMAGE_PATCH_TOKEN
        ]
        self.AUDIO_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_AUDIO_PATCH_TOKEN
        ]
        self.FRAME_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_FRAME_PATCH_TOKEN
        ]
        self.FACE_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_FACE_PATCH_TOKEN
        ]
        self.TEXT_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_TEXT_PATCH_TOKEN
        ]
        self.MULTI_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_MULTI_PATCH_TOKEN
        ]
        self.SYMBOL_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_SYMBOL_PATCH_TOKEN
        ]
        self.RELATION_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[
            DEFAULT_RELATION_PATCH_TOKEN
        ]
        if llama_model_name == "Qwen3_8B":
            from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

            self.llama_model = Qwen3ForCausalLM.from_pretrained(
                config.PATH_TO_LLM[llama_model_name], torch_dtype=llama_torch_dtype
            )
        elif llama_model_name in ("Baichuan2",):
            self.llama_model = AutoModelForCausalLM.from_pretrained(
                config.PATH_TO_LLM[llama_model_name],
                torch_dtype=llama_torch_dtype,
                trust_remote_code=True,
            )
        else:
            self.llama_model = AutoModelForCausalLM.from_pretrained(
                config.PATH_TO_LLM[llama_model_name], torch_dtype=llama_torch_dtype
            )
        for name, param in self.llama_model.named_parameters():
            param.requires_grad = False
        print("====== Using LoRA on LLM ======")
        from peft import get_peft_model, LoraConfig, TaskType

        for param in self.llama_model.parameters():
            param.requires_grad = False
        layer_num = len(self._get_decoder_layers(self.llama_model))
        target_modules = [
            "model.layers." + str(i) + "." + k
            for i in range(layer_num)
            for k in iter(
                (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.down_proj",
                    "mlp.up_proj",
                )
            )
        ]
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_r,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target_modules,
        )
        self.llama_model = get_peft_model(self.llama_model, peft_config)
        if frozen_llm:
            for param in self.llama_model.parameters():
                param.requires_grad = False
            print("freeze: LLAMA Model")
        else:
            print("trainable: LLAMA Model")
        self.llama_model.print_trainable_parameters()
        self.num_image_query_token = num_image_query_token
        self.num_video_query_token = num_video_query_token
        self.num_audio_query_token = num_audio_query_token
        self.num_multi_query_token = num_multi_query_token
        self.init_precomputed_feature_projectors(
            text_dim=precomputed_text_dim,
            audio_dim=precomputed_audio_dim,
            visual_dim=precomputed_visual_dim,
            text_mode=precomputed_text_mode,
        )
        self.mid_text_context = None
        self.mid_audio_context = None
        self.mid_visual_context = None
        self.mid_fusion = None
        self.mid_graph = None
        self.mid_cross_modal = None
        self.mid_text_head = None
        self.mid_audio_head = None
        self.mid_visual_head = None
        self.mid_text_reliability = None
        self.mid_audio_reliability = None
        self.mid_visual_reliability = None
        self.mid_text_view_proj = None
        self.mid_audio_view_proj = None
        self.mid_visual_view_proj = None
        self.mid_fused_view_proj = None
        self.mid_symbol_proj = None
        selected_text_dim = self.precomputed_text_proj.in_features
        encoder_kwargs = dict(
            hidden_dim=mid_hidden_dim,
            n_speakers=dialoguegcn_n_speakers,
            dropout_rec=mid_dropout,
        )
        self.mid_text_context = DialogueRNNContextEncoder(
            input_dim=selected_text_dim, **encoder_kwargs
        )
        self.mid_audio_context = DialogueRNNContextEncoder(
            input_dim=precomputed_audio_dim, **encoder_kwargs
        )
        self.mid_visual_context = DialogueRNNContextEncoder(
            input_dim=precomputed_visual_dim, **encoder_kwargs
        )
        mid_context_dim = self.mid_text_context.output_dim
        self.mid_graph = SpeakerAwareCausalGCN(
            hidden_dim=mid_context_dim,
            window_past=dialoguegcn_window_past,
            edge_hidden_dim=mid_graph_hidden_dim,
            dropout=mid_dropout,
        )
        self.mid_text_head = nn.Linear(mid_context_dim, num_emotion_classes)
        self.mid_audio_head = nn.Linear(mid_context_dim, num_emotion_classes)
        self.mid_visual_head = nn.Linear(mid_context_dim, num_emotion_classes)
        self.mid_text_reliability = ReliabilityHead(
            mid_context_dim, num_emotion_classes, hidden_size=mid_gate_hidden_dim
        )
        self.mid_audio_reliability = ReliabilityHead(
            mid_context_dim, num_emotion_classes, hidden_size=mid_gate_hidden_dim
        )
        self.mid_visual_reliability = ReliabilityHead(
            mid_context_dim, num_emotion_classes, hidden_size=mid_gate_hidden_dim
        )
        self.mid_cross_modal = DivergenceGatedCrossModalAttention(
            mid_context_dim,
            num_heads=mid_attention_heads,
            dropout=mid_dropout,
            gate_hidden_dim=mid_gate_hidden_dim,
            gate_prior_beta=mid_gate_prior_beta,
            gate_logit_scale=mid_gate_logit_scale,
            gate_logit_bias=mid_gate_logit_bias,
            disable_gate=mid_disable_gate,
        )
        self.mid_fusion = ReliabilityDivergenceFusion(
            mid_context_dim, tau0=mid_tau0, alpha=mid_alpha
        )
        llama_hidden = self.llama_model.config.hidden_size
        self.mid_text_view_proj = nn.Sequential(
            nn.Linear(mid_context_dim, llama_hidden * self.num_text_query_token)
        )
        self.mid_audio_view_proj = nn.Sequential(
            nn.Linear(mid_context_dim, llama_hidden * self.num_audio_query_token)
        )
        self.mid_visual_view_proj = nn.Sequential(
            nn.Linear(mid_context_dim, llama_hidden * self.num_video_query_token)
        )
        self.mid_fused_view_proj = nn.Sequential(
            nn.Linear(mid_context_dim, llama_hidden * self.num_multi_query_token)
        )
        if self.include_symbol_token:
            symbol_dim = num_emotion_classes * 3 + 4
            self.mid_symbol_proj = nn.Sequential(
                nn.Linear(symbol_dim, llama_hidden * self.num_symbol_query_token)
            )
        print(
            "====== Using precomputed text/audio/visual features; skip raw encoders ======"
        )
        return

    def init_precomputed_feature_projectors(
        self, text_dim, audio_dim, visual_dim, text_mode
    ):
        if text_mode in ("concat4",):
            selected_text_dim = text_dim * 4
        elif text_mode in ("concat2",):
            selected_text_dim = text_dim * 2
        elif text_mode in (
            "sum4",
            "sum2",
            "textf0",
            "textf1",
            "textf2",
            "textf3",
            "textf4",
        ):
            selected_text_dim = text_dim
        else:
            raise ValueError(f"unsupported precomputed_text_mode: {text_mode}")
        llama_hidden = self.llama_model.config.hidden_size
        self.precomputed_text_proj = nn.Linear(selected_text_dim, llama_hidden)
        self.precomputed_audio_proj = nn.Linear(audio_dim, llama_hidden)
        self.precomputed_visual_proj = nn.Linear(visual_dim, llama_hidden)
        self.precomputed_multi_proj = nn.Sequential(
            nn.Linear(selected_text_dim + audio_dim + visual_dim, llama_hidden),
            nn.GELU(),
            nn.Linear(llama_hidden, llama_hidden),
        )

    def select_precomputed_text_feature(self, feature_texts):
        if feature_texts is None:
            return
        text_index_map = {
            "textf0": 0,
            "textf1": 0,
            "textf2": 1,
            "textf3": 2,
            "textf4": 3,
        }
        return feature_texts[:, text_index_map[self.precomputed_text_mode], :]

    def expand_precomputed_feature(self, feature, query_token_number):
        return torch.unsqueeze(feature, 1).expand(-1, query_token_number, -1)

    def gather_current_turn_feature(self, sequence_feature, feature_mask):
        masked_positions = torch.arange(
            feature_mask.size(1), device=feature_mask.device
        ).unsqueeze(0)
        indices = (masked_positions * (feature_mask > 0).long()).max(dim=1).values
        batch_indices = torch.arange(
            sequence_feature.size(0), device=sequence_feature.device
        )
        return sequence_feature[batch_indices, indices]

    def project_current_turn_tokens(self, feature, projector, token_count):
        projected = projector(feature)
        return projected.view(feature.size(0), token_count, -1)

    def _compute_divergence(
        self, text_probs, audio_probs, visual_probs, modality_availability=None
    ):
        probs_stack = torch.stack([text_probs, audio_probs, visual_probs], dim=1)
        if modality_availability is None:
            modality_availability = probs_stack.new_ones(probs_stack.shape[:2])
        else:
            modality_availability = modality_availability.to(
                device=probs_stack.device, dtype=probs_stack.dtype
            )
        denominator = modality_availability.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_probs = (probs_stack * modality_availability.unsqueeze(-1)).sum(
            dim=1
        ) / denominator
        kl_by_modality = (
            probs_stack
            * (
                torch.log(probs_stack.clamp_min(1e-08))
                - torch.log(mean_probs.unsqueeze(1).clamp_min(1e-08))
            )
        ).sum(dim=-1)
        divergence = (kl_by_modality * modality_availability).sum(
            dim=1
        ) / denominator.squeeze(1)
        return (divergence, mean_probs)

    def _current_turn_symbol_tokens(
        self, text_probs, audio_probs, visual_probs, divergence, reliability
    ):
        if self.mid_symbol_proj is None:
            return
        symbol_feature = torch.cat(
            [
                text_probs,
                audio_probs,
                visual_probs,
                divergence.unsqueeze(-1),
                reliability,
            ],
            dim=-1,
        )
        projected = self.mid_symbol_proj(symbol_feature)
        return projected.view(symbol_feature.size(0), self.num_symbol_query_token, -1)

    def _relation_policy_texts(self):
        consistent = "The three modalities of this sample are consistent. Use the dialogue context and <Multi> as the primary evidence for predicting the target speaker's emotion. <Text>, <Audio>, and <Video> provide supporting modality-specific evidence. Because the modalities are consistent, trust <Multi> as the main multimodal representation."
        conflicting = "The three modalities of this sample are conflicting. Do not rely only on <Multi> or on the most confident single modality. Compare <Text>, <Audio>, and <Video> with the dialogue context to resolve the conflict. The conflict may come from sarcasm, concealed emotion, or modality noise. Predict the final emotion from the most coherent explanation of the dialogue context and modality-specific evidence."
        return (consistent, conflicting)

    def _text_to_fixed_llm_tokens(self, text, token_count, device):
        token_ids = self.llama_tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=token_count,
            add_special_tokens=False,
        ).input_ids.to(device)
        if token_ids.size(1) < token_count:
            pad_len = token_count - token_ids.size(1)
            pad = torch.full(
                (1, pad_len),
                self.llama_tokenizer.pad_token_id,
                dtype=token_ids.dtype,
                device=device,
            )
            token_ids = torch.cat([token_ids, pad], dim=1)
        return self._embed_input_ids(self.llama_model, token_ids).squeeze(0)

    def _current_relation_tokens(self, divergence):
        if not self.include_relation_token:
            return
        div_norm = divergence / torch.log(divergence.new_tensor(3.0)).clamp_min(1e-08)
        is_conflicting = div_norm >= self.relation_div_threshold
        (consistent_text, conflicting_text) = self._relation_policy_texts()
        consistent_tokens = self._text_to_fixed_llm_tokens(
            consistent_text, self.num_relation_query_token, divergence.device
        )
        conflicting_tokens = self._text_to_fixed_llm_tokens(
            conflicting_text, self.num_relation_query_token, divergence.device
        )
        relation_tokens = []
        for conflict in is_conflicting.tolist():
            relation_tokens.append(
                conflicting_tokens if conflict else consistent_tokens
            )
        return torch.stack(relation_tokens, dim=0)

    def encode_precomputed_features(self, samples):
        self._mid_logits = None
        self._symbol_llms = None
        self._relation_llms = None
        self._mid_aux = None
        feature_texts = samples.get("feature_texts", None)
        feature_audios = samples.get("feature_audios", None)
        feature_visuals = samples.get("feature_visuals", None)
        feature_masks = samples.get("feature_masks", None)
        speaker_qmasks = samples.get("speaker_qmasks", None)
        assert feature_audios is not None, "Missing precomputed audio features."
        assert feature_visuals is not None, "Missing precomputed visual features."
        assert feature_texts is not None, "Missing precomputed text features."
        modality_availability = samples.get("modality_availability")
        if modality_availability is None:
            default_availability = [True, self.use_audio, self.use_visual]
            modality_availability = (
                torch.tensor(
                    default_availability, device=feature_texts.device, dtype=torch.bool
                )
                .unsqueeze(0)
                .expand(feature_texts.size(0), -1)
            )
        else:
            modality_availability = modality_availability.to(
                device=feature_texts.device, dtype=torch.bool
            )
            if modality_availability.shape != (feature_texts.size(0), 3):
                raise ValueError(
                    f"modality_availability must have shape [batch, 3] in [text, audio, visual] order; got {tuple(modality_availability.shape)}."
                )
        global_availability = torch.tensor(
            [True, self.use_audio, self.use_visual],
            device=feature_texts.device,
            dtype=torch.bool,
        )
        modality_availability = modality_availability & global_availability.unsqueeze(0)
        if not modality_availability[:, 0].all():
            raise ValueError("Text must be marked available for every MID sample.")
        samples["modality_availability"] = modality_availability
        feature_audios = feature_audios
        audio_availability = modality_availability[:, 1]
        visual_availability = modality_availability[:, 2]
        expected_audio_dim = self.precomputed_audio_dim
        if feature_audios.size(-1) != expected_audio_dim:
            if audio_availability.any():
                raise ValueError(
                    f"Available audio features do not match the configured input dimension: got {feature_audios.size(-1)}, expected {expected_audio_dim}."
                )
            feature_audios = feature_audios.new_zeros(
                (*feature_audios.shape[:-1], expected_audio_dim)
            )
        if feature_visuals.size(-1) != self.precomputed_visual_dim:
            if feature_visuals.size(-1) > self.precomputed_visual_dim:
                present_visuals = feature_visuals[visual_availability]
                padded_tail = present_visuals[..., self.precomputed_visual_dim :]
                if torch.count_nonzero(padded_tail).item() != 0:
                    raise ValueError(
                        f"Padded visual dimensions contain nonzero values; expected the configured {self.precomputed_visual_dim}-D features."
                    )
                feature_visuals = feature_visuals[..., : self.precomputed_visual_dim]
            elif visual_availability.any():
                raise ValueError(
                    f"Available visual features do not match the configured input dimension: got {feature_visuals.size(-1)}, expected {self.precomputed_visual_dim}."
                )
            else:
                feature_visuals = feature_visuals.new_zeros(
                    (*feature_visuals.shape[:-1], self.precomputed_visual_dim)
                )
        feature_audios = feature_audios * audio_availability.view(
            -1, *[1] * (feature_audios.dim() - 1)
        ).to(feature_audios.dtype)
        feature_visuals = feature_visuals * visual_availability.view(
            -1, *[1] * (feature_visuals.dim() - 1)
        ).to(feature_visuals.dtype)
        if feature_audios.dim() == 3:
            if not feature_visuals.dim() == 3:
                raise AssertionError("Expected sequence visual features.")
            else:
                if not feature_texts.dim() == 4:
                    raise AssertionError("Expected sequence text features.")
                elif feature_masks is None:
                    feature_masks = torch.ones(
                        feature_audios.size(0),
                        feature_audios.size(1),
                        device=feature_audios.device,
                        dtype=feature_audios.dtype,
                    )
                elif speaker_qmasks is None:
                    raise ValueError(
                        "speaker_qmasks are required for sequence precomputed features."
                    )
                text_index_map = {
                    "textf0": 0,
                    "textf1": 0,
                    "textf2": 1,
                    "textf3": 2,
                    "textf4": 3,
                }
                selected_text = feature_texts[
                    :, :, text_index_map[self.precomputed_text_mode], :
                ]
                umask = feature_masks
                qmask = speaker_qmasks.permute(1, 0, 2)
                seq_lengths = feature_masks.sum(dim=1).long().tolist()
                selected_text = self.mid_text_context(
                    selected_text.permute(1, 0, 2), qmask, umask, seq_lengths
                ).permute(1, 0, 2)
                feature_audios = self.mid_audio_context(
                    feature_audios.permute(1, 0, 2), qmask, umask, seq_lengths
                ).permute(1, 0, 2)
                feature_visuals = self.mid_visual_context(
                    feature_visuals.permute(1, 0, 2), qmask, umask, seq_lengths
                ).permute(1, 0, 2)
                feature_audios = feature_audios * audio_availability[:, None, None].to(
                    feature_audios.dtype
                )
                feature_visuals = feature_visuals * visual_availability[
                    :, None, None
                ].to(feature_visuals.dtype)
                (selected_text, feature_audios, feature_visuals) = self.mid_graph(
                    selected_text,
                    feature_audios,
                    feature_visuals,
                    feature_masks,
                    speaker_qmasks,
                    modality_availability,
                )
            text_llms = None
            frame_llms = None
            audio_llms = None
            multi_llms = None
            cur_text = self.gather_current_turn_feature(selected_text, feature_masks)
            text_logits = self.mid_text_head(cur_text)
            text_probs = F.softmax(text_logits, dim=-1)
            cur_audio = self.gather_current_turn_feature(feature_audios, feature_masks)
            cur_visual = self.gather_current_turn_feature(
                feature_visuals, feature_masks
            )
            audio_logits = self.mid_audio_head(cur_audio)
            visual_logits = self.mid_visual_head(cur_visual)
            audio_probs = F.softmax(audio_logits, dim=-1)
            visual_probs = F.softmax(visual_logits, dim=-1)
            audio_probs = audio_probs * modality_availability[:, 1:2].to(
                audio_probs.dtype
            )
            visual_probs = visual_probs * modality_availability[:, 2:3].to(
                visual_probs.dtype
            )
            (divergence, _) = self._compute_divergence(
                text_probs, audio_probs, visual_probs, modality_availability
            )
            availability_float = modality_availability.to(cur_text.dtype)
            availability_count = availability_float.sum(dim=-1, keepdim=True).clamp_min(
                1.0
            )
            shared_context = (
                cur_text * availability_float[:, 0:1]
                + cur_audio * availability_float[:, 1:2]
                + cur_visual * availability_float[:, 2:3]
            ) / availability_count
            text_reliability = self.mid_text_reliability(
                cur_text, text_probs, shared_context, divergence
            )
            audio_reliability = self.mid_audio_reliability(
                cur_audio, audio_probs, shared_context, divergence
            )
            visual_reliability = self.mid_visual_reliability(
                cur_visual, visual_probs, shared_context, divergence
            )
            reliability = torch.stack(
                [text_reliability, audio_reliability, visual_reliability], dim=-1
            )
            reliability = reliability * availability_float
            (fused_text, fused_audio, fused_visual, gate, gate_prior) = (
                self.mid_cross_modal(
                    selected_text,
                    feature_audios,
                    feature_visuals,
                    feature_masks,
                    divergence,
                    reliability,
                    modality_availability,
                )
            )
            cur_fused_text = self.gather_current_turn_feature(fused_text, feature_masks)
            cur_fused_audio = self.gather_current_turn_feature(
                fused_audio, feature_masks
            )
            cur_fused_visual = self.gather_current_turn_feature(
                fused_visual, feature_masks
            )
            modality_stack = torch.stack(
                [cur_fused_text, cur_fused_audio, cur_fused_visual], dim=1
            )
            (fused_view, fusion_weights, fusion_tau) = self.mid_fusion(
                modality_stack, reliability, divergence, modality_availability
            )
            fusion_attn_matrix = None
            if self.include_text_token:
                text_llms = self.project_current_turn_tokens(
                    cur_fused_text, self.mid_text_view_proj, self.num_text_query_token
                )
            audio_llms = self.project_current_turn_tokens(
                cur_fused_audio, self.mid_audio_view_proj, self.num_audio_query_token
            )
            frame_llms = self.project_current_turn_tokens(
                cur_fused_visual, self.mid_visual_view_proj, self.num_video_query_token
            )
            if self.include_multi_token:
                multi_llms = self.project_current_turn_tokens(
                    fused_view, self.mid_fused_view_proj, self.num_multi_query_token
                )
            self._symbol_llms = self._current_turn_symbol_tokens(
                text_probs, audio_probs, visual_probs, divergence, reliability
            )
            self._relation_llms = self._current_relation_tokens(divergence)
            self._mid_aux = {
                "text_logits": text_logits,
                "audio_logits": audio_logits,
                "visual_logits": visual_logits,
                "text_probs": text_probs,
                "audio_probs": audio_probs,
                "visual_probs": visual_probs,
                "cur_text": cur_text,
                "cur_audio": cur_audio,
                "cur_visual": cur_visual,
                "shared_context": shared_context,
                "divergence": divergence,
                "reliability": reliability,
                "fusion_weights": fusion_weights,
                "fusion_tau": fusion_tau,
                "fusion_attn_matrix": fusion_attn_matrix,
                "gate": gate,
                "gate_prior": gate_prior,
                "modality_availability": modality_availability,
            }
            return (text_llms, frame_llms, audio_llms, multi_llms)
        selected_text = self.select_precomputed_text_feature(feature_texts)
        text_llm = self.precomputed_text_proj(selected_text)
        audio_llm = self.precomputed_audio_proj(feature_audios)
        visual_llm = self.precomputed_visual_proj(feature_visuals)
        text_llms = None
        if self.include_text_token:
            text_llms = self.expand_precomputed_feature(
                text_llm, self.num_text_query_token
            )
        frame_llms = self.expand_precomputed_feature(
            visual_llm, self.num_video_query_token
        )
        audio_llms = self.expand_precomputed_feature(
            audio_llm, self.num_audio_query_token
        )
        multi_llms = None
        if self.include_multi_token:
            multi_input = torch.cat(
                [selected_text, feature_audios, feature_visuals], dim=-1
            )
            multi_llm = self.precomputed_multi_proj(multi_input)
            multi_llms = self.expand_precomputed_feature(
                multi_llm + text_llm, self.num_multi_query_token
            )
        return (text_llms, frame_llms, audio_llms, multi_llms)

    def forward(self, samples):
        self.face_or_frame = samples["face_or_frame"]
        (text_llms, frame_llms, face_llms, audio_llms, image_llms, multi_llms) = (
            None,
            None,
            None,
            None,
            None,
            None,
        )
        (text_llms, frame_llms, audio_llms, multi_llms) = (
            self.encode_precomputed_features(samples)
        )
        input_ids = samples["input_ids"]
        temp_input_ids = copy.deepcopy(input_ids)
        temp_input_ids[temp_input_ids == self.FRAME_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.FACE_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.AUDIO_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.TEXT_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.MULTI_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.SYMBOL_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.RELATION_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.IMAGE_PATCH_TOKEN_ID] = 0
        temp_input_embedding = self._embed_input_ids(self.llama_model, temp_input_ids)
        new_input_embeds = []
        for cur_idx, (cur_input_ids, cur_input_embeds) in enumerate(
            zip(input_ids, temp_input_embedding)
        ):
            patch_specs = [
                (self.TEXT_PATCH_TOKEN_ID, self.num_text_query_token, text_llms),
                (self.IMAGE_PATCH_TOKEN_ID, self.num_image_query_token, image_llms),
            ]
            patch_specs = []
            patch_specs.extend(
                [
                    (self.FRAME_PATCH_TOKEN_ID, self.num_video_query_token, frame_llms),
                    (self.FACE_PATCH_TOKEN_ID, self.num_video_query_token, face_llms),
                ]
            )
            patch_specs.append(
                (self.AUDIO_PATCH_TOKEN_ID, self.num_audio_query_token, audio_llms)
            )
            patch_specs.append(
                (self.TEXT_PATCH_TOKEN_ID, self.num_text_query_token, text_llms)
            )
            if self.include_multi_token and self.use_audio and self.use_visual:
                patch_specs.append(
                    (self.MULTI_PATCH_TOKEN_ID, self.num_multi_query_token, multi_llms)
                )
            if self.include_symbol_token:
                patch_specs.append(
                    (
                        self.SYMBOL_PATCH_TOKEN_ID,
                        self.num_symbol_query_token,
                        self._symbol_llms,
                    )
                )
            if self.include_relation_token:
                patch_specs.append(
                    (
                        self.RELATION_PATCH_TOKEN_ID,
                        self.num_relation_query_token,
                        self._relation_llms,
                    )
                )
            patch_specs.append(
                (self.IMAGE_PATCH_TOKEN_ID, self.num_image_query_token, image_llms)
            )
            for patch_token_id, query_token_number, embeds in patch_specs:
                if (cur_input_ids == patch_token_id).sum() == 0:
                    continue
                assert embeds is not None, "Some input info is missing."
                cur_features = embeds[cur_idx].to(
                    dtype=cur_input_embeds.dtype, device=cur_input_embeds.device
                )
                if (cur_input_ids == patch_token_id).sum() != query_token_number:
                    raise ValueError(
                        "Patch token count does not match query token number."
                    )
                masked_indices = torch.where(cur_input_ids == patch_token_id)[0]
                mask_index_start = masked_indices[0]
                expected = torch.arange(
                    mask_index_start,
                    mask_index_start + query_token_number,
                    device=masked_indices.device,
                    dtype=masked_indices.dtype,
                )
                if (masked_indices != expected).any():
                    raise ValueError("Patch tokens should be consecutive.")
                cur_input_embeds = torch.cat(
                    (
                        cur_input_embeds[:mask_index_start],
                        cur_features,
                        cur_input_embeds[mask_index_start + query_token_number :],
                    ),
                    dim=0,
                )
            new_input_embeds.append(cur_input_embeds)
        inputs_embeds = torch.stack(new_input_embeds, dim=0)
        attention_mask = samples["attention_masks"]
        targets = samples["labels"]
        with self.maybe_autocast():
            outputs = self.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
            )
        loss = outputs.loss
        self._mid_logits = None
        if (
            self.use_precomputed_features
            and self.use_mid_context
            and ("label_names" in samples)
        ):
            self._mid_logits = self.extract_label_logits(
                outputs.logits, targets, samples["label_names"]
            )
        lm_loss = loss
        output = {"loss": lm_loss, "lm_loss": lm_loss}
        if self._mid_aux is not None and "label_ids" in samples:
            label_ids = samples["label_ids"].to(outputs.logits.device)
            valid_label_mask = label_ids >= 0
            if valid_label_mask.any():
                aux_labels = label_ids[valid_label_mask]
                text_logits = self._mid_aux["text_logits"][valid_label_mask]
                audio_logits = self._mid_aux["audio_logits"][valid_label_mask]
                visual_logits = self._mid_aux["visual_logits"][valid_label_mask]
                text_probs = self._mid_aux["text_probs"][valid_label_mask]
                audio_probs = self._mid_aux["audio_probs"][valid_label_mask]
                visual_probs = self._mid_aux["visual_probs"][valid_label_mask]
                reliability = self._mid_aux["reliability"][valid_label_mask]
                fusion_weights = self._mid_aux["fusion_weights"][valid_label_mask]
                divergence = self._mid_aux["divergence"][valid_label_mask]
                gate = self._mid_aux["gate"][valid_label_mask]
                gate_prior = self._mid_aux["gate_prior"][valid_label_mask]
                aux_availability = self._mid_aux["modality_availability"][
                    valid_label_mask
                ].to(text_logits.dtype)
                per_modality_ce = torch.stack(
                    [
                        F.cross_entropy(text_logits, aux_labels, reduction="none"),
                        F.cross_entropy(audio_logits, aux_labels, reduction="none"),
                        F.cross_entropy(visual_logits, aux_labels, reduction="none"),
                    ],
                    dim=1,
                )
                uni_per_sample = (per_modality_ce * aux_availability).sum(
                    dim=1
                ) / aux_availability.sum(dim=1).clamp_min(1.0)
                uni_loss = uni_per_sample.mean()
                rel_target = torch.stack(
                    [
                        text_probs.gather(1, aux_labels.unsqueeze(-1)).squeeze(-1),
                        audio_probs.gather(1, aux_labels.unsqueeze(-1)).squeeze(-1),
                        visual_probs.gather(1, aux_labels.unsqueeze(-1)).squeeze(-1),
                    ],
                    dim=-1,
                )
                rel_per_modality = (reliability - rel_target.detach()).square()
                rel_per_sample = (rel_per_modality * aux_availability).sum(
                    dim=1
                ) / aux_availability.sum(dim=1).clamp_min(1.0)
                rel_loss = rel_per_sample.mean()
                ent_loss = (
                    divergence
                    * torch.sum(
                        fusion_weights * torch.log(fusion_weights.clamp_min(1e-08)),
                        dim=-1,
                    )
                ).mean()
                gate_eligible = aux_availability.sum(dim=1) > 1
                if gate_eligible.any():
                    gate_loss = F.mse_loss(
                        gate[gate_eligible], gate_prior[gate_eligible].detach()
                    )
                else:
                    gate_loss = gate.new_zeros(())
                output["loss"] = (
                    output["loss"]
                    + self.mid_uni_loss_weight * uni_loss
                    + self.mid_rel_loss_weight * rel_loss
                    + self.mid_ent_loss_weight * ent_loss
                )
                if self.mid_gate_loss_weight > 0:
                    output["loss"] = (
                        output["loss"] + self.mid_gate_loss_weight * gate_loss
                    )
                output["uni_loss"] = uni_loss
                output["rel_loss"] = rel_loss
                output["ent_loss"] = ent_loss
                output["gate_loss"] = gate_loss
        if self._mid_logits is not None:
            output["mid_logits"] = self._mid_logits
        return output

    def _get_label_token_ids(self, label_names):
        label_key = tuple(label_names)
        if label_key not in self._mid_label_token_cache:
            token_ids = []
            for label in label_names:
                pieces = self.llama_tokenizer.encode(
                    label + "###", add_special_tokens=False
                )
                if not pieces:
                    raise ValueError(f"Unable to tokenize label: {label}")
                token_ids.append(pieces[0])
            self._mid_label_token_cache[label_key] = token_ids
        return self._mid_label_token_cache[label_key]

    def extract_label_logits(self, lm_logits, targets, label_names):
        if isinstance(label_names, tuple):
            label_names = list(label_names)
        label_token_ids = self._get_label_token_ids(label_names)
        answer_positions = (targets != -100).float().argmax(dim=1)
        answer_positions = torch.clamp(answer_positions - 1, min=0)
        batch_indices = torch.arange(lm_logits.size(0), device=lm_logits.device)
        step_logits = lm_logits[batch_indices, answer_positions]
        label_logits = step_logits[:, label_token_ids]
        return label_logits

    def load_state_dict_compatible(self, state_dict, checkpoint_name="checkpoint"):
        model_state = self.state_dict()
        compatible_state = {}
        skipped_missing = []
        skipped_shape = []
        for key, value in state_dict.items():
            target_key = key if key in model_state else remap_legacy_mid_key(key)
            if target_key not in model_state:
                skipped_missing.append(key)
                continue
            if model_state[target_key].shape != value.shape:
                skipped_shape.append(
                    (
                        target_key,
                        tuple(value.shape),
                        tuple(model_state[target_key].shape),
                    )
                )
                continue
            compatible_state[target_key] = value
        msg = self.load_state_dict(compatible_state, strict=False)
        print(
            f"Loaded compatible params from {checkpoint_name}: {len(compatible_state)}/{len(state_dict)} tensors."
        )
        if skipped_shape:
            print("Skipped shape-mismatched tensors:")
            for key, ckpt_shape, model_shape in skipped_shape:
                print(f"  {key}: checkpoint {ckpt_shape} -> model {model_shape}")
        if skipped_missing:
            print(f"Skipped {len(skipped_missing)} tensors missing in current model.")
        if msg.missing_keys:
            print(f"Missing keys after compatible load: {len(msg.missing_keys)}")
        if msg.unexpected_keys:
            print(f"Unexpected keys after compatible load: {len(msg.unexpected_keys)}")
        return msg

    @classmethod
    def from_config(cls, cfg):
        required = {
            "use_precomputed_features": True,
            "use_mid_context": True,
            "use_dialoguegcn_context": False,
            "modality_mode": "multimodal",
            "mid_share_rnn": False,
            "mid_share_gcn": False,
            "disable_mid_graph": False,
            "mid_text_only_gcn": False,
            "joint_audio_adapter": False,
            "mid_fusion_mode": "reliability_div",
            "precomputed_text_mode": "textf1",
        }
        for key, expected in required.items():
            if cfg.get(key, expected) != expected:
                raise ValueError(
                    f"Main-experiment configuration requires {key}={expected!r}"
                )
        if cfg.get("stage2_lora_adapter") or cfg.get("on_policy_answer_only", False):
            raise ValueError(
                "This release uses direct-label SFT with one LoRA adapter."
            )
        llama_model_name = cfg.get("llama_model", "xxx")
        llm_torch_dtype = cfg.get("llm_torch_dtype", "float16")
        use_precomputed_features = cfg.get("use_precomputed_features", False)
        precomputed_text_dim = cfg.get("precomputed_text_dim", 1024)
        precomputed_audio_dim = cfg.get("precomputed_audio_dim", 1582)
        joint_audio_adapter = cfg.get("joint_audio_adapter", False)
        joint_audio_dim = cfg.get("joint_audio_dim", precomputed_audio_dim)
        iemocap_audio_dim = cfg.get("iemocap_audio_dim", 1582)
        meld_audio_dim = cfg.get("meld_audio_dim", 300)
        precomputed_visual_dim = cfg.get("precomputed_visual_dim", 342)
        precomputed_text_mode = cfg.get("precomputed_text_mode", "sum4")
        modality_mode = cfg.get("modality_mode", "multimodal")
        include_multi_token = cfg.get("include_multi_token", True)
        include_text_token = cfg.get("include_text_token", False)
        dialoguegcn_window_past = cfg.get("dialoguegcn_window_past", 12)
        dialoguegcn_n_speakers = cfg.get("dialoguegcn_n_speakers", 2)

        def get_mid_cfg(name, default):
            return cfg.get(f"mid_{name}", default)

        use_mid_context = cfg.get("use_mid_context", False)
        mid_text_only_gcn = cfg.get("mid_text_only_gcn", False)
        mid_hidden_dim = get_mid_cfg("hidden_dim", 128)
        mid_attention_heads = get_mid_cfg("attention_heads", 4)
        mid_dropout = get_mid_cfg("dropout", 0.1)
        mid_gate_hidden_dim = get_mid_cfg(
            "gate_hidden_dim", cfg.get("deviation_gate_hidden_dim", 64)
        )
        mid_graph_hidden_dim = get_mid_cfg(
            "graph_hidden_dim", cfg.get("deviation_gcn_edge_hidden_dim", 64)
        )
        mid_tau0 = get_mid_cfg("tau0", cfg.get("deviation_temperature", 0.5))
        mid_alpha = get_mid_cfg("alpha", 2.0)
        mid_gate_prior_beta = get_mid_cfg("gate_prior_beta", 2.0)
        mid_gate_logit_scale = get_mid_cfg("gate_logit_scale", 1.0)
        mid_gate_logit_bias = get_mid_cfg("gate_logit_bias", 0.0)
        mid_disable_gate = get_mid_cfg("disable_gate", False)
        mid_uni_loss_weight = get_mid_cfg("uni_loss_weight", 0.5)
        mid_rel_loss_weight = get_mid_cfg(
            "rel_loss_weight", cfg.get("deviation_loss_weight", 0.1)
        )
        mid_ent_loss_weight = get_mid_cfg(
            "ent_loss_weight", cfg.get("deviation_weight_loss_weight", 0.05)
        )
        mid_gate_loss_weight = get_mid_cfg("gate_loss_weight", 0.01)
        num_emotion_classes = cfg.get("num_emotion_classes", 7)
        include_symbol_token = cfg.get("include_symbol_token", False)
        num_symbol_query_token = cfg.get("num_symbol_query_token", 2)
        include_relation_token = cfg.get("include_relation_token", False)
        num_relation_query_token = cfg.get("num_relation_query_token", 48)
        relation_div_threshold = cfg.get("relation_div_threshold", 0.5)
        frozen_llm = cfg.get("frozen_llm", False)
        lora_r = cfg.get("lora_r", 16)
        num_audio_query_token = cfg.get("num_audio_query_token", "xxx")
        num_video_query_token = cfg.get("num_video_query_token", "xxx")
        num_multi_query_token = cfg.get("num_multi_query_token", "xxx")
        num_image_query_token = cfg.get("num_image_query_token", "xxx")
        num_text_query_token = cfg.get("num_text_query_token", 1)
        model = cls(
            llama_model_name=llama_model_name,
            llm_torch_dtype=llm_torch_dtype,
            frozen_llm=frozen_llm,
            lora_r=lora_r,
            num_video_query_token=num_video_query_token,
            num_audio_query_token=num_audio_query_token,
            num_multi_query_token=num_multi_query_token,
            num_image_query_token=num_image_query_token,
            use_precomputed_features=use_precomputed_features,
            precomputed_text_dim=precomputed_text_dim,
            precomputed_audio_dim=precomputed_audio_dim,
            precomputed_visual_dim=precomputed_visual_dim,
            precomputed_text_mode=precomputed_text_mode,
            modality_mode=modality_mode,
            include_multi_token=include_multi_token,
            include_text_token=include_text_token,
            num_text_query_token=num_text_query_token,
            dialoguegcn_window_past=dialoguegcn_window_past,
            dialoguegcn_n_speakers=dialoguegcn_n_speakers,
            use_mid_context=use_mid_context,
            mid_text_only_gcn=mid_text_only_gcn,
            mid_hidden_dim=mid_hidden_dim,
            mid_attention_heads=mid_attention_heads,
            mid_dropout=mid_dropout,
            mid_gate_hidden_dim=mid_gate_hidden_dim,
            mid_graph_hidden_dim=mid_graph_hidden_dim,
            mid_tau0=mid_tau0,
            mid_alpha=mid_alpha,
            mid_gate_prior_beta=mid_gate_prior_beta,
            mid_gate_logit_scale=mid_gate_logit_scale,
            mid_gate_logit_bias=mid_gate_logit_bias,
            mid_disable_gate=mid_disable_gate,
            mid_uni_loss_weight=mid_uni_loss_weight,
            mid_rel_loss_weight=mid_rel_loss_weight,
            mid_ent_loss_weight=mid_ent_loss_weight,
            mid_gate_loss_weight=mid_gate_loss_weight,
            include_symbol_token=include_symbol_token,
            num_symbol_query_token=num_symbol_query_token,
            include_relation_token=include_relation_token,
            num_relation_query_token=num_relation_query_token,
            relation_div_threshold=relation_div_threshold,
            num_emotion_classes=num_emotion_classes,
            joint_audio_adapter=joint_audio_adapter,
            joint_audio_dim=joint_audio_dim,
            iemocap_audio_dim=iemocap_audio_dim,
            meld_audio_dim=meld_audio_dim,
        )
        ckpt_path = cfg.get("ckpt", "")
        if ckpt_path:
            print("Load first Checkpoint: {}".format(ckpt_path))
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict_compatible(ckpt["model"], checkpoint_name=ckpt_path)
        ckpt_path_2 = cfg.get("ckpt_2", "")
        if ckpt_path_2:
            print("Load second Checkpoint: {}".format(ckpt_path_2))
            ckpt = torch.load(ckpt_path_2, map_location="cpu", weights_only=True)
            model.load_state_dict_compatible(ckpt["model"], checkpoint_name=ckpt_path_2)
        ckpt_path_3 = cfg.get("ckpt_3", "")
        if ckpt_path_3:
            print("Load third Checkpoint: {}".format(ckpt_path_3))
            ckpt = torch.load(ckpt_path_3, map_location="cpu", weights_only=True)
            model.load_state_dict_compatible(ckpt["model"], checkpoint_name=ckpt_path_3)
        return model
