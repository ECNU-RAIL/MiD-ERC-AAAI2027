import torch
import re
import config


def normalize_prediction(text, label_space):
    answer_match = re.search(
        "<answer>\\s*([^<>\\s]+)\\s*</answer>", text, flags=re.IGNORECASE
    )
    if answer_match:
        return answer_match.group(1).strip().lower()
    lowered = text.lower().strip()
    for label in label_space:
        if label in lowered:
            return label
    if "anger" in lowered:
        return "angry"
    if "joy" in lowered and "joyful" in label_space:
        return "joyful"
    return lowered.split()[0].strip(".,:;!?") if lowered.split() else ""


def replace_multimodal_tokens(tokenizer, model, input_id, feature_embeds):
    patch_specs = [
        (
            tokenizer.get_vocab()[config.DEFAULT_TEXT_PATCH_TOKEN],
            model.num_text_query_token,
            feature_embeds["text"],
        )
    ]
    if getattr(model, "use_visual", True) and (
        not getattr(model, "use_text_only", False)
    ):
        patch_specs.append(
            (
                tokenizer.get_vocab()[config.DEFAULT_FRAME_PATCH_TOKEN],
                model.num_video_query_token,
                feature_embeds["frame"],
            )
        )
    if getattr(model, "use_audio", True) and (
        not getattr(model, "use_text_only", False)
    ):
        patch_specs.append(
            (
                tokenizer.get_vocab()[config.DEFAULT_AUDIO_PATCH_TOKEN],
                model.num_audio_query_token,
                feature_embeds["audio"],
            )
        )
    if (
        getattr(model, "include_multi_token", True)
        and getattr(model, "use_audio", True)
        and getattr(model, "use_visual", True)
        and (not getattr(model, "use_text_only", False))
    ):
        patch_specs.append(
            (
                tokenizer.get_vocab()[config.DEFAULT_MULTI_PATCH_TOKEN],
                model.num_multi_query_token,
                feature_embeds["multi"],
            )
        )
    if getattr(model, "include_symbol_token", False) and (
        not getattr(model, "use_text_only", False)
    ):
        patch_specs.append(
            (
                tokenizer.get_vocab()[config.DEFAULT_SYMBOL_PATCH_TOKEN],
                model.num_symbol_query_token,
                feature_embeds["symbol"],
            )
        )
    if getattr(model, "include_relation_token", False) and (
        not getattr(model, "use_text_only", False)
    ):
        patch_specs.append(
            (
                tokenizer.get_vocab()[config.DEFAULT_RELATION_PATCH_TOKEN],
                model.num_relation_query_token,
                feature_embeds["relation"],
            )
        )
    temp_input_id = input_id.clone()
    for patch_token_id, _, _ in patch_specs:
        temp_input_id[temp_input_id == patch_token_id] = 0
    cur_input_embeds = model._embed_input_ids(model.llama_model, temp_input_id)
    for patch_token_id, query_token_number, embeds in patch_specs:
        if (input_id == patch_token_id).sum() == 0:
            continue
        if (input_id == patch_token_id).sum() != query_token_number:
            raise ValueError("Patch token count does not match query token number.")
        masked_indices = torch.where(input_id == patch_token_id)[0]
        mask_index_start = masked_indices[0]
        expected = torch.arange(
            mask_index_start,
            mask_index_start + query_token_number,
            device=masked_indices.device,
            dtype=masked_indices.dtype,
        )
        if (masked_indices != expected).any():
            raise ValueError("Patch tokens should be consecutive.")
        cur_features = embeds[0].to(
            dtype=cur_input_embeds.dtype, device=cur_input_embeds.device
        )
        cur_input_embeds = torch.cat(
            (
                cur_input_embeds[:mask_index_start],
                cur_features,
                cur_input_embeds[mask_index_start + query_token_number :],
            ),
            dim=0,
        )
    return cur_input_embeds


@torch.no_grad()
def build_feature_batch_many(dataset, samples, device):
    """Build one homogeneous dataset batch for batched MID inference."""
    loaded = [dataset.load_precomputed_features(sample) for sample in samples]
    label_ids = []
    for sample in samples:
        label_id = int(sample.get("label_id", -1))
        if getattr(
            dataset,
            "use_joint_label_ids",
            getattr(dataset, "joint_dataset_training", False),
        ):
            target_label = str(sample.get("target", "")).strip().lower()
            label_id = dataset.joint_label_to_id.get(target_label, -1)
        label_ids.append(label_id)
    return {
        "feature_texts": torch.stack([item[0] for item in loaded]).to(device),
        "feature_audios": torch.stack([item[1] for item in loaded]).to(device),
        "feature_visuals": torch.stack([item[2] for item in loaded]).to(device),
        "modality_availability": torch.tensor(
            [[True, dataset.use_audio, dataset.use_visual]] * len(samples),
            device=device,
            dtype=torch.bool,
        ),
        "feature_masks": torch.stack([item[3] for item in loaded]).to(device),
        "speaker_qmasks": torch.stack([item[4] for item in loaded]).to(device),
        "label_ids": torch.tensor(label_ids, device=device, dtype=torch.long),
        "dataset_ids": [getattr(dataset, "dataset_id", "iemocap")] * len(samples),
    }
