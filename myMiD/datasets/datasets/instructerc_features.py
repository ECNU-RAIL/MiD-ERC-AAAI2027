import copy
import json
import os
import random
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from myMiD.models.tokenizer import load_tokenizer_from_LLM
import config

IEMOCAP_LABELS = ["happy", "sad", "neutral", "angry", "excited", "frustrated"]
MELD_LABELS = ["neutral", "surprise", "fear", "sad", "joyful", "disgust", "angry"]
JOINT_LABELS = [
    "neutral",
    "sad",
    "angry",
    "happy",
    "excited",
    "frustrated",
    "surprise",
    "fear",
    "joyful",
    "disgust",
]


class InstructERCFeatureDataset(Dataset):
    def __init__(
        self,
        vis_processor=None,
        txt_processor=None,
        img_processor=None,
        dataset_cfg=None,
        model_cfg=None,
    ):
        self.dataset = "InstructERC"
        self.dataset_cfg = dataset_cfg
        self.model_cfg = model_cfg
        configured_dataset_id = dataset_cfg.get("dataset_id", None)
        if configured_dataset_id is None:
            data_root_hint = str(dataset_cfg.get("data_root", "")).lower()
            configured_dataset_id = "meld" if "/meld/" in data_root_hint else "iemocap"
        self.dataset_id = str(configured_dataset_id).lower()
        self.joint_dataset_training = bool(
            model_cfg.get("joint_dataset_training", False)
        )
        self.use_joint_label_ids = bool(
            dataset_cfg.get("use_joint_label_ids", self.joint_dataset_training)
        )
        configured_joint_labels = model_cfg.get("joint_emotion_labels", JOINT_LABELS)
        self.joint_label_names = [
            str(label).lower() for label in configured_joint_labels
        ]
        self.joint_label_to_id = {
            label: index for (index, label) in enumerate(self.joint_label_names)
        }
        self.max_length = model_cfg.max_length
        self.num_video_query_token = model_cfg.num_video_query_token
        self.num_audio_query_token = model_cfg.num_audio_query_token
        self.num_multi_query_token = model_cfg.num_multi_query_token
        self.num_text_query_token = getattr(model_cfg, "num_text_query_token", 1)
        self.num_symbol_query_token = getattr(model_cfg, "num_symbol_query_token", 2)
        self.num_relation_query_token = getattr(
            model_cfg, "num_relation_query_token", 48
        )
        self.modality_mode = dataset_cfg.get(
            "modality_mode", getattr(model_cfg, "modality_mode", "multimodal")
        )
        self.use_text_only = self.modality_mode == "text_only"
        self.use_audio = self.modality_mode != "text_visual"
        self.use_visual = self.modality_mode != "text_audio"
        self.data_root = dataset_cfg.get(
            "data_root",
            "../InstructERC-main/data_processed_multimodal/iemocap/window_12",
        )
        self.feature_root = dataset_cfg.get(
            "feature_root", "../InstructERC-main/multimodal_feature_bundles/iemocap"
        )
        self.split = dataset_cfg.get("split", "train")
        self.face_or_frame = dataset_cfg.get(
            "face_or_frame", "multiframe_audio_frame_text"
        )
        self.label_type = dataset_cfg.get("label_type", "emotion_label")
        self.prompt_template = dataset_cfg.get("prompt_template", "instructerc_context")
        self.include_multi_token = dataset_cfg.get(
            "include_multi_token", getattr(model_cfg, "include_multi_token", True)
        )
        self.include_text_token = dataset_cfg.get(
            "include_text_token", getattr(model_cfg, "include_text_token", False)
        )
        self.include_symbol_token = dataset_cfg.get(
            "include_symbol_token", getattr(model_cfg, "include_symbol_token", False)
        )
        self.include_relation_token = dataset_cfg.get(
            "include_relation_token",
            getattr(model_cfg, "include_relation_token", False),
        )
        self.use_context_feature_sequence = dataset_cfg.get(
            "use_context_feature_sequence", False
        )
        self.feature_context_window = dataset_cfg.get("feature_context_window", 0)
        self.use_causal_prompting = dataset_cfg.get(
            "use_causal_prompting", getattr(model_cfg, "use_causal_prompting", False)
        )
        self.max_context_window = dataset_cfg.get(
            "max_context_window", self.feature_context_window
        )
        self.causal_prompt_history_window = dataset_cfg.get(
            "causal_prompt_history_window", self.feature_context_window
        )
        self.n_speakers = dataset_cfg.get(
            "n_speakers", getattr(model_cfg, "dialoguegcn_n_speakers", 2)
        )
        annotation_path = dataset_cfg.get("annotation_path", None)
        if annotation_path is None:
            annotation_path = os.path.join(self.data_root, f"{self.split}.json")
        with open(annotation_path, "r", encoding="utf-8") as f:
            full_annotation = json.load(f)
        if isinstance(full_annotation, dict) and "rows" in full_annotation:
            full_annotation = full_annotation["rows"]
        context_annotation_path = dataset_cfg.get("context_annotation_path", None)
        if context_annotation_path:
            with open(context_annotation_path, "r", encoding="utf-8") as f:
                context_annotation = json.load(f)
            if isinstance(context_annotation, dict) and "rows" in context_annotation:
                context_annotation = context_annotation["rows"]
        else:
            context_annotation = full_annotation
        ratio = dataset_cfg.get("ratio", 1.0)
        if ratio < 1:
            self.annotation = random.sample(
                full_annotation, int(len(full_annotation) * ratio)
            )
        else:
            self.annotation = full_annotation
        speaker_labels = sorted(
            {sample["speaker"] for sample in context_annotation if "speaker" in sample}
        )
        self.speaker_to_id = {
            speaker: idx
            for (idx, speaker) in enumerate(speaker_labels[: self.n_speakers])
        }
        self.conv_to_samples = {}
        self.conv_to_feature_samples = {}
        self.conv_speaker_alias = {}
        for sample in context_annotation:
            if "conv_id" not in sample or "turn_id" not in sample:
                continue
            conv_id = sample["conv_id"]
            self.conv_to_samples.setdefault(conv_id, []).append(sample)
            feature_index = sample.get("multimodal", {}).get(
                "features_index", sample["turn_id"]
            )
            self.conv_to_feature_samples.setdefault(conv_id, {})[feature_index] = sample
        for conv_id, samples in self.conv_to_samples.items():
            self.conv_to_samples[conv_id] = sorted(samples, key=lambda x: x["turn_id"])
            alias_map = {}
            for sample in self.conv_to_samples[conv_id]:
                speaker = sample.get("speaker", "Speaker")
                if speaker not in alias_map:
                    alias_map[speaker] = f"Speaker_{len(alias_map)}"
            self.conv_speaker_alias[conv_id] = alias_map
        self.causal_prompt_map = {}
        self.dynamic_history_window_map = {}
        self.label_options_str = (
            self._extract_label_options(self.annotation[0]["input"])
            if self.annotation
            else ""
        )
        configured_label_names = dataset_cfg.get("label_names", None)
        if configured_label_names:
            self.label_names = [str(label).lower() for label in configured_label_names]
        elif self.dataset_id == "meld" or "joyful" in self.label_options_str:
            self.label_names = MELD_LABELS
        else:
            self.label_names = IEMOCAP_LABELS
        self.tokenizer = load_tokenizer_from_LLM(model_cfg.llama_model)
        print(
            f"Loaded InstructERCFeatureDataset split={self.split}, samples={len(self.annotation)}"
        )
        for sample in self.annotation[:1]:
            debug_item = self.__getitem__(0)
            self.func_visualize_samples(debug_item)

    def __len__(self):
        return len(self.annotation)

    def to_token_ids(self, text, max_length):
        input_ids = self.tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=max_length,
            truncation=True,
            add_special_tokens=False,
        ).input_ids[0]
        return input_ids

    def replace_token_for_multimodal(self, prompt):
        prompt = prompt.replace(
            config.DEFAULT_FRAME_PATCH_TOKEN,
            config.DEFAULT_FRAME_PATCH_TOKEN * self.num_video_query_token,
        )
        prompt = prompt.replace(
            config.DEFAULT_AUDIO_PATCH_TOKEN,
            config.DEFAULT_AUDIO_PATCH_TOKEN * self.num_audio_query_token,
        )
        if self.include_text_token:
            prompt = prompt.replace(
                config.DEFAULT_TEXT_PATCH_TOKEN,
                config.DEFAULT_TEXT_PATCH_TOKEN * self.num_text_query_token,
            )
        if self.include_symbol_token:
            prompt = prompt.replace(
                config.DEFAULT_SYMBOL_PATCH_TOKEN,
                config.DEFAULT_SYMBOL_PATCH_TOKEN * self.num_symbol_query_token,
            )
        if self.include_relation_token:
            prompt = prompt.replace(
                config.DEFAULT_RELATION_PATCH_TOKEN,
                config.DEFAULT_RELATION_PATCH_TOKEN * self.num_relation_query_token,
            )
        if self.use_text_only or not self.include_multi_token:
            return prompt
        if self.include_multi_token:
            prompt = prompt.replace(
                config.DEFAULT_MULTI_PATCH_TOKEN,
                config.DEFAULT_MULTI_PATCH_TOKEN * self.num_multi_query_token,
            )
        return prompt

    def normalize_feature_path(self, feature_path):
        feature_name = os.path.basename(feature_path.replace("\\", "/"))
        local_path = os.path.join(self.feature_root, feature_name)
        if os.path.exists(local_path):
            return local_path
        if os.path.exists(feature_path):
            return feature_path
        raise FileNotFoundError(
            f"feature bundle not found: {feature_path} -> {local_path}"
        )

    def _extract_label_options(self, input_text):
        match = re.search("from <([^>]+)>:", input_text)
        return match.group(1) if match else ""

    def _get_history_window_for_sample(self, sample):
        return int(
            self.dynamic_history_window_map.get(
                sample.get("sample_id"), self.feature_context_window
            )
        )

    def _build_dynamic_context_text(self, sample):
        conv_id = sample["conv_id"]
        conv_samples = self.conv_to_samples.get(conv_id, [])
        sample_idx = next(
            (
                idx
                for (idx, candidate) in enumerate(conv_samples)
                if candidate.get("sample_id") == sample.get("sample_id")
            )
        )
        history_window = self._get_history_window_for_sample(sample)
        history_start = max(0, sample_idx - history_window)
        selected_samples = conv_samples[history_start : sample_idx + 1]
        alias_map = self.conv_speaker_alias.get(conv_id, {})
        dialogue_lines = []
        for item in selected_samples:
            speaker = item.get("speaker", "Speaker")
            alias = alias_map.get(speaker, speaker)
            dialogue_lines.append(f'''{alias}: "{item.get('text', '')}"''')
        current_speaker = sample.get("speaker", "Speaker")
        current_alias = alias_map.get(current_speaker, current_speaker)
        return (
            "Now you are expert of sentiment and emotional analysis.\nThe following conversation noted between '### ###' involves several speakers.\n###\n"
            + "\n".join(dialogue_lines)
            + "\n###\n"
            + f"""Please select the emotional label of <{current_alias}: "{sample.get('text', '')}"> """
            + f"from <{self.label_options_str}>:"
        )

    def load_precomputed_features(self, sample):
        mm = sample["multimodal"]
        feature_path = self.normalize_feature_path(mm["features_path"])
        feature_index = mm["features_index"]
        bundle = np.load(feature_path, allow_pickle=True)
        if not self.use_context_feature_sequence:
            text_features = [
                np.asarray(bundle[key][feature_index], dtype=np.float32)
                for key in mm.get("text_keys", ["textf1", "textf2", "textf3", "textf4"])
            ]
            audio_feature = np.asarray(
                bundle[mm.get("audio_key", "audio")][feature_index], dtype=np.float32
            )
            visual_feature = np.asarray(
                bundle[mm.get("visual_key", "visual")][feature_index], dtype=np.float32
            )
            return (
                torch.from_numpy(np.stack(text_features, axis=0)),
                torch.from_numpy(audio_feature),
                torch.from_numpy(visual_feature),
                torch.ones(1, dtype=torch.float32),
                torch.zeros(1, self.n_speakers, dtype=torch.float32),
            )
        seq_len = self.max_context_window + 1
        history_window = self._get_history_window_for_sample(sample)
        start_index = max(feature_index - history_window, 0)
        valid_start = seq_len - (feature_index - start_index + 1)
        valid_texts = []
        for key in mm.get("text_keys", ["textf1", "textf2", "textf3", "textf4"]):
            feature_dim = np.asarray(bundle[key][0], dtype=np.float32).shape[-1]
            seq = np.zeros((seq_len, feature_dim), dtype=np.float32)
            values = np.asarray(
                bundle[key][start_index : feature_index + 1], dtype=np.float32
            )
            seq[valid_start:] = values
            valid_texts.append(seq)
        audio_dim = np.asarray(
            bundle[mm.get("audio_key", "audio")][0], dtype=np.float32
        ).shape[-1]
        visual_dim = np.asarray(
            bundle[mm.get("visual_key", "visual")][0], dtype=np.float32
        ).shape[-1]
        audio_feature = np.zeros((seq_len, audio_dim), dtype=np.float32)
        visual_feature = np.zeros((seq_len, visual_dim), dtype=np.float32)
        audio_values = np.asarray(
            bundle[mm.get("audio_key", "audio")][start_index : feature_index + 1],
            dtype=np.float32,
        )
        visual_values = np.asarray(
            bundle[mm.get("visual_key", "visual")][start_index : feature_index + 1],
            dtype=np.float32,
        )
        audio_feature[valid_start:] = audio_values
        visual_feature[valid_start:] = visual_values
        feature_mask = np.zeros(seq_len, dtype=np.float32)
        feature_mask[valid_start:] = 1.0
        speaker_qmask = np.zeros((seq_len, self.n_speakers), dtype=np.float32)
        feature_samples = self.conv_to_feature_samples.get(sample["conv_id"], {})
        for current_index in range(start_index, feature_index + 1):
            speaker_sample = feature_samples.get(current_index)
            if speaker_sample is None:
                continue
            offset = valid_start + (current_index - start_index)
            speaker = speaker_sample.get("speaker")
            if speaker in self.speaker_to_id:
                speaker_qmask[offset, self.speaker_to_id[speaker]] = 1.0
        return (
            torch.from_numpy(np.stack(valid_texts, axis=1)),
            torch.from_numpy(audio_feature),
            torch.from_numpy(visual_feature),
            torch.from_numpy(feature_mask),
            torch.from_numpy(speaker_qmask),
        )

    def build_prompt(self, sample):
        context = self._build_dynamic_context_text(sample)
        causal_prompt = self.causal_prompt_map.get(sample.get("sample_id"))
        if self.prompt_template == "instructerc_context":
            user_message = context
        else:
            user_message = "Please select the emotional label from <happy, sad, neutral, angry, excited, frustrated>."
        prompt_parts = []
        if self.include_multi_token:
            prompt_parts.append(
                f"The audio and video merged feature is: <Multi>{config.DEFAULT_MULTI_PATCH_TOKEN}</Multi>."
            )
        if self.include_symbol_token:
            prompt_parts.append(
                f"The symbolic evidence is: <Symbol>{config.DEFAULT_SYMBOL_PATCH_TOKEN}</Symbol>."
            )
        if self.include_relation_token:
            prompt_parts.append(
                f"The modality relation policy is: <Relation>{config.DEFAULT_RELATION_PATCH_TOKEN}</Relation>."
            )
        prompt_parts.extend(
            [
                f"The textual feature is: <Text>{config.DEFAULT_TEXT_PATCH_TOKEN}</Text>."
                if self.include_text_token
                else None,
                f"The audio feature is: <Audio>{config.DEFAULT_AUDIO_PATCH_TOKEN}</Audio>.",
                f"The visual feature is: <Video>{config.DEFAULT_FRAME_PATCH_TOKEN}</Video>.",
                f"The dialogue context and task are: <Dialogue>{user_message}</Dialogue>",
            ]
        )
        prompt_parts = [part for part in prompt_parts if part is not None]
        return f"###Human: {' '.join(prompt_parts)} ###Assistant: "

    def func_visualize_samples(self, sample):
        text_input = copy.deepcopy(sample["text_input"])
        print(self.tokenizer.decode(text_input))
        label = copy.deepcopy(sample["label"])
        label[label == config.IGNORE_INDEX] = self.tokenizer.bos_token_id
        print(self.tokenizer.decode(label))

    def __getitem__(self, index):
        sample = self.annotation[index]
        (feature_texts, feature_audio, feature_visual, feature_mask, speaker_qmask) = (
            self.load_precomputed_features(sample)
        )
        prompt = self.replace_token_for_multimodal(self.build_prompt(sample))
        prompt_id = self.to_token_ids(prompt, self.max_length)
        target = f"{sample['target']}###"
        target_id = self.to_token_ids(target, self.max_length)
        text_input = torch.cat([prompt_id, target_id])
        label = torch.cat(
            [
                torch.ones([len(prompt_id)], dtype=text_input.dtype)
                * config.IGNORE_INDEX,
                target_id,
            ]
        )
        if len(text_input) > self.max_length:
            raise RuntimeError("too long text_input")
        label_id = int(sample.get("label_id", -1))
        return {
            "text_input": text_input,
            "label": label,
            "feature_texts": feature_texts,
            "feature_audio": feature_audio,
            "feature_visual": feature_visual,
            "modality_availability": torch.tensor(
                [True, self.use_audio, self.use_visual], dtype=torch.bool
            ),
            "feature_mask": feature_mask,
            "speaker_qmask": speaker_qmask,
            "sample_id": sample.get("sample_id", str(index)),
            "conv_id": str(sample.get("conv_id", "")),
            "turn_id": int(sample.get("turn_id", index)),
            "label_id": label_id,
            "label_names": self.label_names,
            "dataset": self.dataset_id,
            "dataset_id": self.dataset_id,
            "face_or_frame": self.face_or_frame,
        }

    def collater(self, instances):
        labels = []
        input_ids = []
        for instance in instances:
            input_id = instance["text_input"]
            label = instance["label"]
            label = torch.cat(
                [
                    torch.ones([1], dtype=input_id.dtype) * config.IGNORE_INDEX,
                    label,
                    torch.ones([1], dtype=input_id.dtype) * self.tokenizer.eos_token_id,
                ]
            )
            input_id = torch.cat(
                [
                    torch.ones([1], dtype=input_id.dtype) * self.tokenizer.bos_token_id,
                    input_id,
                    torch.ones([1], dtype=input_id.dtype) * self.tokenizer.eos_token_id,
                ]
            )
            labels.append(label)
            input_ids.append(input_id)
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=config.IGNORE_INDEX
        )
        batch = {
            "labels": labels,
            "input_ids": input_ids,
            "attention_masks": input_ids.ne(self.tokenizer.pad_token_id),
            "feature_texts": torch.stack([x["feature_texts"] for x in instances]),
            "feature_audios": torch.stack([x["feature_audio"] for x in instances]),
            "feature_visuals": torch.stack([x["feature_visual"] for x in instances]),
            "modality_availability": torch.stack(
                [x["modality_availability"] for x in instances]
            ),
            "feature_masks": torch.stack([x["feature_mask"] for x in instances]),
            "speaker_qmasks": torch.stack([x["speaker_qmask"] for x in instances]),
            "sample_ids": [x["sample_id"] for x in instances],
            "conv_ids": [x["conv_id"] for x in instances],
            "turn_ids": torch.tensor(
                [x["turn_id"] for x in instances], dtype=torch.long
            ),
            "label_ids": torch.tensor(
                [x["label_id"] for x in instances], dtype=torch.long
            ),
            "label_names": instances[0]["label_names"],
            "dataset": instances[0]["dataset"],
            "dataset_ids": [x["dataset_id"] for x in instances],
            "face_or_frame": instances[0]["face_or_frame"],
        }
        return batch
