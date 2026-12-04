# Precomputed-feature input format

Each split JSON contains a list of target utterance records. The following is
a schema illustration; it is not an experimental example or measured result:

```json
[
  {
    "sample_id": "conversation_001_turn_002",
    "conv_id": "conversation_001",
    "turn_id": 2,
    "speaker": "Speaker_A",
    "text": "Utterance text",
    "input": "Original instruction with from <happy, sad, neutral, angry, excited, frustrated>:",
    "target": "neutral",
    "label_id": 2,
    "multimodal": {
      "features_path": "conversation_001.npz",
      "features_index": 2,
      "text_keys": ["textf1", "textf2", "textf3", "textf4"],
      "audio_key": "audio",
      "visual_key": "visual"
    }
  }
]
```

The released annotations store repository-relative paths such as
`data/iemocap/features/Ses01F_impro01.npz`. The loader first resolves the
basename under the configured `feature_root`, falling back to `features_path`
as written when run from the repository root. Arrays in each bundle are
indexed by utterance/turn. The four text arrays each have
1024 features. The main configs select textf1, but the existing loader reads
all four text arrays. Audio features have 1582 dimensions for IEMOCAP and 300
for MELD; visual features have 342 dimensions.

The exact target strings and label_id order are:

- IEMOCAP: happy, sad, neutral, angry, excited, frustrated.
- MELD: neutral, surprise, fear, sad, joyful, disgust, angry.

label_id must be the zero-based index into the relevant order; it supervises
the auxiliary modality classifiers. The LLM target is target followed by ###.

The dataset reconstructs the dialogue instruction from conv_id, turn_id,
speaker and text. It reads the label-option order from the input field in the
first record, preserving that order. Use the original split annotations to
retain the original prompts. The target's context is limited to the same
conversation and the configured history window.

Feature sequences are left padded with zeros. A feature mask marks valid
turns and a speaker mask identifies the speaker at each valid turn. The
allocated lengths are max_context_window + 1, i.e. 17 for IEMOCAP and 13 for
MELD in the released configs. Earlier padding positions remain masked.

Use canonical split annotations as context_annotation_path when evaluating
a sampled list. Do not combine train and test conversations to construct
context.
