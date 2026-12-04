"\nAdapted from salesforce@LAVIS. Below is the original copyright:\n Copyright (c) 2023, salesforce.com, inc.\n All rights reserved.\n SPDX-License-Identifier: BSD-3-Clause\n For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause\n"

from transformers import AutoTokenizer
import config


def load_tokenizer_from_LLM(model_name):
    if model_name in ["Baichuan2", "Qwen3_8B"]:
        tokenizer = AutoTokenizer.from_pretrained(
            config.PATH_TO_LLM[model_name], use_fast=False, trust_remote_code=True
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config.PATH_TO_LLM[model_name], use_fast=False
        )
    if model_name in ["Qwen2", "Qwen25", "Qwen3_8B"]:
        tokenizer.bos_token = "<|im_start|>"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens([config.DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_AUDIO_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_FRAME_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_FACE_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_TEXT_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_MULTI_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_SYMBOL_PATCH_TOKEN], special_tokens=True)
    tokenizer.add_tokens([config.DEFAULT_RELATION_PATCH_TOKEN], special_tokens=True)
    return tokenizer
