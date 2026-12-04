"\nAdapted from salesforce@LAVIS. Below is the original copyright:\n Copyright (c) 2023, salesforce.com, inc.\n All rights reserved.\n SPDX-License-Identifier: BSD-3-Clause\n For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause\n"

import contextlib
import torch
from myMiD.models.base_model import BaseModel


class Blip2Base(BaseModel):
    def maybe_autocast(self, dtype=None):
        enable_autocast = self.device != torch.device("cpu")
        if dtype is None:
            dtype = getattr(self, "llm_autocast_dtype", torch.float16)
        if enable_autocast:
            if torch.__version__.startswith("2.4.0"):
                return torch.amp.autocast("cuda", dtype=dtype)
            elif torch.__version__.startswith("2.1.0"):
                return torch.cuda.amp.autocast(dtype=dtype)
            else:
                assert 1 == 0, f"unsupport torch version"
        else:
            return contextlib.nullcontext()
