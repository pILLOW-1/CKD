# mmdet/models/backbones/swin_transformer_vpt.py

from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from mmengine.model import ModuleList

from mmdet.models.backbones.swin import SwinTransformer
from mmdet.registry import MODELS


@MODELS.register_module()
class SwinTransformerVPT(SwinTransformer):

    def __init__(self, prompt_cfg=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.prompt_cfg = prompt_cfg
        self.num_prompts = prompt_cfg.get("NUM_TOKENS", 5)
        self.prompt_location = prompt_cfg.get("LOCATION", "prepend")
        self.prompt_dropout = nn.Dropout(prompt_cfg.get("DROPOUT", 0.0))
        embed_dim = kwargs.get("embed_dims", 96)

        if prompt_cfg.get("PROJECT", -1) > -1:
            self.prompt_proj = nn.Linear(prompt_cfg["PROJECT"], embed_dim)
        else:
            self.prompt_proj = nn.Identity()

        val = 0.02
        self.prompt_embeddings = nn.Parameter(
            torch.zeros(1, self.num_prompts, embed_dim))
        nn.init.uniform_(self.prompt_embeddings.data, -val, val)

        if prompt_cfg.get("DEEP", False):
            self.deep_prompt_embeddings = nn.ParameterList()
            for i, d in enumerate(self.depths):
                prompt = nn.Parameter(torch.zeros(d, self.num_prompts, embed_dim * (2 ** i)))
                nn.init.uniform_(prompt.data, -val, val)
                self.deep_prompt_embeddings.append(prompt)
        else:
            self.deep_prompt_embeddings = None

    def incorporate_prompt(self, x):
        B = x.shape[0]
        x, hw_shape = self.patch_embed(x)

        prompt = self.prompt_dropout(
            self.prompt_proj(self.prompt_embeddings.expand(B, -1, -1)))

        if self.prompt_location == "prepend":
            x = torch.cat((prompt, x), dim=1)
        elif self.prompt_location == "add":
            x = x + prompt
        else:
            raise ValueError(f"Unsupported prompt location: {self.prompt_location}")
        x = self.drop_after_pos(x)
        return x, hw_shape

    def forward(self, x):
        x, hw_shape = self.incorporate_prompt(x)

        outs = []
        for i, stage in enumerate(self.stages):
            if self.deep_prompt_embeddings is not None:
                deep_prompt = self.deep_prompt_embeddings[i]
                for j, block in enumerate(stage.blocks):
                    prompt = self.prompt_dropout(deep_prompt[j].unsqueeze(0).expand(x.shape[0], -1, -1))
                    x = torch.cat((prompt, x), dim=1)
                    x = block(x, hw_shape)
            else:
                x, hw_shape, out, out_hw_shape = stage(x, hw_shape)

            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                out = out.view(-1, *out_hw_shape, self.num_features[i]).permute(0, 3, 1, 2).contiguous()
                outs.append(out)

        return outs

    def train(self, mode=True):
        super().train(mode)
        if mode:
            # Freeze everything except prompt
            for name, param in self.named_parameters():
                if "prompt" not in name:
                    param.requires_grad = False
