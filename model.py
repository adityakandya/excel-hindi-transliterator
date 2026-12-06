#!/usr/bin/env python3
"""Model architecture adapted from IB-Emper/hindi-translit-v3 (MIT).

Original model card and source:
https://huggingface.co/IB-Emper/hindi-translit-v3

This file contains the model definition and checkpoint loader needed for
local CPU inference. The checkpoint is downloaded separately at app startup.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

DEFAULT_CONFIG = {
    "d_model": 384,
    "nhead": 6,
    "num_encoder_layers": 4,
    "num_decoder_layers": 4,
    "dim_feedforward": 1280,
    "dropout": 0.1,
    "max_len": 64,
}


class CharTokenizer:
    """Character tokenizer with the vocabulary stored in the checkpoint."""

    def __init__(self, vocab):
        if vocab[:4] != SPECIALS:
            raise ValueError("Checkpoint vocabulary has unexpected special tokens.")
        self.vocab = list(vocab)
        self.stoi = {char: index for index, char in enumerate(self.vocab)}

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, max_len, add_bos=True, add_eos=True):
        ids = [self.stoi.get(char, UNK) for char in text]
        budget = max_len - int(add_bos) - int(add_eos)
        ids = ids[:budget]
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids):
        output = []
        for index in ids:
            if index == EOS:
                break
            if index in (PAD, BOS):
                continue
            output.append(self.vocab[index] if index < len(self.vocab) else "")
        return "".join(output)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        divisor = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * divisor)
        pe[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, values):
        return values + self.pe[:, : values.size(1)]


class TranslitModel(nn.Module):
    def __init__(self, vocab_size, config=None):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        self.config = cfg

        dimension = cfg["d_model"]
        self.embed = nn.Embedding(vocab_size, dimension, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, mean=0.0, std=dimension ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()

        self.pos = PositionalEncoding(
            dimension,
            max_len=max(128, cfg["max_len"] * 2),
        )
        self.transformer = nn.Transformer(
            d_model=dimension,
            nhead=cfg["nhead"],
            num_encoder_layers=cfg["num_encoder_layers"],
            num_decoder_layers=cfg["num_decoder_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            batch_first=True,
            norm_first=True,
        )
        self.out = nn.Linear(dimension, vocab_size, bias=False)
        self.out.weight = self.embed.weight
        self.scale = math.sqrt(dimension)

    def forward(self, src, tgt_in):
        src_padding = src == PAD
        tgt_padding = tgt_in == PAD
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.size(1), device=tgt_in.device
        )
        source_embedding = self.pos(self.embed(src) * self.scale)
        target_embedding = self.pos(self.embed(tgt_in) * self.scale)
        hidden = self.transformer(
            source_embedding,
            target_embedding,
            tgt_mask=causal_mask,
            src_key_padding_mask=src_padding,
            tgt_key_padding_mask=tgt_padding,
            memory_key_padding_mask=src_padding,
        )
        return self.out(hidden)

    def encode_src(self, src):
        src_padding = src == PAD
        source_embedding = self.pos(self.embed(src) * self.scale)
        memory = self.transformer.encoder(
            source_embedding,
            src_key_padding_mask=src_padding,
        )
        return memory, src_padding

    def decode_step(self, memory, memory_padding, target_input):
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            target_input.size(1), device=target_input.device
        )
        target_embedding = self.pos(self.embed(target_input) * self.scale)
        hidden = self.transformer.decoder(
            target_embedding,
            memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=memory_padding,
        )
        return self.out(hidden)


def load_checkpoint(path, map_location="cpu"):
    """Load the official model checkpoint on CPU by default."""
    checkpoint = torch.load(
        Path(path),
        map_location=map_location,
        # The checkpoint contains only tensors and basic Python containers.
        # Keep PyTorch's restricted loader enabled instead of unpickling
        # arbitrary Python objects from a downloaded model file.
        weights_only=True,
    )
    tokenizer = CharTokenizer(checkpoint["vocab"])
    model = TranslitModel(len(tokenizer), checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, tokenizer, checkpoint.get("extra", {})
