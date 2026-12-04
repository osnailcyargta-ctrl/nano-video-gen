"""Small seq2seq transformer (encoder-decoder) that converts a free-form prompt
(English or Indonesian) into the canonical tag string the video model understands.
Trained from scratch on a generated paraphrase corpus."""
import math
import torch
import torch.nn as nn

from ..config import PC_D, PC_ENC_LAYERS, PC_DEC_LAYERS, PC_HEADS, PC_FF


def _pe(d, max_len=64):
    pe = torch.zeros(max_len, d)
    pos = torch.arange(max_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[: , :d // 2] if d % 2 == 0 else torch.cos(pos * div)
    return pe


class PromptConverter(nn.Module):
    def __init__(self, vocab_size, d=PC_D, enc_layers=PC_ENC_LAYERS, dec_layers=PC_DEC_LAYERS,
                 heads=PC_HEADS, ff=PC_FF, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.register_buffer("pe", _pe(d), persistent=False)
        self.out = nn.Linear(d, vocab_size)
        e_layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True,
                                             norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(e_layer, enc_layers)
        d_layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True,
                                             norm_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(d_layer, dec_layers)

    def _embed(self, ids):
        return self.emb(ids) + self.pe[: ids.size(1)]

    def encode(self, src):
        x = self._embed(src)
        pad = src == 0
        x = self.encoder(x, src_key_padding_mask=pad)
        return x, pad

    def forward(self, src, tgt_in):
        mem, pad = self.encode(src)
        n = tgt_in.size(1)
        causal = torch.triu(torch.ones(n, n, device=src.device, dtype=torch.bool), 1)
        y = self.decoder(self._embed(tgt_in), mem, tgt_mask=causal,
                         memory_key_padding_mask=pad)
        return self.out(y)

    @torch.no_grad()
    def greedy_decode(self, src, bos, eos, max_out=14):
        mem, pad = self.encode(src)
        ys = torch.full((src.size(0), 1), bos, dtype=torch.long, device=src.device)
        for _ in range(max_out - 1):
            n = ys.size(1)
            causal = torch.triu(torch.ones(n, n, device=src.device, dtype=torch.bool), 1)
            y = self.decoder(self._embed(ys), mem, tgt_mask=causal,
                             memory_key_padding_mask=pad)
            nxt = self.out(y[:, -1]).argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            if ((nxt == eos).all()):
                break
        return ys
