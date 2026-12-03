import os, re, numpy as np, torch, torch.nn.functional as F


# ---------- 1. First-layer adaptation to 4 bands -------------------------------------
# Band roles for ArganSet: bands 1-4 = R, G, B, NIR  ->  BAND_ROLES = ['R', 'G', 'B', 'NIR']
def adapt_first_conv(w_rgb, band_roles):
    """w_rgb: pretrained [out, 3, k, k] in ImageNet R,G,B order -> [out, n_bands, k, k]
    in the dataset's band order. NIR starts as a copy of the red filter; rescaled by 3/n."""
    idx = {'R': 0, 'G': 1, 'B': 2, 'NIR': 0}
    w = torch.stack([w_rgb[:, idx[r]] for r in band_roles], dim=1)
    return w * 3.0 / len(band_roles)


# ---------- 2. Swin-UNet  <-  Swin-T ImageNet-1k (swin_tiny_patch4_window7_224) ----------
SWIN_URL = "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth"

def _resize_rel_bias(table, new_ws):
    # [(2*7-1)^2, heads] -> [(2*new_ws-1)^2, heads], bicubic (standard Swin practice)
    old = int(round(table.shape[0] ** 0.5)); new = 2 * new_ws - 1
    if old == new: return table
    t = table.T.reshape(1, -1, old, old)
    t = F.interpolate(t, size=(new, new), mode='bicubic', align_corners=False)
    return t.reshape(-1, new * new).T

def load_imagenet_swin(model, band_roles, ckpt_path="swin_tiny_patch4_window7_224.pth", copy_to_decoder=True):
    if not os.path.exists(ckpt_path):
        torch.hub.download_url_to_file(SWIN_URL, ckpt_path)
    sd = torch.load(ckpt_path, map_location='cpu')['model']
    new, msd = {}, model.state_dict()

    new['patch_embed.linear_embedding.weight'] = adapt_first_conv(sd['patch_embed.proj.weight'], band_roles)
    new['patch_embed.linear_embedding.bias'] = sd['patch_embed.proj.bias']

    for i, stage in enumerate(model.encoder_stages):
        for j, blk in enumerate(stage.blocks):
            src, dst = f'layers.{i}.blocks.{j}.', f'encoder_stages.{i}.blocks.{j}.'
            for n in ['norm1.weight', 'norm1.bias', 'attn.qkv.weight', 'attn.qkv.bias', 'attn.proj.weight',
                      'attn.proj.bias', 'norm2.weight', 'norm2.bias', 'mlp.fc1.weight', 'mlp.fc1.bias',
                      'mlp.fc2.weight', 'mlp.fc2.bias']:
                new[dst + n] = sd[src + n]
            new[dst + 'attn.relative_position_bias_table'] = _resize_rel_bias(
                sd[src + 'attn.relative_position_bias_table'], blk.attn.window_size)

    # Patch merging: Swin concatenates [x(0,0), x(1,0), x(0,1), x(1,1)] (row, col);
    # this model's rearrange gives [x(0,0), x(0,1), x(1,0), x(1,1)] -> reorder the 4 channel groups.
    perm = [0, 2, 1, 3]
    for i, down in enumerate(model.downsample_layers):
        C = down.norm.weight.shape[0] // 4
        reorder = lambda t: torch.cat([t[..., p * C:(p + 1) * C] for p in perm], dim=-1)
        new[f'downsample_layers.{i}.norm.weight'] = reorder(sd[f'layers.{i}.downsample.norm.weight'])
        new[f'downsample_layers.{i}.norm.bias'] = reorder(sd[f'layers.{i}.downsample.norm.bias'])
        new[f'downsample_layers.{i}.linear.weight'] = reorder(sd[f'layers.{i}.downsample.reduction.weight'])
        new[f'downsample_layers.{i}.linear.bias'] = torch.zeros_like(msd[f'downsample_layers.{i}.linear.bias'])

    # Decoder stages: seeded with the matching encoder stage, as in the official Swin-UNet
    if copy_to_decoder:
        L = len(model.encoder_stages)
        for k in range(len(model.decoder_stages)):
            i = L - 2 - k
            for key in list(new):
                if key.startswith(f'encoder_stages.{i}.'):
                    new[key.replace(f'encoder_stages.{i}.', f'decoder_stages.{k}.', 1)] = new[key]

    for k, v in new.items():
        assert msd[k].shape == v.shape, (k, msd[k].shape, v.shape)
    res = model.load_state_dict(new, strict=False)
    print(f"Swin-UNet: loaded {len(new)} pretrained tensors; "
          f"{len(res.missing_keys)} left random (upsampling, skip projections, head)")
    return model


# ---------- 3. SegFormer-B1  <-  MiT-B1 ImageNet-1k (Hugging Face nvidia/mit-b1) ----------
def _hf_state_dict(repo):
    from huggingface_hub import hf_hub_download
    try:
        from safetensors.torch import load_file
        return load_file(hf_hub_download(repo, "model.safetensors"))
    except Exception:
        return torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location='cpu')

def load_imagenet_segformer(model, band_roles, repo="nvidia/mit-b1"):
    raw = _hf_state_dict(repo)
    raw = {k[k.index('encoder.'):]: v for k, v in raw.items() if 'encoder.' in k}
    rules = [
        (r'^encoder\.patch_embeddings\.(\d)\.proj\.', lambda m: f'encoder.patch_embed{int(m[1])+1}.proj.'),
        (r'^encoder\.patch_embeddings\.(\d)\.layer_norm\.', lambda m: f'encoder.patch_embed{int(m[1])+1}.norm.'),
        (r'^encoder\.layer_norm\.(\d)\.', lambda m: f'encoder.norm{int(m[1])+1}.'),
        (r'^encoder\.block\.(\d)\.(\d+)\.', lambda m: f'encoder.block{int(m[1])+1}.{m[2]}.'),
    ]
    inner = [('layer_norm_1.', 'norm1.'), ('layer_norm_2.', 'norm2.'), ('attention.self.query.', 'attn.q.'),
             ('attention.self.sr.', 'attn.sr.'), ('attention.self.layer_norm.', 'attn.norm.'),
             ('attention.output.dense.', 'attn.proj.'), ('mlp.dense1.', 'mlp.fc1.'), ('mlp.dense2.', 'mlp.fc2.')]
    new, kv = {}, {}
    for k, v in raw.items():
        nk = k
        for pat, fn in rules:
            nk = re.sub(pat, fn, nk)
        for a, b in inner:
            nk = nk.replace(a, b)
        m = re.match(r'(.*)attention\.self\.(key|value)\.(weight|bias)$', nk)
        if m:  # this model uses one kv Linear = [key; value]
            kv.setdefault((m[1], m[3]), {})[m[2]] = v; continue
        new[nk] = v
    for (prefix, p), d in kv.items():
        new[f'{prefix}attn.kv.{p}'] = torch.cat([d['key'], d['value']], dim=0)
    new['encoder.patch_embed1.proj.weight'] = adapt_first_conv(new['encoder.patch_embed1.proj.weight'], band_roles)

    msd = model.state_dict()
    new = {k: v for k, v in new.items() if k in msd}
    for k, v in new.items():
        assert msd[k].shape == v.shape, (k, msd[k].shape, v.shape)
    enc_keys = [k for k in msd if k.startswith('encoder.')]
    missing_enc = [k for k in enc_keys if k not in new]
    assert not missing_enc, f"encoder weights not found in checkpoint: {missing_enc[:5]}"
    model.load_state_dict(new, strict=False)
    print(f"SegFormer: loaded all {len(new)} encoder tensors from {repo}; decoder head left random")
    return model
