from safetensors import safe_open
with safe_open('weights/ltx-2.3/ltx-2.3-22b-distilled.safetensors', 'pt') as f:
    keys = list(f.keys())
    vae_keys = [k for k in keys if 'vae.encoder' in k]
    print(f'VAE encoder keys: {len(vae_keys)}')
    if vae_keys:
        print('Sample keys:', vae_keys[:3])