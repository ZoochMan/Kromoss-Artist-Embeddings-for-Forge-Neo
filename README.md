# Forge Neo Kromoss Artist Embeddings

Minimal Forge Neo extension for applying `artist_embeddings_nolora.safetensors`
to positive Kromoss / MOSS-Image prompts. It reads the vocab from the safetensors
header (`vocab_json` and `vocab_sha256`) and supports an optional matching
`<stem>.json` sidecar. The table contains fp32 `[N, 4096]` Qwen3.5 hidden-space
vectors; this extension does not require an artist LoRA.

## Install and use

1. Clone this extension into `extensions/sd-forge-kromoss-artists/` and restart
   Forge Neo.
2. Put artist `.safetensors` tables in `models/embeddings/` or
   `models/artist_embeddings/`.
3. Load a Kromoss / MOSS-Image model. Open the collapsed **Kromoss Artist
   Embeddings** panel and enable it. **Automatically read @artists from the
   positive prompt** is on by default: write e.g. `portrait by @wlop and
   @yuumei:0.8` directly in the positive prompt. Known artist tags are removed
   before Qwen encodes the remaining text. Unknown @-mentions are left alone.
4. Choose `concat` or `blend`, set strength, then generate. The panel and enable
   option are off by default. You can turn off automatic reading and instead
   enter names in **Artists (manual / additional)**. Manual names are added to
   any automatically detected names. Leave that field empty and use no
   @artist tags in the positive prompt (or set strength to `0.0`) for a no-op.

## How it works

The implementation lives in `kromoss_artist_extension/artist_store.py`; the
`lib/artist_store.py` path is a compatibility import shim that avoids a generic
`lib` package name collision with other Forge extensions.

Only positive conditioning is changed. Negative conditioning is passed through
untouched. Other model families are not hooked. `concat` adds one prefix token
per artist (or the table's per-artist token count); `blend` creates a single
weighted token when each selected artist has one token. Multiple-token tables
blend by token slot when counts match, and mean-pool first if they differ.

Forge Neo's current MOSS-Image path accepts only the Qwen context tensor and
does not expose ComfyUI's `context_attention_bias` field. Therefore this v1
scales prefix vector magnitudes for `strength` and for individual weights in
`concat`; in multi-artist `blend`, individual weights set the mixing ratio. It
does not implement `(phrase:weight)` prompt weighting or long-prompt length
compensation. The prefix is cast to the context's device and dtype before
concatenation.

## Compatibility with NegPip (DiT)

When `extensions/neo-krea2-negpip` is active, the `MOSSImage` conditioning is a
dict `{"crossattn": tensor, "c_negpip_mask": tensor, "c_negpip_bias": tensor}`
instead of a plain tensor. The artist prefix is inserted into `crossattn` as
usual; `c_negpip_mask` receives the same number of neutral (`1.0`) prefix rows
and `c_negpip_bias` receives neutral (`0.0`) rows, so the token lengths stay
consistent and the DiT's per-token weighting applies only to the original
prompt tokens, not to the artist prefix. No change to NegPip is required.

## CPU smoke check

From the Forge Neo root, use its Python environment:

```powershell
.\venv\Scripts\python.exe extensions\sd-forge-kromoss-artists\tests\smoke_test.py --cpu
```

The smoke check loads the real table and verifies `concat` gives `[1, 14, 4096]`,
`blend` gives `[1, 13, 4096]`, and empty/zero-strength inputs remain
`[1, 12, 4096]`.

## Minor Disclaimer
This is my first Github project, so let me know if there is any glaring issues with this in the pull requests!

## Upstream and weights license

The loader and prefix behavior are based on the standalone inference logic in
[lodestones/kromoss-artist-embeddings](https://huggingface.co/lodestones/kromoss-artist-embeddings),
whose README states that its code, including the ComfyUI node pack, is MIT
licensed. The embedding weights have separate **CC BY-NC 4.0** terms: personal,
educational, and research use only; commercial use is not permitted. The
original artists retain rights to their works. Review the upstream repository
terms before using or redistributing the weights. Download the weights from the
upstream repository; they are not bundled with this extension.
