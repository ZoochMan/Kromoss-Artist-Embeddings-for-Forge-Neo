from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from weakref import ref

import gradio as gr
import torch

from modules import paths_internal, prompt_parser, scripts, shared

from kromoss_artist_extension.artist_store import (
    artists_summary,
    extract_artists_from_prompt,
    inject_artist_prefix,
    load_table_and_vocab,
    parse_artists,
)

log = logging.getLogger("kromoss_artist_embeddings")

# Per-token rows NegPip (DiT) stores beside "crossattn", with the neutral value
# for a token that carries no weight. They are 1:1 with the token axis, so a
# prepended artist prefix needs the same number of neutral rows in front.
_NEUTRAL_TOKEN_ROWS = {"c_negpip_mask": 1.0, "c_negpip_bias": 0.0}
_warned_unaligned: set[str] = set()


def _prefix_tensor(context, table, vocab, artists, mode, strength):
    # The MOSS engine returns [L, 4096]; accept [B, L, 4096] too.
    if context.ndim == 2:
        return inject_artist_prefix(context.unsqueeze(0), table, vocab, artists, mode=mode, strength=strength).squeeze(0)
    return inject_artist_prefix(context, table, vocab, artists, mode=mode, strength=strength)


def _inject_into_cond(cond, table, vocab, artists, mode, strength):
    """Prepend artist vectors to one schedule's conditioning.

    Handles the plain tensor and the dict form ({"crossattn": ..., plus NegPip's
    per-token rows}). Anything unrecognised is returned unchanged.
    """
    if not isinstance(cond, dict):
        if not torch.is_tensor(cond) or cond.ndim not in (2, 3):
            return cond
        return _prefix_tensor(cond, table, vocab, artists, mode, strength)

    context = cond.get("crossattn")
    if not torch.is_tensor(context) or context.ndim not in (2, 3):
        return cond

    axis = context.ndim - 2
    old_length = int(context.shape[axis])
    new_context = _prefix_tensor(context, table, vocab, artists, mode, strength)
    added = int(new_context.shape[axis]) - old_length

    result = dict(cond)
    result["crossattn"] = new_context
    for key, value in cond.items():
        if key == "crossattn" or not torch.is_tensor(value):
            continue
        neutral = _NEUTRAL_TOKEN_ROWS.get(key)
        if neutral is not None and value.ndim == context.ndim and int(value.shape[axis]) == old_length:
            shape = list(value.shape)
            shape[axis] = added
            result[key] = torch.cat((value.new_full(shape, neutral), value), dim=axis)
        elif value.ndim >= 2 and old_length in value.shape[:axis + 1]:
            # A per-token tensor we cannot align; leave the schedule alone.
            if key not in _warned_unaligned:
                _warned_unaligned.add(key)
                log.warning("Conditioning key %r looks per-token but is unknown; artists skipped for it", key)
            return cond
    return result


def _embedding_files() -> list[tuple[str, str]]:
    roots: list[Path] = []
    configured = getattr(shared.cmd_opts, "embeddings_dir", None)
    if configured:
        roots.append(Path(configured))
    roots.extend(
        [
            Path(paths_internal.models_path) / "embeddings",
            Path(paths_internal.models_path) / "artist_embeddings",
            Path(__file__).resolve().parents[3] / "kromoss-artist-embeddings",
        ]
    )

    found: dict[str, tuple[str, str]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        try:
            files = sorted(root.rglob("*.safetensors")) if root.name == "kromoss-artist-embeddings" else sorted(root.glob("*.safetensors"))
        except OSError:
            log.warning("Could not list artist embedding directory %s", root, exc_info=True)
            continue
        for path in files:
            real_path = str(path.resolve())
            if real_path in found:
                continue
            try:
                label = f"{path.parent.name}/{path.name}"
                found[real_path] = (label, real_path)
            except OSError:
                continue
    return sorted(found.values(), key=lambda item: ("artist_embeddings_nolora" not in item[0].lower(), item[0].lower()))


class KromossArtists(scripts.Script):
    alwayson = True
    section = "custom"

    def title(self):
        return "Kromoss Artist Embeddings"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        choices = _embedding_files()
        if choices:
            selected = next((value for label, value in choices if "artist_embeddings_nolora" in label.lower()), choices[0][1])
        else:
            choices = [("No .safetensors files found in models/embeddings or models/artist_embeddings", "")]
            selected = ""

        with gr.Accordion(self.title(), open=False):
            enabled = gr.Checkbox(
                label="Enable Kromoss artist embeddings",
                value=False,
                elem_id=self.elem_id("enabled"),
            )
            automatic = gr.Checkbox(
                label="Automatically read @artists from the positive prompt",
                value=True,
                elem_id=self.elem_id("automatic"),
            )
            embedding_file = gr.Dropdown(
                label="Artist embeddings table",
                choices=choices,
                value=selected,
                interactive=bool(selected),
                elem_id=self.elem_id("embedding_file"),
            )
            artists = gr.Textbox(
                label="Artists (manual / additional)",
                placeholder="Optional: @wlop, @yuumei:0.8",
                lines=1,
                elem_id=self.elem_id("artists"),
            )
            with gr.Row():
                mode = gr.Dropdown(
                    label="Mode",
                    choices=["concat", "blend"],
                    value="concat",
                    elem_id=self.elem_id("mode"),
                )
                strength = gr.Slider(
                    label="Strength",
                    minimum=0.0,
                    maximum=2.0,
                    step=0.05,
                    value=1.0,
                    elem_id=self.elem_id("strength"),
                )
        return [enabled, automatic, embedding_file, artists, mode, strength]

    @staticmethod
    def _is_moss_image(engine) -> bool:
        cls = type(engine)
        return cls.__name__ == "MOSSImage" and cls.__module__.endswith("diffusion_engine.moss_image")

    def process(self, p, enabled, automatic, embedding_file, artists_text, mode, strength):
        self._restore(p)
        if not enabled:
            return
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            return
        if not isfinite(strength) or not 0 < strength <= 2:
            return
        if not self._is_moss_image(p.sd_model) or mode not in {"concat", "blend"}:
            return
        if not embedding_file:
            log.warning("No Kromoss artist embedding table is selected")
            return

        try:
            path = str(Path(embedding_file).resolve())
            if path not in {value for _, value in _embedding_files()}:
                raise ValueError("Select an artist table from the dropdown")
            table, vocab = load_table_and_vocab(path)
            parsed, unknown = parse_artists(str(artists_text or ""), vocab)
            if unknown:
                log.warning("Unknown Kromoss artist(s) skipped: %s", ", ".join(unknown))
            if not parsed and not automatic:
                log.warning("No known artists were selected; conditioning is unchanged")
                return
        except Exception:
            log.exception("Unable to load Kromoss artist embeddings; conditioning is unchanged")
            return

        # Forge's shared conditioning cache key does not include these controls
        # or detected @artist tags. Give this job private empty caches so an
        # earlier result for the same cleaned prompt cannot mask a new artist.
        for cache_name in ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc"):
            if hasattr(p, cache_name):
                setattr(p, cache_name, [None, None, None])

        original = p.get_conds_with_caching
        original_function = getattr(original, "__func__", None)
        if original_function is None:
            log.warning("Unable to hook conditioning cache on this Forge Neo build")
            return
        had_instance_value = "get_conds_with_caching" in p.__dict__
        old_instance_value = p.__dict__.get("get_conds_with_caching") if had_instance_value else None
        # Wrap the job, not the shared model. Leave Forge's caches unmodified.
        owner = ref(p)

        def encode_with_artists(function, required_prompts, *args, **kwargs):
            job = owner()
            if job is None:
                raise RuntimeError("The Kromoss conditioning job has ended")
            is_positive_multicond = (
                function is prompt_parser.get_multicond_learned_conditioning
                and not getattr(required_prompts, "is_negative_prompt", False)
                and self._is_moss_image(job.sd_model)
            )
            artists_by_prompt: list[list] = []
            prompts_for_encoding = required_prompts
            if is_positive_multicond:
                cleaned_prompts = []
                for prompt in required_prompts:
                    clean_parts = []
                    artists_by_prompt.append([])
                    for part in prompt_parser.re_AND.split(str(prompt)):
                        if automatic:
                            cleaned, found = extract_artists_from_prompt(part, vocab)
                        else:
                            cleaned, found = part, []
                        clean_parts.append(cleaned)
                        artists_by_prompt[-1].append([*parsed, *found])
                    cleaned_prompts.append(" AND ".join(clean_parts))

                if not any(artists_by_prompt):
                    return original_function(job, function, required_prompts, *args, **kwargs)

                # Pass a copy to Forge's prompt parser so the original prompt,
                # infotext and negative prompt remain unchanged.
                if cleaned_prompts != list(required_prompts):
                    prompts_for_encoding = prompt_parser.SdConditioning(cleaned_prompts, copy_from=required_prompts)

            encoded = original_function(job, function, prompts_for_encoding, *args, **kwargs)
            if not is_positive_multicond:
                return encoded

            batch = []
            summaries = []
            for prompt_index, entries in enumerate(encoded.batch):
                prompt_artists = artists_by_prompt[prompt_index] if prompt_index < len(artists_by_prompt) else []
                row = []
                for entry_index, entry in enumerate(entries):
                    entry_artists = prompt_artists[entry_index] if entry_index < len(prompt_artists) else parsed
                    if not entry_artists:
                        row.append(entry)
                        continue
                    schedules = []
                    for schedule in entry.schedules:
                        schedules.append(schedule._replace(cond=_inject_into_cond(schedule.cond, table, vocab, entry_artists, mode, strength)))
                    row.append(prompt_parser.ComposableScheduledPromptConditioning(schedules, entry.weight))
                    summaries.extend(entry_artists)
                batch.append(row)
            if summaries and getattr(job, "extra_generation_params", None) is not None:
                unique = {}
                for item in summaries:
                    unique[(item.name, item.weight)] = item
                job.extra_generation_params["Kromoss Artists"] = artists_summary(list(unique.values()))
                job.extra_generation_params["Kromoss Artist Mode"] = mode
                job.extra_generation_params["Kromoss Artist Strength"] = strength
            return prompt_parser.MulticondLearnedConditioning(encoded.shape, batch)

        p.get_conds_with_caching = encode_with_artists
        p._kromoss_artists_hook = (encode_with_artists, had_instance_value, old_instance_value)

    def postprocess(self, p, processed, *args):
        self._restore(p)

    @staticmethod
    def _restore(p):
        hook = p.__dict__.pop("_kromoss_artists_hook", None)
        if hook is not None and p.__dict__.get("get_conds_with_caching") is hook[0]:
            if not hook[1]:
                del p.__dict__["get_conds_with_caching"]
            else:
                p.__dict__["get_conds_with_caching"] = hook[2]
