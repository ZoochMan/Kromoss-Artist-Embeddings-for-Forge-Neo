"""CPU-only smoke test for the local Kromoss embedding table."""
from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

import torch

EXTENSION_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = EXTENSION_ROOT.parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(EXTENSION_ROOT))

from modules import prompt_parser  # noqa: E402
from kromoss_artist_extension.artist_store import (  # noqa: E402
    extract_artists_from_prompt,
    inject_artist_prefix,
    load_table_and_vocab,
    parse_artists,
)

SCRIPT_PATH = EXTENSION_ROOT / "scripts" / "kromoss_artists.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("kromoss_artists_smoke", SCRIPT_PATH)
SCRIPT_MODULE = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(SCRIPT_MODULE)


def main() -> None:
    table_path = REPOSITORY_ROOT / "kromoss-artist-embeddings" / "artist_embeddings_nolora.safetensors"
    table, vocab = load_table_and_vocab(table_path)
    assert table.device.type == "cpu"
    assert table.shape[1] == 4096

    artist_names = vocab.artists[:2]
    parsed, unknown = parse_artists(", ".join(f"@{name}" for name in artist_names), vocab)
    assert len(parsed) == 2 and not unknown
    weighted, unknown = parse_artists(f"@{artist_names[0]}:1.25", vocab)
    assert len(weighted) == 1 and weighted[0].weight == 1.25 and not unknown
    prompt = f"portrait, @{artist_names[0]}, @{artist_names[1]}:0.8, detailed"
    cleaned_prompt, prompt_artists = extract_artists_from_prompt(prompt, vocab)
    assert cleaned_prompt == "portrait, detailed", cleaned_prompt
    assert len(prompt_artists) == 2 and prompt_artists[1].weight == 0.8
    unknown_prompt, none = extract_artists_from_prompt("portrait by @not_in_this_table", vocab)
    assert unknown_prompt == "portrait by @not_in_this_table" and not none

    conditioning = torch.zeros((1, 12, 4096), dtype=torch.bfloat16, device="cpu")
    concat = inject_artist_prefix(conditioning, table, vocab, parsed, mode="concat", strength=1.0)
    blend = inject_artist_prefix(conditioning, table, vocab, parsed, mode="blend", strength=1.0)
    empty = inject_artist_prefix(conditioning, table, vocab, [], mode="concat", strength=1.0)
    zero_strength = inject_artist_prefix(conditioning, table, vocab, parsed, mode="concat", strength=0.0)

    assert concat.shape == (1, 14, 4096), concat.shape
    assert blend.shape == (1, 13, 4096), blend.shape
    assert empty.shape == (1, 12, 4096) and empty is conditioning
    assert zero_strength.shape == (1, 12, 4096) and zero_strength is conditioning

    # Exercise the actual Forge extension wrapper and prove negative prompt
    # conditionings are untouched while positive multicond schedules get prefixes.
    model_type = type("MOSSImage", (), {"__module__": "backend.diffusion_engine.moss_image"})
    model = model_type()

    class Processing:
        sd_model = model
        extra_generation_params = {}

        def get_conds_with_caching(self, function, required_prompts, *args, **kwargs):
            self.last_prompts = required_prompts
            if function is prompt_parser.get_multicond_learned_conditioning:
                rows = []
                for _ in required_prompts:
                    schedule = [prompt_parser.ScheduledPromptConditioning(10, conditioning)]
                    entry = prompt_parser.ComposableScheduledPromptConditioning(schedule, 1.0)
                    rows.append([entry])
                return prompt_parser.MulticondLearnedConditioning((len(rows),), rows)
            return [[prompt_parser.ScheduledPromptConditioning(10, conditioning)]]

    processing = Processing()
    extension = SCRIPT_MODULE.KromossArtists()
    original_method = processing.get_conds_with_caching
    extension.process(processing, True, True, str(table_path), "", "concat", 1.0)

    negative_result = processing.get_conds_with_caching(
        prompt_parser.get_learned_conditioning,
        prompt_parser.SdConditioning(["negative"], is_negative_prompt=True),
    )
    positive_result = processing.get_conds_with_caching(
        prompt_parser.get_multicond_learned_conditioning,
        prompt_parser.SdConditioning([f"portrait by @{artist_names[0]}, @{artist_names[1]}:0.8, detailed", f"landscape by @{artist_names[1]}:0.8"]),
    )
    assert negative_result[0][0].cond is conditioning
    positive_cond = positive_result.batch[0][0].schedules[0].cond
    assert positive_cond.shape == (1, 14, 4096)
    second_positive_cond = positive_result.batch[1][0].schedules[0].cond
    assert second_positive_cond.shape == (1, 13, 4096)
    assert processing.last_prompts == ["portrait by, detailed", "landscape by"]
    assert torch.equal(positive_cond[0, 0], table[vocab.offsets[parsed[0].index]].to(torch.bfloat16))
    expected_second = table[vocab.offsets[parsed[1].index]].mul(0.8).to(torch.bfloat16)
    assert torch.allclose(second_positive_cond[0, 0], expected_second, atol=0.01, rtol=0.01)
    extension.postprocess(processing, None)
    assert processing.get_conds_with_caching.__func__ == original_method.__func__
    for model, text, strength in ((object(), "@test", 1.0), (model, "@test", 0.0)):
        processing.sd_model = model
        extension.process(processing, True, True, str(table_path), text, "concat", strength)
        assert processing.get_conds_with_caching == original_method
    processing.sd_model = model
    extension.process(processing, True, False, str(table_path), "", "concat", 1.0)
    assert processing.get_conds_with_caching == original_method
    # NegPip (DiT) makes conditioning a dict of per-token rows beside "crossattn".
    tokens = 12
    negpip_mask = torch.ones((tokens, 1), dtype=torch.bfloat16)
    negpip_mask[3] = -1.0
    negpip_bias = torch.zeros((tokens, 1), dtype=torch.bfloat16)
    negpip_bias[5] = 2.0
    negpip_cond = {"crossattn": torch.randn((tokens, 4096), dtype=torch.bfloat16), "c_negpip_mask": negpip_mask, "c_negpip_bias": negpip_bias}

    class NegpipProcessing(Processing):
        def get_conds_with_caching(self, function, required_prompts, *args, **kwargs):
            self.last_prompts = required_prompts
            if function is prompt_parser.get_multicond_learned_conditioning:
                rows = []
                for _ in required_prompts:
                    schedule = [prompt_parser.ScheduledPromptConditioning(10, negpip_cond)]
                    rows.append([prompt_parser.ComposableScheduledPromptConditioning(schedule, 1.0)])
                return prompt_parser.MulticondLearnedConditioning((len(rows),), rows)
            return [[prompt_parser.ScheduledPromptConditioning(10, negpip_cond)]]

    negpip_processing = NegpipProcessing()
    extension.process(negpip_processing, True, True, str(table_path), "", "concat", 1.0)
    negpip_negative = negpip_processing.get_conds_with_caching(
        prompt_parser.get_learned_conditioning,
        prompt_parser.SdConditioning(["negative"], is_negative_prompt=True),
    )
    assert negpip_negative[0][0].cond is negpip_cond
    negpip_positive = negpip_processing.get_conds_with_caching(
        prompt_parser.get_multicond_learned_conditioning,
        prompt_parser.SdConditioning([f"portrait by @{artist_names[0]}, @{artist_names[1]}"]),
    )
    result = negpip_positive.batch[0][0].schedules[0].cond
    prefix_rows = result["crossattn"].shape[0] - tokens
    assert prefix_rows == 2, prefix_rows
    assert torch.equal(result["crossattn"][prefix_rows:], negpip_cond["crossattn"])
    assert result["c_negpip_mask"].shape == (tokens + prefix_rows, 1)
    assert result["c_negpip_bias"].shape == (tokens + prefix_rows, 1)
    assert torch.all(result["c_negpip_mask"][:prefix_rows] == 1.0) and torch.all(result["c_negpip_bias"][:prefix_rows] == 0.0)
    assert torch.equal(result["c_negpip_mask"][prefix_rows:], negpip_mask)
    assert torch.equal(result["c_negpip_bias"][prefix_rows:], negpip_bias)
    assert negpip_cond["crossattn"].shape[0] == tokens
    extension.postprocess(negpip_processing, None)

    # Unrecognised dict shapes pass through untouched instead of raising.
    odd = {"something": torch.zeros(3)}
    assert SCRIPT_MODULE._inject_into_cond(odd, table, vocab, parsed, "concat", 1.0) is odd

    print(f"CPU smoke test passed: artists={artist_names}, concat={tuple(concat.shape)}, blend={tuple(blend.shape)}")


if __name__ == "__main__":
    main()
