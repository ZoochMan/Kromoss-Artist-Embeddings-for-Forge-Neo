"""Compatibility entry point; implementation lives in the namespaced package."""

from kromoss_artist_extension.artist_store import (
    ArtistVocab,
    ParsedArtist,
    artists_summary,
    build_artist_prefix,
    extract_artists_from_prompt,
    inject_artist_prefix,
    load_table_and_vocab,
    parse_artists,
)

__all__ = [
    "ArtistVocab",
    "ParsedArtist",
    "artists_summary",
    "build_artist_prefix",
    "extract_artists_from_prompt",
    "inject_artist_prefix",
    "load_table_and_vocab",
    "parse_artists",
]
