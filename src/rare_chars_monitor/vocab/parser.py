"""Tokenizer-agnostic vocabulary parser for vLLM in-memory tokenizers and local model files."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..detector.tool_spans import SPAN_RELEVANT_PIECES, detect_span_markers
from .tables import (
    CI,
    DEFAULT_MODEL_PATH,
    THINK_MARKERS,
    RareModel,
    VocabBundle,
    build_rare_tables,
    load_rare_model,
    load_safe_npz,
    validate_tables,
)

_FALLBACK_TOK_FILES = (
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
    "tiktoken.model",
    "tokenizer_config.json",
)


def _byte_decoder() -> Dict[str, int]:
    """Inverse of GPT-2 bytes_to_unicode mapping (ByteLevel BPE alphabet -> byte 0..255)."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {chr(c): b for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _iter_steps(node: Any):
    if isinstance(node, dict):
        items = (node.get("decoders") or node.get("pre_tokenizers") or ()) if node.get("type") == "Sequence" else (node,)
        for sub in items:
            yield from ((node,) if sub is node else _iter_steps(sub))


def _make_encode_fn(tok_obj: Any, *, tiktoken: bool = False) -> Optional[Callable[[str], Any]]:
    enc = getattr(tok_obj, "encode", None)
    if not callable(enc):
        enc = getattr(getattr(tok_obj, "backend_tokenizer", None), "encode", None)
    if not callable(enc):
        return None
    kw = {"allowed_special": "all"} if tiktoken else {"add_special_tokens": False}

    def _enc(text: str) -> Any:
        try:
            return enc(text, **kw)
        except TypeError:
            return enc(text)

    return _enc


def _unwrap_vllm_tokenizer(tok_obj: Any) -> Tuple[Any, Set[int]]:
    """Unwrap vLLM tokenizer wrappers (HfTokenizer, CachedHfTokenizer, MistralTokenizer, etc.)."""
    extra_special: Set[int] = set()
    cur, seen_ids = tok_obj, set()
    for _ in range(4):
        if cur is None or id(cur) in seen_ids:
            break
        seen_ids.add(id(cur))
        sp = getattr(cur, "all_special_ids", None)
        if sp:
            extra_special.update(int(x) for x in sp)
        backend = getattr(cur, "backend_tokenizer", None)
        if (
            (callable(getattr(cur, "to_str", None)) and hasattr(cur, "get_vocab_size"))
            or callable(getattr(backend, "to_str", None))
            or hasattr(cur, "mergeable_ranks")
            or hasattr(cur, "_mergeable_ranks")
            or hasattr(cur, "sp_model")
            or (hasattr(cur, "GetPieceSize") and hasattr(cur, "IdToPiece"))
        ):
            return cur, extra_special
        nxt = getattr(cur, "tokenizer", None)
        if nxt is None or nxt is cur:
            nxt = getattr(cur, "_tokenizer", None)
        if nxt is None or nxt is cur or isinstance(nxt, (str, bytes, int, float, bool)):
            break
        cur = nxt
    return cur, extra_special


def _finalize_bundle(
    chunks: Sequence[bytes],
    special_ids: Iterable[int],
    piece_to_id: Dict[str, int],
    model: RareModel,
    *,
    extra_pieces: Optional[Dict[str, int]] = None,
    merges: Optional[Sequence[Any]] = None,
    encode_fn: Optional[Callable[[str], Any]] = None,
    space_char: Optional[str] = None,
) -> VocabBundle:
    tables = build_rare_tables(chunks, special_ids, model)
    p2i = {**extra_pieces, **piece_to_id} if extra_pieces else piece_to_id
    think_det = next((int(p2i[m]) for m in THINK_MARKERS if m in p2i), None)
    tool_spans, think_pairs = detect_span_markers(
        p2i, chunks=chunks, merges=merges, encode_fn=encode_fn, space_char=space_char
    )
    return VocabBundle(
        tables=tables,
        model=model,
        think_end=think_det,
        tool_spans=tool_spans,
        think_pairs=think_pairs,
    )


def _parse_spec(
    spec: Mapping[str, Any],
    model: RareModel,
    *,
    source_name: str = "<tokenizer>",
    extra_special: Iterable[int] = (),
    encode_fn: Optional[Callable[[str], Any]] = None,
    extra_pieces: Optional[Dict[str, int]] = None,
) -> VocabBundle:
    """Parse a HuggingFace tokenizer.json dict into a VocabBundle without Rust dependencies."""
    model_sec = spec.get("model") if isinstance(spec, Mapping) else None
    if not isinstance(model_sec, Mapping):
        raise ValueError(f"{source_name}: missing model section in tokenizer JSON")
    mtype, vocab_raw = model_sec.get("type"), model_sec.get("vocab")
    if isinstance(vocab_raw, list):
        id_to_piece = {i: str(entry[0]) for i, entry in enumerate(vocab_raw)}
    elif isinstance(vocab_raw, dict):
        id_to_piece = {int(i): str(p) for p, i in vocab_raw.items()}
    else:
        raise ValueError(f"{source_name}: unsupported model.vocab format")

    piece_to_id = {p: i for i, p in id_to_piece.items()}
    special_ids = {int(x) for x in extra_special}
    added: Dict[int, str] = {}
    nxt = max(id_to_piece, default=-1) + 1
    for tok in spec.get("added_tokens", ()):
        content = tok["content"]
        if content in piece_to_id:
            tid = piece_to_id[content]
        else:
            tid = int(tok["id"]) if "id" in tok else nxt
            id_to_piece[tid], piece_to_id[content] = content, tid
            nxt = max(nxt, tid + 1)
        added[tid] = content
        if tok.get("special", False):
            special_ids.add(tid)

    vocab_size = max(id_to_piece, default=-1) + 1
    dec_steps = list(_iter_steps(spec.get("decoder")))
    dtypes = {d.get("type") for d in dec_steps}
    ptypes = {p.get("type") for p in _iter_steps(spec.get("pre_tokenizer"))}

    is_bl = ("ByteLevel" in dtypes) or (not dtypes and "ByteLevel" in ptypes)
    has_rep = any(d.get("type") == "Replace" and d.get("pattern", {}).get("String") == "\u2581" for d in dec_steps)
    is_spm = bool(dtypes & {"Metaspace", "ByteFallback"}) or mtype == "Unigram" or has_rep
    has_bf = "ByteFallback" in dtypes or (is_spm and "<0x00>" in piece_to_id and "<0xFF>" in piece_to_id)
    is_wp = ("WordPiece" in dtypes) or (mtype == "WordPiece")

    bd = _byte_decoder() if is_bl else None
    spm_rep = next((d.get("replacement", "\u2581") for d in dec_steps if d.get("type") == "Metaspace"), "\u2581")
    wp_prefix = next((d.get("prefix", "##") for d in dec_steps if d.get("type") == "WordPiece"), "##")
    lenient = bool(spec.get("_lenient", False))

    chunks: List[bytes] = []
    for i in range(vocab_size):
        if i not in id_to_piece:
            special_ids.add(i)
            chunks.append(b"")
            continue
        p = id_to_piece[i]
        if is_bl:
            try:
                assert bd is not None
                b = bytes(bd[c] for c in p)
            except KeyError as exc:
                if i not in added and i not in special_ids and not lenient:
                    raise ValueError(f"{source_name}: token {i} {p!r} outside ByteLevel alphabet") from exc
                b = p.encode("utf-8")
        elif is_spm and i not in special_ids and i not in added:
            b = None
            if has_bf and len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
                try:
                    b = bytes([int(p[3:5], 16)])
                except ValueError:
                    b = None
            if b is None:
                b = p.replace(spm_rep, " ").encode("utf-8")
        elif is_wp and i not in special_ids and i not in added:
            if p.startswith(wp_prefix) and p != wp_prefix:
                b = p[len(wp_prefix) :].encode("utf-8")
            else:
                b = (" " + p).encode("utf-8") if p and p[0].isalnum() else p.encode("utf-8")
        else:
            b = p.encode("utf-8")
        chunks.append(b)

    space_char = "\u0120" if is_bl else ("\u2581" if is_spm else None)
    return _finalize_bundle(
        chunks,
        special_ids,
        piece_to_id,
        model,
        extra_pieces=extra_pieces,
        merges=model_sec.get("merges"),
        encode_fn=encode_fn,
        space_char=space_char,
    )


def parse_tokenizer_object(
    tok_obj: Any,
    model: RareModel | str | os.PathLike[str] = DEFAULT_MODEL_PATH,
    *,
    extra_special: Iterable[int] = (),
    extra_pieces: Optional[Dict[str, int]] = None,
) -> VocabBundle:
    """Extract a VocabBundle directly from an in-memory tokenizer or vLLM tokenizer wrapper."""
    rare_model = load_rare_model(model)
    inner, unwrapped_special = _unwrap_vllm_tokenizer(tok_obj)
    special_ids = {int(x) for x in extra_special} | unwrapped_special
    enc_fn = _make_encode_fn(inner) or _make_encode_fn(tok_obj)

    raw_json = None
    if callable(getattr(inner, "to_str", None)) and hasattr(inner, "get_vocab_size"):
        raw_json = inner.to_str()
    elif callable(getattr(getattr(inner, "backend_tokenizer", None), "to_str", None)):
        raw_json = inner.backend_tokenizer.to_str()
    if raw_json is not None:
        return _parse_spec(
            json.loads(raw_json),
            rare_model,
            source_name=type(inner).__name__,
            extra_special=special_ids,
            encode_fn=enc_fn,
            extra_pieces=extra_pieces,
        )

    ranks = getattr(inner, "mergeable_ranks", None) or getattr(inner, "_mergeable_ranks", None)
    if ranks is not None:
        id_to_bytes: Dict[int, bytes] = {}
        piece_to_id: Dict[str, int] = {}
        for k, v in ranks.items():
            tid = int(v)
            if isinstance(k, bytes):
                id_to_bytes[tid] = k
                try:
                    piece_to_id[k.decode("utf-8")] = tid
                except UnicodeDecodeError:
                    pass
            else:
                s = str(k)
                id_to_bytes[tid], piece_to_id[s] = s.encode("utf-8"), tid
        for s_tok, tid in (getattr(inner, "_special_tokens", None) or {}).items():
            tid_i = int(tid)
            id_to_bytes[tid_i], piece_to_id[s_tok] = s_tok.encode("utf-8"), tid_i
            special_ids.add(tid_i)
        vocab_size = max(id_to_bytes, default=-1) + 1
        missing_ids = {i for i in range(vocab_size) if i not in id_to_bytes}
        special_ids |= missing_ids
        chunks = [id_to_bytes.get(i, b"") for i in range(vocab_size)]
        return _finalize_bundle(
            chunks,
            special_ids,
            piece_to_id,
            rare_model,
            extra_pieces=extra_pieces,
            encode_fn=_make_encode_fn(inner, tiktoken=True) or enc_fn,
        )

    if hasattr(inner, "sp_model") or (hasattr(inner, "GetPieceSize") and hasattr(inner, "IdToPiece")):
        sp = getattr(inner, "sp_model", inner)
        v_sp = int(sp.GetPieceSize())
        vocab_dict = inner.get_vocab() if callable(getattr(inner, "get_vocab", None)) else {}
        id_to_piece = {int(v): str(k) for k, v in vocab_dict.items()}
        for i in range(v_sp):
            id_to_piece.setdefault(i, sp.IdToPiece(i))
            if (hasattr(sp, "IsControl") and sp.IsControl(i)) or (hasattr(sp, "IsUnknown") and sp.IsUnknown(i)):
                special_ids.add(i)
        vocab_size = max(id_to_piece, default=-1) + 1
        piece_to_id = {p: i for i, p in id_to_piece.items()}
        chunks = []
        for i in range(vocab_size):
            if i not in id_to_piece:
                special_ids.add(i)
                chunks.append(b"")
                continue
            p = id_to_piece[i]
            if i in special_ids:
                b = p.encode("utf-8")
            elif len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
                try:
                    b = bytes([int(p[3:5], 16)])
                except ValueError:
                    b = p.replace("\u2581", " ").encode("utf-8")
            else:
                b = p.replace("\u2581", " ").encode("utf-8")
            chunks.append(b)
        return _finalize_bundle(
            chunks,
            special_ids,
            piece_to_id,
            rare_model,
            extra_pieces=extra_pieces,
            encode_fn=enc_fn,
            space_char="\u2581",
        )

    vocab_fn = getattr(inner, "get_vocab", None) or getattr(tok_obj, "get_vocab", None)
    if callable(vocab_fn):
        vd = vocab_fn()
        if not isinstance(vd, dict) or not vd:
            raise ValueError(f"{type(tok_obj).__name__}.get_vocab() returned an empty or invalid vocabulary")
        sample = [str(k) for k in list(vd)[:2000]]
        is_spm = any("\u2581" in p for p in sample)
        is_bl = (not is_spm) and ("\u0120" in "".join(sample))
        dec = (
            {"type": "ByteLevel"}
            if is_bl
            else ({"type": "Sequence", "decoders": [{"type": "Metaspace"}, {"type": "ByteFallback"}]} if is_spm else None)
        )
        spec = {"model": {"type": "Unigram" if is_spm else "BPE", "vocab": vd}, "decoder": dec, "_lenient": True}
        return _parse_spec(
            spec,
            rare_model,
            source_name=type(tok_obj).__name__,
            extra_special=special_ids,
            encode_fn=enc_fn,
            extra_pieces=extra_pieces,
        )

    raise ValueError(f"unsupported tokenizer target {type(tok_obj).__name__}")


def _resolve_think(think_end: Any, detected: Optional[int], vocab_size: int) -> Optional[int]:
    if think_end == "auto":
        return detected
    if think_end is None:
        return None
    if isinstance(think_end, (bool, np.bool_)) or not isinstance(think_end, (int, np.integer)):
        raise ValueError(f"think_end must be 'auto', None, or an integer token id, got {think_end!r}")
    tid = int(think_end)
    if not (0 <= tid < vocab_size):
        raise ValueError(f"think_end={tid} out of vocabulary range [0, {vocab_size})")
    return tid


def _with_think(bundle: VocabBundle, think_end: Any, detected: Optional[int] = None) -> VocabBundle:
    resolved = _resolve_think(think_end, bundle.think_end if detected is None else detected, bundle.vocab_size)
    return bundle if resolved == bundle.think_end else replace(bundle, think_end=resolved)


def _bundle_from_mapping(
    data: Mapping[str, Any],
    model: RareModel,
    source: str,
    think_end: Any,
) -> VocabBundle:
    tables = validate_tables(data, model, source=source)
    think_det: Optional[int] = None
    if not ("chat" in data and bool(data["chat"])):
        if "think_end" in data and data["think_end"] is not None and int(data["think_end"]) >= 0:
            think_det = int(data["think_end"])
    spans = tuple(
        (tuple(int(x) for x in s), None if e is None else tuple(int(x) for x in e))
        for s, e in data.get("tool_spans", ())
    )
    thinks = tuple(
        (tuple(int(x) for x in s), tuple(int(x) for x in e))
        for s, e in data.get("think_pairs", ())
    )
    if "tool_spans" not in data and "think_pairs" not in data and "bytes" in tables:
        by = tables["bytes"]
        chunks = [by[i] for i in range(len(by))]
        spans, thinks = detect_span_markers({}, chunks=chunks)
    return VocabBundle(
        tables=tables,
        model=model,
        think_end=_resolve_think(think_end, think_det, len(tables["rcls"])),
        tool_spans=spans,
        think_pairs=thinks,
    )


def _read_dir_metadata(abspath: str) -> Tuple[Set[int], Optional[int], Dict[str, int]]:
    extra_special: Set[int] = set()
    cfg_think: Optional[int] = None
    cfg_pieces: Dict[str, int] = {}
    cfg_path = os.path.join(abspath, "tokenizer_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            decoder_map = json.load(f).get("added_tokens_decoder") or {}
        for tid_s, meta in decoder_map.items():
            if isinstance(meta, dict):
                tid_i, content = int(tid_s), meta.get("content")
                if meta.get("special", False):
                    extra_special.add(tid_i)
                if isinstance(content, str):
                    if content in SPAN_RELEVANT_PIECES:
                        cfg_pieces[content] = tid_i
                    if cfg_think is None and content in THINK_MARKERS:
                        cfg_think = tid_i
    return extra_special, cfg_think, cfg_pieces


def load_vocab(
    target: Any,
    model: RareModel | str | os.PathLike[str] = DEFAULT_MODEL_PATH,
    think_end: Any = "auto",
) -> VocabBundle:
    """Resolve any tokenizer target into a validated VocabBundle with resolved `think_end`."""
    rare_model = load_rare_model(model)
    if isinstance(target, VocabBundle):
        if target.model.sha256 != rare_model.sha256:
            by = target.tables["bytes"]
            chunks = [by[i] for i in range(len(by))]
            sp_ids = np.flatnonzero(target.tables["rcls"] == CI["special"]).tolist()
            tables = build_rare_tables(chunks, sp_ids, rare_model)
            target = replace(target, tables=tables, model=rare_model)
        return _with_think(target, think_end)

    if isinstance(target, Mapping) and ("rcls" in target and "u8" in target):
        return _bundle_from_mapping(target, rare_model, "<dict>", think_end)

    if isinstance(target, os.PathLike):
        target = os.fspath(target)
    if not isinstance(target, str):
        return _with_think(parse_tokenizer_object(target, rare_model), think_end)

    expanded = os.path.expanduser(target)
    if expanded.endswith(".npz"):
        data = load_safe_npz(expanded)
        return _bundle_from_mapping(data, rare_model, expanded, think_end)

    if os.path.isdir(expanded):
        abspath = os.path.abspath(expanded)
        extra_special, cfg_think, cfg_pieces = _read_dir_metadata(abspath)
        tok_json = os.path.join(abspath, "tokenizer.json")
        if os.path.isfile(tok_json):
            with open(tok_json, encoding="utf-8") as f:
                parsed = _parse_spec(
                    json.load(f),
                    rare_model,
                    source_name=tok_json,
                    extra_special=extra_special,
                    extra_pieces=cfg_pieces,
                )
            return _with_think(parsed, think_end, cfg_think if parsed.think_end is None else parsed.think_end)

        if any(os.path.isfile(os.path.join(abspath, name)) for name in _FALLBACK_TOK_FILES):
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise FileNotFoundError(
                    f"{target}: tokenizer.json not found in model directory and `transformers` is not installed"
                ) from exc
            try:
                tok_obj = AutoTokenizer.from_pretrained(abspath, trust_remote_code=False, local_files_only=True)
            except ValueError as exc:
                if "trust_remote_code" in str(exc):
                    raise ValueError(
                        f"{abspath}: custom tokenizer code execution is disabled (trust_remote_code=False); "
                        "pass an initialized in-memory tokenizer instance (e.g., llm.get_tokenizer()) instead."
                    ) from exc
                raise
            parsed = parse_tokenizer_object(
                tok_obj, rare_model, extra_special=extra_special, extra_pieces=cfg_pieces
            )
            return _with_think(parsed, think_end, cfg_think if parsed.think_end is None else parsed.think_end)

        raise FileNotFoundError(f"{target}: tokenizer.json not found in model directory")

    if os.path.isfile(expanded):
        with open(expanded, encoding="utf-8") as f:
            return _with_think(_parse_spec(json.load(f), rare_model, source_name=expanded), think_end)

    raise FileNotFoundError(f"{target}: tokenizer file, model directory, or .npz bundle not found")
