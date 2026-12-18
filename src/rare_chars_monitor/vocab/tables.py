"""Per-tokenizer rare_chars lookup tables, Unicode prior model loader, and VocabBundle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from threading import RLock
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
import unicodedata as unicd
import zipfile

import numpy as np

from ..detector.tool_spans import ThinkPair, ToolSpan

# 21 token script/category classes (codes 0..20); out-of-sequence neighbor sentinel uses code 31.
_CLS_A = "space_punct latin digit han kana hangul cyrillic greek arabic hebrew thai"
_CLS_B = "indic other_letter symbol emoji partial replacement control mixed combining special"
CLASSES: Tuple[str, ...] = tuple(f"{_CLS_A} {_CLS_B}".split())
CI: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
_LET_NAMES: Tuple[str, ...] = tuple("latin han kana hangul cyrillic greek arabic hebrew thai indic other_letter mixed".split())
LETTER_MASK: np.ndarray = np.isin(np.arange(len(CLASSES)), [CI[c] for c in _LET_NAMES])
LETTER_SET = frozenset(CI[c] for c in _LET_NAMES)

K = 16
THINK_MARKERS: Tuple[str, ...] = ("</think>", "<|end_of_thought|>", "[/THINK]", "<|thought_end|>")

_CJK_PUNCT_A = "\u3002\uff0c\u3001\uff1b\uff1a\uff1f\uff01\u201c\u201d\u2018\u2019\uff08\uff09"
_CJK_PUNCT_B = "\u3010\u3011\u300a\u300b\u2014\u2026\u00b7\u300c\u300d\u300e\u300f\u3008\u3009"
_CJK_PUNCT = frozenset(_CJK_PUNCT_A + _CJK_PUNCT_B)

_LETTER_SCRIPTS: Tuple[Tuple[Tuple[int, ...], str], ...] = (
    ((0x0, 0x250, 0x1E00, 0x1F00, 0xFF21, 0xFF5B), "latin"),
    ((0x370, 0x400, 0x1F00, 0x2000), "greek"),
    ((0x400, 0x530), "cyrillic"),
    ((0x590, 0x600), "hebrew"),
    ((0x600, 0x700, 0x750, 0x780, 0xFB50, 0xFF00), "arabic"),
    ((0x900, 0xE00), "indic"),
    ((0xE00, 0xE80), "thai"),
    ((0x3040, 0x3100, 0x31F0, 0x3200, 0xFF66, 0xFFA0), "kana"),
    ((0xAC00, 0xD7B0, 0x1100, 0x1200, 0x3130, 0x3190), "hangul"),
    ((0x3400, 0xA000, 0xF900, 0xFB00, 0x20000, 0x31350), "han"),
)

_SCRIPT_CAT: Dict[str, int] = {
    "han": 9,
    "kana": 13,
    "hangul": 13,
    "greek": 11,
    "cyrillic": 11,
    "arabic": 11,
    "hebrew": 11,
    "thai": 11,
    "indic": 11,
    "other_letter": 11,
}

# 21-dimensional GBDT input layout (matching msprobe/_rare_chars.py & rc2t_model.npz).
_GB_A = "cls pcls ncls first last lead pcat ncat fs fsw answer bad_utf8"
_GB_B = "u u_mean cp cn c_max c_mean c_len c_rare c_nscripts"
GB_INPUTS: Tuple[str, ...] = tuple(f"{_GB_A} {_GB_B}".split())
TOKF_NAMES: Tuple[str, ...] = tuple("cls first last lead u u_mean c_max c_mean c_len c_rare c_nscripts".split())
TOKF_COLS: Tuple[int, ...] = tuple(GB_INPUTS.index(k) for k in TOKF_NAMES)
COL: Dict[str, int] = {k: i for i, k in enumerate(GB_INPUTS)}

_UNI_FIELDS = frozenset({"uni_cp", "uni_u", "uni_prev", "uni_next", "uni_default_u", "uni_default_c"})
_GB_FIELDS = frozenset({"gb_" + k for k in ("depth", "feat", "thr", "cat", "mask", "leaf", "base", "inputs")})
_RAW_NPZ_FIELDS = frozenset({"rcls", "u8", "boff", "bflat"})
_BUILT_TABLE_FIELDS = frozenset({"rcls", "u8", "bytes", "lcat_s", "fcat_s", "fch", "lch", "tf"})

_HERE = os.path.dirname(os.path.abspath(__file__))
TABLES_DIR = os.path.normpath(os.path.join(_HERE, "..", "tables"))
DEFAULT_MODEL_PATH = os.path.join(TABLES_DIR, "rare_chars_model.npz")
_MAX_FILE_BYTES = 512 * 1024 * 1024
_MAX_NPZ_ENTRIES = 64

_SCRIPT_CACHE: Dict[str, str] = {}
_TIER_CACHE: Dict[str, int] = {}
_MODEL_LOCK = RLock()
_MODEL_CACHE: Dict[Tuple[str, int], "RareModel"] = {}


def load_safe_npz(path: str | os.PathLike[str], max_size: int = _MAX_FILE_BYTES) -> Dict[str, np.ndarray]:
    """Validate an .npz archive against zip bombs and path traversal, then load with allow_pickle=False."""
    raw = os.path.expanduser(os.fspath(path))
    if not os.path.exists(raw):
        raise FileNotFoundError(f"{path}: file not found")
    real = os.path.realpath(raw)
    if not os.path.isfile(real):
        raise ValueError(f"{path}: expected a regular file")
    if os.path.getsize(real) > max_size:
        raise ValueError(f"{path}: file size exceeds {max_size} bytes")
    with zipfile.ZipFile(real, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_NPZ_ENTRIES:
            raise ValueError(f"{path}: too many entries in .npz archive")
        total = 0
        for member in infos:
            if os.path.isabs(member.filename) or ".." in member.filename.replace("\\", "/").split("/"):
                raise ValueError(f"{path}: unsafe archive entry {member.filename!r}")
            total += member.file_size
            if total > max_size:
                raise ValueError(f"{path}: uncompressed .npz size exceeds {max_size} bytes")
    with np.load(real, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _script(ch: str) -> str:
    """Classify a single Unicode character into its script or symbol category."""
    cached = _SCRIPT_CACHE.get(ch)
    if cached is not None:
        return cached
    o, cat = ord(ch), unicd.category(ch)
    if o == 0xFFFD:
        res = "replacement"
    elif cat in ("Cc", "Cf", "Co", "Cs", "Cn") and ch not in "\n\r\t":
        res = "control"
    elif cat[0] == "M":
        res = "combining"
    elif cat[0] == "N" and cat[1:] == "d":
        res = "digit" if o < 128 else "other_letter"
    elif cat[0] == "L":
        res = "other_letter"
        for rng, name in _LETTER_SCRIPTS:
            if any(rng[j] <= o < rng[j + 1] for j in range(0, len(rng), 2)):
                res = name
                break
    elif cat == "So" and (o >= 0x1F000 or 0x2600 <= o < 0x2800):
        res = "emoji"
    else:
        res = "symbol" if cat in ("So", "Sm", "Sc", "Sk") and o >= 128 else "space_punct"
    _SCRIPT_CACHE[ch] = res
    return res


def _classify(s: str) -> str:
    """Aggregate non-space_punct character categories of a decoded token into one class name."""
    kinds = {_script(ch) for ch in s} - {"space_punct"}
    if not kinds:
        return "space_punct"
    for k in ("replacement", "control"):
        if k in kinds:
            return k
    letters = kinds - {"digit", "combining", "symbol", "emoji"}
    if letters:
        return "mixed" if len(letters) > 1 else next(iter(letters))
    return next((k for k in ("emoji", "symbol", "combining", "digit") if k in kinds), "space_punct")


def _kind(ch: str) -> int:
    """Coarse character kind: 0 empty/space, 1 lower, 2 upper, 3 digit, 4 punct/symbol, 5 caseless letter."""
    if not ch or ch.isspace():
        return 0
    return 3 if ch.isdigit() else ((1 if ch.islower() else 2 if ch.isupper() else 5) if ch.isalpha() else 4)


def _charcat(ch: str) -> int:
    """Fine-grained 16-class character category (0..15) for left/right neighbor transitions."""
    if not ch or ch.isspace():
        return 0 if not ch else (2 if ch in "\n\r" else 1)
    o = ord(ch)
    if o < 128:
        if "a" <= ch <= "z":
            return 3
        if "A" <= ch <= "Z":
            return 4
        if "0" <= ch <= "9":
            return 5
        if ch in ".,;:!?":
            return 6
        if ch in "()[]{}\"'`":
            return 7
        if ch == "\\":
            return 14
        return 15 if ch == "_" else 8
    s = _script(ch)
    if s == "latin":
        return 4 if ch.isupper() else 3
    if s in _SCRIPT_CAT:
        return _SCRIPT_CAT[s]
    return 10 if (0x3000 <= o < 0x3040 or 0xFF00 <= o < 0xFF66 or unicd.category(ch)[0] == "P") else 12


def _enc(ch: str, codec: str) -> Optional[bytes]:
    try:
        return ch.encode(codec)
    except UnicodeEncodeError:
        return None


def _codec_tier(ch: str) -> int:
    """Deterministic character rarity tier (0..4) using Python stdlib national codecs & Unicode blocks."""
    t = _TIER_CACHE.get(ch)
    if t is not None:
        return t
    o, cat = ord(ch), unicd.category(ch)
    if o < 128:
        t = 0 if (ch >= " " or ch in "\n\r\t") else 4
    elif o == 0xFFFD or cat in ("Cc", "Cf", "Co", "Cs", "Cn"):
        t = 4
    else:
        s = _script(ch)
        if s == "han":
            b2 = _enc(ch, "gb2312")
            if b2:
                t = 1 if 0xB0 <= b2[0] <= 0xD7 else 2
            else:
                b5 = _enc(ch, "big5")
                t = (1 if 0xA4 <= b5[0] <= 0xC6 else 3) if b5 else (3 if _enc(ch, "gbk") else 4)
        elif s == "hangul":
            b = _enc(ch, "euc_kr")
            t = (1 if len(b) == 2 and 0xB0 <= b[0] <= 0xC8 else 2) if b else 4
        elif s == "kana":
            t = 1 if (0x3041 <= o <= 0x3096) or (0x30A1 <= o <= 0x30FA) or o in (0x30FC, 0x30FB) else 3
        elif s == "latin":
            t = 1 if _enc(ch, "iso8859_1") else (2 if _enc(ch, "iso8859_2") else 3)
        elif s == "greek":
            t = 1 if (0x0391 <= o <= 0x03A9 and o != 0x03A2) or (0x03B1 <= o <= 0x03C9) else 3
        elif s == "cyrillic":
            t = 2 if (0x0410 <= o <= 0x044F) or o in (0x0401, 0x0451) else 4
        elif s == "arabic":
            t = 2 if 0x0621 <= o <= 0x064A else 4
        elif s == "thai":
            t = 2 if _enc(ch, "tis_620") else 4
        elif s in ("hebrew", "indic"):
            t = 2 if (0x05D0 <= o <= 0x05EA) or (0x0904 <= o <= 0x0939) else 3
        elif ch in _CJK_PUNCT or (0x2000 <= o <= 0x206F) or (0x2190 <= o <= 0x22FF) or _enc(ch, "gb2312"):
            t = 1
        else:
            t = 2 if s == "emoji" else 3
    _TIER_CACHE[ch] = t
    return t


class PackedBytes(Sequence):
    """Compact contiguous byte buffer + offset array for a full tokenizer vocabulary."""

    __slots__ = ("_buf", "_off")

    def __init__(self, chunks: Sequence[bytes]) -> None:
        self._buf = b"".join(chunks)
        dtype = np.int32 if len(self._buf) <= np.iinfo(np.int32).max else np.int64
        self._off = np.r_[dtype(0), np.cumsum(np.fromiter(map(len, chunks), dtype=dtype, count=len(chunks)))]

    @classmethod
    def from_raw(cls, buf: bytes, off: np.ndarray) -> "PackedBytes":
        obj = cls.__new__(cls)
        obj._buf = buf
        obj._off = off
        return obj

    @property
    def nbytes(self) -> int:
        return len(self._buf) + int(self._off.nbytes)

    def __len__(self) -> int:
        return len(self._off) - 1

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        i = int(idx)
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("packed token index out of range")
        return self._buf[int(self._off[i]) : int(self._off[i + 1])]


@dataclass(frozen=True)
class RareModel:
    """Validated universal Unicode prior tables + GBDT forest parameters."""

    path: str
    sha256: str
    gb_base: float
    gb_depth: int
    gb_feat: np.ndarray
    gb_thr: np.ndarray
    gb_cat: np.ndarray
    gb_mask: np.ndarray
    gb_leaf: np.ndarray
    gb_inputs: Tuple[str, ...]
    cols: Optional[np.ndarray]
    uses_fsw: bool
    uni_cp: np.ndarray
    uni_u: np.ndarray
    uni_default_u: float
    uni_default_c: float
    ch_idx: Dict[str, int]
    pv_pad: np.ndarray
    nx_pad: np.ndarray


@dataclass(frozen=True)
class VocabBundle:
    """Compact per-tokenizer rare_chars lookup tables and auto-detected markers."""

    tables: Dict[str, Any]
    model: RareModel
    think_end: Optional[int] = None
    tool_spans: Tuple[ToolSpan, ...] = ()
    think_pairs: Tuple[ThinkPair, ...] = ()

    @property
    def vocab_size(self) -> int:
        return int(len(self.tables["rcls"]))


def load_rare_model(path: str | os.PathLike[str] | RareModel = DEFAULT_MODEL_PATH) -> RareModel:
    """Load, validate, and cache `rare_chars_model.npz` (universal Unicode priors + GBDT)."""
    if isinstance(path, RareModel):
        return path
    raw = os.path.expanduser(os.fspath(path))
    if not os.path.exists(raw):
        raise FileNotFoundError(f"{path}: rare_chars model file not found")
    real = os.path.realpath(raw)
    mtime_ns = os.stat(real).st_mtime_ns
    mkey = (real, mtime_ns)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(mkey)
        if cached is not None:
            return cached

    d = load_safe_npz(real)
    missing = (_UNI_FIELDS | _GB_FIELDS) - set(d.keys())
    if missing:
        raise ValueError(f"{path}: invalid rare_chars model bundle; missing {', '.join(sorted(missing))}")

    m_chars = len(d["uni_cp"])
    if d["uni_u"].shape != (m_chars,) or d["uni_prev"].shape != (m_chars, K) or d["uni_next"].shape != (m_chars, K):
        raise ValueError(f"{path}: invalid Unicode prior table shapes")

    inputs = tuple(str(x) for x in d["gb_inputs"])
    unknown = [k for k in inputs if k not in COL]
    if unknown:
        raise ValueError(f"{path}: unknown gb_inputs column(s): {', '.join(unknown)}")
    cols_list = [COL[k] for k in inputs]
    cols = None if cols_list == list(range(len(GB_INPUTS))) else np.array(cols_list, dtype=np.int64)

    default_c = float(d["uni_default_c"])
    pad_row = np.full((1, K), np.float32(default_c), dtype=np.float32)
    with open(real, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()

    model = RareModel(
        path=real,
        sha256=sha,
        gb_base=float(d["gb_base"]),
        gb_depth=int(d["gb_depth"]),
        gb_feat=np.asarray(d["gb_feat"], dtype=np.int64),
        gb_thr=np.asarray(d["gb_thr"], dtype=np.float64),
        gb_cat=np.asarray(d["gb_cat"], dtype=bool),
        gb_mask=np.asarray(d["gb_mask"], dtype=np.int64),
        gb_leaf=np.asarray(d["gb_leaf"], dtype=np.float64),
        gb_inputs=inputs,
        cols=cols,
        uses_fsw="fsw" in inputs,
        uni_cp=np.asarray(d["uni_cp"], dtype=np.int32),
        uni_u=np.asarray(d["uni_u"], dtype=np.float32),
        uni_default_u=float(d["uni_default_u"]),
        uni_default_c=default_c,
        ch_idx={chr(int(c)): i for i, c in enumerate(d["uni_cp"].tolist())},
        pv_pad=np.vstack((np.asarray(d["uni_prev"], dtype=np.float32), pad_row)),
        nx_pad=np.vstack((np.asarray(d["uni_next"], dtype=np.float32), pad_row)),
    )
    with _MODEL_LOCK:
        _MODEL_CACHE[mkey] = model
    return model


def build_rare_tables(
    chunks: Sequence[bytes],
    special_ids: Iterable[int],
    model: RareModel,
    *,
    texts: Optional[Sequence[str]] = None,
    bad_u8: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build per-token rare_chars lookup tables matching msprobe/_rare_chars.py bit-for-bit."""
    vocab_size = len(chunks)
    sp_set = set(int(x) for x in special_ids)

    if texts is None or bad_u8 is None:
        dec_texts = []
        u8 = np.zeros(vocab_size, dtype=bool)
        for i, b in enumerate(chunks):
            try:
                dec_texts.append(b.decode("utf-8"))
            except UnicodeDecodeError:
                u8[i] = True
                dec_texts.append(b.decode("utf-8", "ignore"))
        texts = dec_texts
    else:
        u8 = np.asarray(bad_u8, dtype=bool).copy()

    rcls = np.zeros(vocab_size, dtype=np.int8)
    fcat = np.zeros(vocab_size, dtype=np.int8)
    lcat = np.zeros(vocab_size, dtype=np.int8)
    def_u = float(model.uni_default_u)
    ch_idx = model.ch_idx
    u_arr = model.uni_u.tolist()
    default_ch = len(model.pv_pad) - 1
    ch_dtype = np.uint16 if default_ch <= np.iinfo(np.uint16).max else np.int32
    fch = np.full(vocab_size, default_ch, dtype=ch_dtype)
    lch = np.full(vocab_size, default_ch, dtype=ch_dtype)

    # Extra sentinel row at index vocab_size (referenced by index -1 for out-of-sequence neighbors -> cls 31).
    tf = np.zeros((vocab_size + 1, len(TOKF_COLS)), dtype=np.float32)
    tf[:vocab_size, 4:6] = def_u
    tf[vocab_size, 0] = 31.0

    sp_code, part_code = CI["special"], CI["partial"]
    ws_bytes = (b" ", b"\n", b"\t", b"\r")

    for i, (b, s, is_bad) in enumerate(zip(chunks, texts, u8.tolist())):
        lead_v = b[:1] in ws_bytes
        if i in sp_set:
            cls_i = sp_code
        elif is_bad:
            cls_i = part_code
        else:
            cls_i = CI[_classify(s)]
        rcls[i] = cls_i
        s0, s1 = s[:1], s[-1:]
        first_v, last_v = _kind(s0), _kind(s1)
        fcat[i], lcat[i] = _charcat(s0), _charcat(s1)
        u_v, um_v, cmx, cmn, cln, crr, cns = def_u, def_u, 0.0, 0.0, 0.0, 0.0, 0.0
        if cls_i != sp_code:
            if is_bad:
                cmx = cmn = 3.5
            elif s:
                n_s = len(s)
                if n_s == 1:
                    c0 = s[0]
                    idx0 = ch_idx.get(c0)
                    u_v = um_v = u_arr[idx0] if idx0 is not None else def_u
                    if idx0 is not None:
                        fch[i] = lch[i] = idx0
                    t0 = _codec_tier(c0)
                    cmx = cmn = float(t0)
                    cln = 1.0
                    crr = 1.0 if t0 >= 3 else 0.0
                    cns = 0.0 if _script(c0) == "space_punct" else 1.0
                else:
                    us = [u_arr[ch_idx[ch]] if ch in ch_idx else def_u for ch in s]
                    u_v = min(us)
                    um_v = sum(us) / n_s
                    idx0 = ch_idx.get(s0)
                    if idx0 is not None:
                        fch[i] = idx0
                    idx1 = ch_idx.get(s1)
                    if idx1 is not None:
                        lch[i] = idx1
                    tiers = [_codec_tier(ch) for ch in s]
                    mx = max(tiers)
                    cmx = float(mx)
                    cmn = sum(tiers) / n_s
                    cln = float(n_s)
                    crr = 1.0 if mx >= 3 else 0.0
                    cns = float(len({_script(ch) for ch in s} - {"space_punct"}))
        tf[i] = (cls_i, first_v, last_v, lead_v, u_v, um_v, cmx, cmn, cln, crr, cns)

    return {
        "rcls": rcls,
        "u8": u8,
        "bytes": PackedBytes(chunks),
        "lcat_s": np.r_[lcat, np.int8(0)],
        "fcat_s": np.r_[fcat, np.int8(0)],
        "fch": fch,
        "lch": lch,
        "tf": tf,
    }


def validate_tables(
    tables: Mapping[str, Any],
    model: RareModel,
    source: str = "<memory>",
) -> Dict[str, Any]:
    """Validate prebuilt rare tables or materialize them from a raw (`rcls`, `u8`, `boff`, `bflat`) bundle."""
    keys = set(tables.keys())
    if _BUILT_TABLE_FIELDS.issubset(keys):
        rcls = np.asarray(tables["rcls"], dtype=np.int8)
        u8 = np.asarray(tables["u8"], dtype=bool)
        vocab_size = len(rcls)
        if rcls.ndim != 1 or u8.shape != (vocab_size,):
            raise ValueError(f"{source}: invalid rcls/u8 shapes")
        lcat_s = np.asarray(tables["lcat_s"], dtype=np.int8)
        fcat_s = np.asarray(tables["fcat_s"], dtype=np.int8)
        fch = np.asarray(tables["fch"])
        lch = np.asarray(tables["lch"])
        tf = np.asarray(tables["tf"], dtype=np.float32)
        if lcat_s.shape != (vocab_size + 1,) or fcat_s.shape != (vocab_size + 1,):
            raise ValueError(f"{source}: invalid lcat_s/fcat_s shapes")
        if fch.shape != (vocab_size,) or lch.shape != (vocab_size,):
            raise ValueError(f"{source}: invalid fch/lch shapes")
        if tf.shape != (vocab_size + 1, len(TOKF_COLS)):
            raise ValueError(f"{source}: invalid tf shape {tf.shape}")
        by = tables["bytes"]
        if len(by) != vocab_size:
            raise ValueError(f"{source}: bytes length {len(by)} != vocab_size {vocab_size}")
        return {
            "rcls": rcls,
            "u8": u8,
            "bytes": by if isinstance(by, PackedBytes) else PackedBytes(list(by)),
            "lcat_s": lcat_s,
            "fcat_s": fcat_s,
            "fch": fch,
            "lch": lch,
            "tf": tf,
        }

    if _RAW_NPZ_FIELDS.issubset(keys):
        rcls = np.asarray(tables["rcls"], dtype=np.int8)
        u8 = np.asarray(tables["u8"], dtype=bool)
        boff = np.asarray(tables["boff"])
        bflat = np.asarray(tables["bflat"], dtype=np.uint8)
        vocab_size = len(rcls)
        if rcls.ndim != 1 or u8.shape != (vocab_size,):
            raise ValueError(f"{source}: invalid rcls/u8 shapes")
        if boff.shape != (vocab_size + 1,) or boff.dtype.kind not in "iu":
            raise ValueError(f"{source}: invalid boff shape/dtype")
        if bflat.ndim != 1 or int(boff[0]) != 0 or int(boff[-1]) != len(bflat) or np.any(boff[1:] < boff[:-1]):
            raise ValueError(f"{source}: invalid boff/bflat offsets")

        raw_buf = bflat.tobytes()
        chunks = [raw_buf[int(boff[i]) : int(boff[i + 1])] for i in range(vocab_size)]
        special_ids = np.flatnonzero(rcls == CI["special"]).tolist()
        built = build_rare_tables(chunks, special_ids, model)
        # Preserve original bundle's rcls/u8 in case special tokens had custom flags.
        if not np.array_equal(built["rcls"], rcls) or not np.array_equal(built["u8"], u8):
            built["rcls"] = rcls.copy()
            built["u8"] = u8.copy()
            built["tf"][:vocab_size, 0] = rcls
        return built

    missing = _RAW_NPZ_FIELDS - keys
    raise ValueError(f"{source}: missing rare_chars vocabulary column(s): {', '.join(sorted(missing))}")
