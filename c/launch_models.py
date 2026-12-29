"""Every model colibri runs, for `colibri launch`'s Model screen: the catalog's entries, every version of the GGUF
repositories of each supported model (read from the Hugging Face Hub, kept a day), and any other GGUF on the Hub
whose architecture an engine runs (checked from the file's first megabytes before anything is downloaded).

A version chosen here becomes a catalog entry like the built-in ones (setup_catalog.CatalogModel, its GGUF linked
after the download by tools/gguf_link.py) and is kept in <setup home>/models-added.json, so `coli setup`, a resumed
download and a preset find it again.

    rows(machine)                       the Model screen's rows: catalog entries and models with versions
    versions(source)                    a model's versions on the Hub, each with its files and size
    entry_for(source, version)          that version as a catalog entry (added to models-added.json)
    search_hub(text)                    GGUF repositories on the Hub matching `text`
    hub_source(repo)                    a Hub repository as a model, its family from the GGUF header
"""
import dataclasses
import json
import os
import re
import struct
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
HUB = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
CACHE_SECONDS = 24 * 3600
GB = 1_000_000_000
ADDED_NAME = "models-added.json"

#: A GGUF's general.architecture -> the engine family that runs it (docs/gguf.md; tools/gguf_import.py's ARCHES
#: has every key, test_launch_models checks it).
ARCH_FAMILY = {
    "qwen35moe": "qwen36", "qwen35": "qwen36", "qwen3moe": "qwen36", "qwen3": "qwen36", "flint": "qwen36",
    "muse-spark": "qwen36", "lfm3": "qwen36",
    "qwen4exp": "qwen38", "qwen4moe": "qwen38",
    "deepseek4": "deepseek_v4", "deepseek41": "deepseek_v41",
    "inkling": "inkling", "inkling2": "inkling", "inkling2_loop": "inkling",
    "glm5-next": "glm53", "glm-dsa": "glm", "mistral-large4": "glm",
    "mimo2": "mimo", "ergo": "ergo", "hy_v4_flash": "hy4_flash", "kimi-k3": "kimi", "olmoe": "olmoe",
    "nemochonk": "nemochonk", "muse-glimmer": "muse_glimmer",
}
#: The model cost tables model_fit knows by family
COST = {"inkling": "inkling2"}


@dataclasses.dataclass(frozen=True)
class Source:
    """A model with versions: a GGUF repository on the Hub."""
    key: str             # the id prefix of its versions' catalog entries
    family: str          # family_registry id
    name: str
    repo: str
    summary: str
    default: str         # the version offered first
    rank: int = 30
    like: str = ""       # a catalog entry of the same model: its figures, scaled by size, estimate the speed
    dense_share: float = 0.08    # without `like`: the share of the file always resident
    size_class: str = "large"
    vision: bool = False
    verified: bool = True        # False: a Hub repository, its architecture read from its header
    downloads: int = 0
    also: tuple = ()             # ((catalog id, version label), ...): the same model in other forms (colibri's int4,
                                 # the original checkpoint), listed among its versions


#: The supported models' GGUF repositories (the versions come from the Hub). A catalog entry of the same repository
#: is that version, figures and all.
SOURCES = (
    Source("qwen36-gguf", "qwen36", "Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF",
           "chat with thinking and tools; unsloth's GGUF", "UD-Q4_K_XL", rank=31, like="qwen36-35b",
           size_class="small", also=(("qwen36-35b", "colibri int4"),)),
    Source("qwen36-mtp-gguf", "qwen36", "Qwen3.6-35B-A3B with its MTP head", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
           "the same model and its MTP head (faster decode with drafts)", "UD-Q4_K_XL", rank=32, like="qwen36-35b",
           size_class="small"),
    Source("qwen3-coder-gguf", "qwen36", "Qwen3-Coder-30B-A3B", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
           "a coding model with tools", "UD-Q4_K_XL", rank=20, like="qwen3-coder", size_class="small", also=(("qwen3-coder-30b", "colibri int4"),)),
    Source("qwen38-27b-gguf", "qwen36", "Qwen3.8-27B", "unsloth/Qwen3.8-27B-GGUF",
           "dense 27B: chat with thinking and tools", "UD-Q4_K_XL", rank=38, like="qwen38-27b", size_class="small"),
    Source("flint-gguf", "qwen36", "Flint", "unsloth/flint-GGUF", "Flint (RecursiveSI)", "UD-Q4_K_XL", rank=29,
           like="flint", size_class="small"),
    Source("lfm3-gguf", "qwen36", "LFM3-VL-2B", "LiquidAI/LFM3-VL-2B-GGUF", "a small model with pictures (Liquid AI)",
           "Q8_0", rank=8, dense_share=1.0, size_class="small", vision=True),
    Source("muse-spark-gguf", "qwen36", "Muse Spark Open 816B-A42B", "unsloth/Muse-Spark-Open-816B-A42B-GGUF",
           "Meta's large MoE, text", "UD-IQ1_S", rank=95, dense_share=0.05),
    Source("qwen4-gguf", "qwen38", "Qwen4-35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF",
           "chat with thinking, pictures and tools, its MTP head", "UD-Q4_K_XL", rank=41, like="qwen4-35b",
           size_class="small", vision=True, also=(("qwen4-35b-iq3", "GSQ-RCO IQ3_XXS (ISTA-DASLab)"),)),
    Source("qwen38-flash-next-gguf", "qwen38", "Qwen3.8-Flash-Next", "unsloth/Qwen3.8-Flash-Next-GGUF",
           "Qwen's large MoE, its MTP head", "UD-IQ2_XS", rank=45, like="qwen38-flash-next-iq2xs", also=(("qwen38-flash-next", "FP8, the original"),)),
    Source("inkling2-mini-gguf", "inkling", "Inkling-2-Mini", "unsloth/Inkling-2-Mini-GGUF",
           "Thinking Machines' small model, pictures", "UD-Q4_K_XL", rank=30, like="inkling2-mini", size_class="small",
           vision=True),
    Source("inkling2-small-gguf", "inkling", "Inkling-2-Small", "unsloth/Inkling-2-Small-GGUF",
           "Thinking Machines' large model, pictures", "UD-Q2_K_XL", rank=85, dense_share=0.06, vision=True),
    Source("inkling-small-gguf", "inkling", "Inkling-Small", "unsloth/Inkling-Small-GGUF",
           "the first Inkling", "UD-Q2_K_XL", rank=70, like="inkling", also=(("inkling", "colibri int4"),)),
    Source("deepseek-v4-flash-gguf", "deepseek_v4", "DeepSeek V4 Flash", "unsloth/DeepSeek-V4-Flash-0731-GGUF",
           "DeepSeek's MoE, 1M context", "UD-IQ2_XXS", rank=50, like="deepseek-v4-flash", also=(("deepseek-v4-flash", "FP4 and FP8, the original"),)),
    Source("deepseek-v4-reap-gguf", "deepseek_v4", "DeepSeek V4 Flash REAP 150B", "puwaer/DeepSeek-V4-Flash-0731-reap-150b-gguf",
           "DeepSeek V4 Flash with the least used experts removed", "Q3_K_M", rank=40, like="deepseek-v4-flash-reap", also=(("deepseek-v4-flash-reap", "FP4 and FP8 checkpoint"),)),
    Source("deepseek-v41-flash-gguf", "deepseek_v41", "DeepSeek V4.1 Flash", "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
           "DeepSeek V4.1 with its engram rows", "UD-IQ1_S", rank=60, like="deepseek-v4-flash"),
    Source("glm53-flash-gguf", "glm53", "GLM-5.3-Flash", "unsloth/GLM-5.3-Flash-GGUF",
           "Z.ai's mid-size MoE", "UD-Q2_K_XL", rank=55, dense_share=0.05),
    Source("glm53-gguf", "glm", "GLM-5.3", "unsloth/GLM-5.3-GGUF", "Z.ai's large MoE", "UD-IQ1_S", rank=80,
           like="glm-5.3", also=(("glm-5.3", "colibri int4"),)),
    Source("glm52-gguf", "glm", "GLM-5.2", "unsloth/GLM-5.2-GGUF", "Z.ai's large MoE", "UD-IQ1_S", rank=78, like="glm-5.2", also=(("glm-5.2", "colibri int4, its MTP head"),)),
    Source("mistral-large4-gguf", "glm", "Mistral-Large-4 1T-A52B", "unsloth/Mistral-Large-4-1T-A52B-GGUF",
           "Mistral's 1T MoE, pictures", "UD-IQ1_S", rank=96, dense_share=0.04, vision=True),
    Source("mimo-flash-gguf", "mimo", "MiMo-V2.6-Flash", "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF",
           "Xiaomi's MoE", "Q2_K_S", rank=60, like="mimo-v2.6-flash", also=(("mimo-v2.6-flash", "the original"),)),
    Source("mimo-pro-gguf", "mimo", "MiMo-V2.6-Pro", "ggml-org/MiMo-V2.6-Pro-MOPD-GGUF",
           "Xiaomi's large MoE", "Q2_K", rank=90, like="mimo-v2.6-pro", also=(("mimo-v2.6-pro", "the original"),)),
    Source("kimi-k3-gguf", "kimi", "Kimi K3", "unsloth/Kimi-K3-GGUF", "Moonshot's 1.5T MoE", "UD-TQ1_0",
           rank=100, like="kimi-k3", also=(("kimi-k3", "the original"),)),
    Source("hy4-flash-gguf", "hy4_flash", "Hy4-Flash", "AngelSlim/Hy4-flash-GGUF", "Tencent's MoE, pictures",
           "IQ2_AH", rank=58, dense_share=0.06, vision=True),
    Source("ergo-gguf", "ergo", "Ergo", "antirez/ergo-gguf", "Amazon's 1.1T MoE", "IQ2_XXS-Q2_K", rank=97,
           dense_share=0.04),
    Source("olmoe-gguf", "olmoe", "OLMoE-1B-7B", "allenai/OLMoE-1B-7B-0125-Instruct-GGUF", "a small open MoE (AllenAI)",
           "Q4_K_M", rank=6, dense_share=0.2, size_class="small"),
)

SKIP = re.compile(r"(^|/)(mmproj|mtp-|dspark|dflash|imatrix)|ngram|_dfly_|(^|/)MTP/", re.I)
#: The architectures whose import links a vision tower (tools/gguf_import.py's MMPROJ_PROJECTORS)
VISION_ARCHES = {"lfm3", "mistral-large4", "inkling2", "inkling2_loop", "qwen4exp", "qwen4moe", "hy_v4_flash"}
PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


class HubError(RuntimeError):
    pass


# ---------------------------------------------------------------- the Hub, kept a day

def _home():
    import setup_flow
    return setup_flow.setup_home()


def _cache_path(name):
    return os.path.join(_home(), "hub-cache", re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".json")


def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "colibri-setup"})
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and url.startswith(HUB):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _cached(name, fetch, fresh=False):
    path = _cache_path(name)
    old = None
    try:
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        pass
    if old and not fresh and time.time() - old.get("at", 0) < CACHE_SECONDS:
        return old["data"]
    try:
        data = fetch()
    except Exception as error:   # offline: the last answer, however old
        if old:
            return old["data"]
        raise HubError(f"the Hugging Face Hub did not answer ({error})")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"at": time.time(), "data": data}, f)
    os.replace(tmp, path)
    return data


def repo_files(repo, fresh=False):
    """[(path, bytes)] of a repository's files."""
    def fetch():
        tree = _get_json(f"{HUB}/api/models/{repo}/tree/main?recursive=1", timeout=60)
        return [[t["path"], (t.get("lfs") or {}).get("size") or t.get("size") or 0] for t in tree if t.get("type") == "file"]
    return [tuple(x) for x in _cached("tree-" + repo, fetch, fresh)]


def search_hub(text, limit=25):
    """GGUF repositories on the Hub whose name holds `text`, the most downloaded first: [(repo, downloads)]."""
    q = urllib.parse.quote(text.strip())
    data = _cached("search-" + text.strip().lower(),
                   lambda: _get_json(f"{HUB}/api/models?search={q}&filter=gguf&sort=downloads&limit={limit}"))
    return [(m["id"], m.get("downloads") or 0) for m in data]


# ---------------------------------------------------------------- versions

def _label(path, repo):
    """A version's name from its folder or file: UD-Q4_K_XL, Q8_0, IQ2_AH."""
    if "/" in path:
        return path.split("/")[0]
    stem = PART.sub("", path)
    stem = re.sub(r"\.gguf$", "", stem)
    base = repo.split("/")[-1]
    for cut in (re.sub(r"-GGUF$", "", base, flags=re.I), re.sub(r"-gguf$", "", base)):
        if stem.lower().startswith(cut.lower() + "-"):
            return stem[len(cut) + 1:]
    m = re.search(r"((?:UD-)?(?:I?Q\d[\w]*|BF16|F16|F32|MXFP4[\w]*|TQ\d_\d|Q\d_\d[\w]*|IQ\d[\w]*).*)$", stem)
    return m.group(1) if m else stem


def versions(source, fresh=False):
    """The versions of `source`'s repository, the smallest first: [{"label", "include", "bytes", "files",
    "extras": {"vision": [...], "mtp": [...]}}]."""
    files = repo_files(source.repo, fresh)
    groups = {}
    for path, size in files:
        if not path.endswith(".gguf") or SKIP.search(path):
            continue
        if "/" in path:
            key, pattern = path.split("/")[0], path.split("/")[0] + "/*"
        else:
            key = PART.sub("", path)
            part = PART.search(path)
            pattern = PART.sub("-*-of-" + part.group(2) + ".gguf", path) if part else path
        g = groups.setdefault(key, {"label": _label(path, source.repo), "include": [pattern], "bytes": 0, "files": 0})
        g["bytes"] += size
        g["files"] += 1
    vision = sorted((p for p, _ in files if re.search(r"(^|/)mmproj.*\.gguf$", p, re.I)),
                    key=lambda p: (0 if "f16" in p.lower() and "bf16" not in p.lower() else 1 if "bf16" in p.lower() else 2, p))
    mtp = [p for p, _ in files if re.search(r"(^|/)(mtp-[^/]*\.gguf|MTP/[^/]*\.gguf)$", p) and "bf16" not in p.lower()
           and not re.search(r"dflash|dspark|draft", p, re.I)]
    sizes = dict(files)
    out = sorted(groups.values(), key=lambda g: g["bytes"])
    for g in out:
        g["extras"] = {"vision": vision[:1] if source.vision else [], "mtp": sorted(mtp, key=lambda p: sizes.get(p, 0))[:1]}
        g["extra_bytes"] = {k: sum(sizes.get(p, 0) for p in v) for k, v in g["extras"].items()}
    return out


def default_version(source, vs):
    for v in vs:
        if v["label"].lower() == source.default.lower():
            return v
    return vs[0] if vs else None


# ---------------------------------------------------------------- versions as catalog entries

def _catalog_by_include():
    import setup_catalog
    out = {}
    for e in setup_catalog.CATALOG:
        for inc in e.include:
            out[(e.repo, inc)] = e
    return out


def entry_id(source, version):
    return (source.key.replace("-gguf", "") + "-" + re.sub(r"[^a-z0-9]+", "-", version["label"].lower())).strip("-")


def entry_for(source, version, vision=True, save=True):
    """`version` of `source` as a catalog entry: the built-in entry when the catalog has that file, else a new one,
    its speed figures scaled by size from `source.like`, kept in models-added.json."""
    import setup_catalog
    built = _catalog_by_include()
    for inc in version["include"]:
        if (source.repo, inc) in built:
            return built[(source.repo, inc)]
    files = list(version["include"]) + list(version["extras"]["mtp"]) + (list(version["extras"]["vision"]) if vision else [])
    disk = (version["bytes"] + version["extra_bytes"]["mtp"] + (version["extra_bytes"]["vision"] if vision else 0)) / GB
    like = None
    if source.like:
        try:
            like = setup_catalog.by_id(source.like)
        except KeyError:
            like = None
    fields = {}
    if like is not None and like.active_gb and like.disk_gb:
        s = (version["bytes"] + version["extra_bytes"]["mtp"]) / GB / like.disk_gb   # the weights: not the vision tower
        fields = dict(resident_gb=round(like.resident_gb * s, 2), experts_gb=round(like.experts_gb * s, 2),
                      dense_read_gb=round(like.dense_read_gb * s, 2), active_gb=round(like.active_gb * s, 2),
                      layers=like.layers, tpf=like.tpf, cost=like.cost)
        dense = max(0.5, like.dense_gb * s)
    else:
        dense = max(0.5, disk * source.dense_share)
    if not fields.get("cost") and COST.get(source.family):
        fields["cost"] = COST[source.family]
    small = source.size_class == "small" or disk < 40
    entry = setup_catalog.CatalogModel(
        id=entry_id(source, version), family=source.family, name=f"{source.name} {version['label']}", repo=source.repo,
        include=tuple(files), disk_gb=round(disk, 2), ram_min_gb=round(max(4.0, dense * 1.3 + 2), 0),
        ram_good_gb=round(disk + 4, 0) if small else round(max(16.0, dense * 2 + 8), 0), dense_gb=round(dense, 2),
        rank=source.rank, size_class="small" if small else "large", summary=source.summary,
        post_install=(("gguf_link", "gguf.json"),), prebuilt_since="2.4.0", default_pick=False, **fields)
    if save:
        add_entry(entry)
    return entry


def added_path():
    return os.path.join(_home(), ADDED_NAME)


def added_entries():
    try:
        with open(added_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def add_entry(entry):
    items = [x for x in added_entries() if x.get("id") != entry.id]
    items.append({k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(entry).items()})
    os.makedirs(os.path.dirname(added_path()), exist_ok=True)
    tmp = added_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=1)
    os.replace(tmp, added_path())


# ---------------------------------------------------------------- a GGUF's architecture from its first bytes

def _read_arch(buf):
    """general.architecture from the start of a GGUF, or None when `buf` ends before it."""
    if buf[:4] != b"GGUF":
        raise HubError("not a GGUF file")
    try:
        return _scan_arch(buf)
    except struct.error:   # `buf` ends inside an entry
        return None


def _scan_arch(buf):
    o = 4 + 4 + 8 + 8   # magic, version, tensors, metadata entries
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    n = struct.unpack_from("<Q", buf, 16)[0]
    for _ in range(n):
        if o + 8 > len(buf):
            return None
        klen = struct.unpack_from("<Q", buf, o)[0]
        key = buf[o + 8:o + 8 + klen].decode("utf-8", "replace")
        o += 8 + klen
        vtype = struct.unpack_from("<I", buf, o)[0]
        o += 4
        if vtype == 8:   # string
            slen = struct.unpack_from("<Q", buf, o)[0]
            value = buf[o + 8:o + 8 + slen].decode("utf-8", "replace")
            o += 8 + slen
            if key == "general.architecture":
                return value
        elif vtype == 9:   # array: type, count, items
            atype, count = struct.unpack_from("<IQ", buf, o)
            o += 12
            if atype == 8:
                for _ in range(count):
                    if o + 8 > len(buf):
                        return None
                    o += 8 + struct.unpack_from("<Q", buf, o)[0]
            else:
                o += sizes.get(atype, 0) * count
        else:
            o += sizes.get(vtype, 0)
        if o > len(buf):
            return None
    return None


def gguf_architecture(repo, path, nbytes=4 << 20):
    url = f"{HUB}/{repo}/resolve/main/{urllib.parse.quote(path)}"
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}", "User-Agent": "colibri-setup"})
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return _read_arch(r.read())


def hub_source(repo, downloads=0):
    """A Hub repository as a model: its family from the architecture of its first GGUF; a HubError says why not."""
    for s in SOURCES:
        if s.repo.lower() == repo.lower():
            return s
    files = [p for p, _ in repo_files(repo) if p.endswith(".gguf") and not SKIP.search(p)]
    first = sorted(files, key=lambda p: (bool(PART.search(p)) and not p.endswith("00001-of-" + PART.search(p).group(2) + ".gguf"), p))
    if not first:
        raise HubError(f"{repo} has no model GGUF")
    def probe():
        return {"arch": gguf_architecture(repo, first[0])}
    arch = _cached("arch-" + repo, probe)["arch"]
    family = ARCH_FAMILY.get(arch or "")
    if not family:
        raise HubError(f"{repo}: its architecture ({arch or 'unknown'}) is not one colibri runs "
                       f"(docs/gguf.md lists them)")
    name = repo.split("/")[-1].replace("-GGUF", "").replace("-gguf", "")
    vs = versions(Source(repo, family, name, repo, "", ""))
    default = next((v["label"] for pat in (r"Q4_K_M", r"Q4_K_XL", r"Q4_K\b|Q4_K$", r"Q4", r"Q3")
                    for v in vs if re.search(pat, v["label"])), vs[0]["label"] if vs else "")
    key = re.sub(r"[^a-z0-9]+", "-", repo.lower())
    return Source(key, family, name, repo, f"from the Hub ({repo}), {arch}", default, rank=25,
                  vision=arch in VISION_ARCHES, verified=False, downloads=downloads)


# ---------------------------------------------------------------- the Model screen's rows

def rows(catalog_rows):
    """The Model screen: the catalog entries that are not a GGUF repository's version, then each model with versions
    (its default version's row from the catalog when the catalog has it). Each row: {"kind": "entry"|"source",
    "row": the catalog row or None, "source": Source or None, "search": the text a search matches}."""
    by_repo = {}
    by_id = {r["entry"].id: r for r in catalog_rows}
    for r in catalog_rows:
        by_repo.setdefault(r["entry"].repo, []).append(r)
    out = []
    taken = set()
    for s in SOURCES:
        rs = by_repo.get(s.repo, []) + [by_id[i] for i, _ in s.also if i in by_id]
        best = next((r for r in rs if r.get("recommended")), None)
        out.append({"kind": "source", "source": s, "row": best, "name": s.name,
                    "search": " ".join((s.name, s.family, s.repo, s.summary, "gguf")).lower()})
        taken.update(id(r) for r in rs)
    for r in catalog_rows:
        if id(r) in taken:
            continue
        e = r["entry"]
        out.append({"kind": "entry", "source": None, "row": r, "name": e.name,
                    "search": " ".join((e.name, e.id, e.family, e.repo, e.summary)).lower()})
    return out


def score(item, text):
    """How well a row matches a search: each word scores 3 at the start of a word of the name, 2 inside the name,
    1 in its family, repository or summary; 0 when any word is nowhere (the row is not shown)."""
    total = 0
    name = item["name"].lower()
    words = re.split(r"[\s/_.-]+", name)
    for w in text.lower().split():
        if any(x.startswith(w) for x in words) or name.startswith(w):
            total += 3
        elif w in name:
            total += 2
        elif w in item["search"]:
            total += 1
        else:
            return 0
    return total


def matches(item, text):
    return score(item, text) > 0
