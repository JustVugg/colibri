"""Model registry for the opt-in OpenAI-compatible model manager.

Parses and validates a JSON config listing model entries, resolves each to its
family via family_registry, and exposes a read-only registry suitable for the
model supervisor. This module does not spawn processes, download models, or
probe hardware; it is a pure validation and lookup layer.
"""

import json
import os
import re
from dataclasses import dataclass, field

import setup_download

import family_registry


# Model ID must be safe for use in HTTP headers, URLs, and as a process arg.
# Alphanumeric, hyphens, underscores, and dots only; must not start or end with
# a hyphen or dot.
_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9._-]{0,126}[a-zA-Z0-9])?$")

# Manager-owned values that per-model env/args must not override.
_FORBIDDEN_ENV_KEYS = {"COLI_IDLE_TIMEOUT", "COLI_API_KEY"}
_FORBIDDEN_ARGS_PREFIXES = ("--port", "--host", "--model-id", "--model", "--ctx",
                            "--idle-timeout", "--api-key")


@dataclass(frozen=True)
class ModelSpec:
    """Immutable description of one model entry after validation."""
    id: str
    path: str
    enabled: bool
    context: int
    max_context: int
    env: dict = field(default_factory=dict)
    args: tuple = field(default_factory=tuple)
    family_id: str = ""
    engine_artifact: str = ""
    display_name: str = ""
    default_model_id: str = ""


@dataclass
class ModelRegistry:
    """Read-only validated model registry."""
    entries: list = field(default_factory=list)
    roots: tuple = field(default_factory=tuple)

    def get(self, model_id: str) -> ModelSpec:
        """Return the spec for an enabled model by id, or None."""
        for entry in self.entries:
            if entry.enabled and entry.id == model_id:
                return entry
        return None

    def list(self) -> list:
        """Return all enabled entries."""
        return [e for e in self.entries if e.enabled]

    def all_entries(self) -> list:
        """Return all entries including disabled ones."""
        return self.entries

    def preflight(self, model_id_or_spec, engine_exists=None):
        """Cheaply re-validate an enabled entry or ModelSpec before a switch."""
        if isinstance(model_id_or_spec, ModelSpec):
            spec = model_id_or_spec
        else:
            spec = self.get(model_id_or_spec)
            if spec is None:
                raise ValueError(
                    f"model {model_id_or_spec!r} is not an enabled registry entry")
        if not spec.enabled:
            raise ValueError(f"model {spec.id!r} is disabled")
        return preflight_spec(spec, self.roots, engine_exists=engine_exists)


def _validate_model_id(model_id: str) -> None:
    if not isinstance(model_id, str) or not _MODEL_ID_RE.match(model_id):
        raise ValueError(f"invalid model id {model_id!r}: must be "
                         "alphanumeric/hyphen/underscore/dot, 1-128 chars, "
                         "not starting/ending with hyphen or dot")


def _validate_path_contains(root: str, path: str) -> None:
    """Validate that path is within root using realpath + normcase + commonpath."""
    try:
        resolved_root = os.path.realpath(root)
    except OSError as e:
        raise ValueError(f"cannot resolve root {root!r}: {e}")
    try:
        resolved_path = os.path.realpath(path)
    except OSError as e:
        raise ValueError(f"cannot resolve path {path!r}: {e}")

    # On Windows, normcase makes paths case-insensitive for comparison.
    norm_root = os.path.normcase(resolved_root)
    norm_path = os.path.normcase(resolved_path)

    # For commonpath comparison, use the root itself (not root + separator).
    # On Windows, if root is a drive root like C:\, normcase gives c:\ and
    # rstrip(os.sep) would give c: which is wrong.
    try:
        common = os.path.commonpath([norm_root, norm_path])
    except ValueError as e:
        raise ValueError(f"cannot compute common path for {root!r} and {path!r}: {e}")

    if common != norm_root:
        raise ValueError(f"path {path!r} is not within root {root!r}")


def _validate_env(env: dict) -> None:
    """Validate per-model env vars don't override manager-owned values."""
    if not isinstance(env, dict):
        raise ValueError(f"env must be a dict, got {type(env).__name__}")
    for key in env:
        if key in _FORBIDDEN_ENV_KEYS:
            raise ValueError(f"env key {key!r} is reserved for the manager")


def _validate_args(args: list) -> None:
    """Validate per-model args don't override manager-owned values."""
    if not isinstance(args, list):
        raise ValueError(f"args must be a list, got {type(args).__name__}")
    for arg in args:
        if not isinstance(arg, str):
            raise ValueError(f"args must be strings, got {type(arg).__name__}")
        for prefix in _FORBIDDEN_ARGS_PREFIXES:
            if arg == prefix or arg.startswith(prefix + "="):
                raise ValueError(f"arg {arg!r} overrides a manager-owned option")


def _check_model_markers(path: str) -> None:
    """Check that the model directory has at least one recognized marker file."""
    markers = ("config.json", "gguf.json", "model_index.json")
    for marker in markers:
        if os.path.isfile(os.path.join(path, marker)):
            return
    raise ValueError(f"model directory {path!r} has no recognized marker file "
                     f"({', '.join(markers)})")


def _check_complete(path: str) -> None:
    """Check download manifest complete flag; missing manifest defaults to True."""
    manifest = setup_download.read_manifest(path)
    if manifest is None:
        return
    if not setup_download.is_complete(path):
        raise ValueError(f"model {path!r} is marked incomplete or has missing files")


def _check_gguf_target(path: str) -> None:
    """If gguf.json exists, verify the linked GGUF target exists."""
    gguf_path = os.path.join(path, "gguf.json")
    if not os.path.isfile(gguf_path):
        return
    try:
        with open(gguf_path, "r", encoding="utf-8") as f:
            gguf = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"invalid gguf.json in {path!r}: {e}")
    if not isinstance(gguf, dict):
        raise ValueError(f"gguf.json in {path!r} is not an object")
    gguf_file = gguf.get("gguf")
    if not gguf_file:
        raise ValueError(f"gguf.json in {path!r} has no 'gguf' key")
    if not os.path.isabs(gguf_file):
        gguf_file = os.path.join(path, gguf_file)
    if not os.path.isfile(gguf_file):
        raise ValueError(f"gguf.json in {path!r} points to missing file {gguf_file!r}")


def _validate_entry(entry: dict, roots: tuple) -> ModelSpec:
    """Validate a single model entry and return a ModelSpec."""
    # Required fields.
    if "id" not in entry:
        raise ValueError("model entry missing 'id'")
    if "path" not in entry:
        raise ValueError("model entry missing 'path'")

    model_id = entry["id"]
    path = entry["path"]
    enabled = entry.get("enabled", True)
    context = entry.get("context")
    max_context = entry.get("max_context")
    env = entry.get("env", {})
    args = entry.get("args", [])

    _validate_model_id(model_id)
    _validate_env(env)
    _validate_args(args)

    # Disabled entries: only validate basic types and id, skip path/markers/family.
    if not enabled:
        return ModelSpec(
            id=model_id,
            path=path,
            enabled=False,
            context=0,
            max_context=0,
            env=env,
            args=tuple(args),
        )

    # Enabled entries: full validation.
    # Path containment.
    if not roots:
        raise ValueError("no model roots configured")
    in_root = False
    for root in roots:
        try:
            _validate_path_contains(root, path)
            in_root = True
            break
        except ValueError:
            continue
    if not in_root:
        raise ValueError(f"model path {path!r} is not within any configured root")

    # Resolve to absolute path for child process cwd safety.
    resolved_path = os.path.realpath(path)

    # Check markers.
    _check_model_markers(resolved_path)

    # Check complete flag.
    _check_complete(resolved_path)

    # Check GGUF target if applicable.
    _check_gguf_target(resolved_path)

    # Resolve family.
    try:
        resolved = family_registry.resolve_model(resolved_path)
    except family_registry.FamilyConfigError as e:
        raise ValueError(f"cannot resolve model family for {path!r}: {e}")
    except family_registry.UnknownFamilyError as e:
        raise ValueError(f"unknown model family for {path!r}: {e}")

    family = resolved.descriptor

    # Text models only initially.
    if family.modality != "text":
        raise ValueError(f"model {model_id!r} has modality {family.modality!r}, "
                         "only text models are supported")

    # Validate context against family limits.
    if context is not None:
        if not isinstance(context, int) or isinstance(context, bool) or context < 1:
            raise ValueError(f"invalid context {context!r} for {model_id!r}")
        if context > family.limits.max_context:
            raise ValueError(f"context {context} exceeds family maximum "
                             f"{family.limits.max_context} for {model_id!r}")
    else:
        context = family.limits.default_context

    if max_context is not None:
        if not isinstance(max_context, int) or isinstance(max_context, bool) or max_context < 1:
            raise ValueError(f"invalid max_context {max_context!r} for {model_id!r}")
        if max_context > family.limits.max_context:
            raise ValueError(f"max_context {max_context} exceeds family maximum "
                             f"{family.limits.max_context} for {model_id!r}")
        if max_context < context:
            raise ValueError(f"max_context {max_context} is less than context {context} "
                             f"for {model_id!r}")
    else:
        max_context = family.limits.max_context

    return ModelSpec(
        id=model_id,
        path=resolved_path,
        enabled=True,
        context=context,
        max_context=max_context,
        env=env,
        args=tuple(args),
        family_id=family.id,
        engine_artifact=family.engine_artifact,
        display_name=family.display_name,
        default_model_id=family.default_model_id,
    )


def preflight_spec(spec, roots=None, engine_exists=None):
    """Cheaply re-check a ModelSpec before a model switch commits.

    Re-validates directory markers, download manifest completeness, GGUF link
    target, optional root containment, family resolution and context bounds,
    and optionally the engine artifact through engine_exists(artifact) -> bool.
    No hardware probing, engine launch or weight I/O is performed.

    Raises ValueError on any failure and returns the spec on success.
    """
    if spec is None:
        raise ValueError("model spec is required")
    path = spec.path
    if not isinstance(path, str) or not os.path.isdir(path):
        raise ValueError(f"model directory {path!r} is missing")
    if roots:
        in_root = False
        for root in roots:
            try:
                _validate_path_contains(root, path)
                in_root = True
                break
            except ValueError:
                continue
        if not in_root:
            raise ValueError(
                f"model path {path!r} is not within any configured root")
    _check_model_markers(path)
    _check_complete(path)
    _check_gguf_target(path)
    try:
        resolved = family_registry.resolve_model(path)
    except (family_registry.FamilyConfigError,
            family_registry.UnknownFamilyError) as e:
        raise ValueError(
            f"cannot resolve model family for {path!r}: {e}") from e
    family = resolved.descriptor
    if spec.family_id and family.id != spec.family_id:
        raise ValueError(
            f"model {spec.id!r} family changed from {spec.family_id!r} "
            f"to {family.id!r}")
    if spec.engine_artifact and family.engine_artifact != spec.engine_artifact:
        raise ValueError(
            f"model {spec.id!r} engine artifact changed from "
            f"{spec.engine_artifact!r} to {family.engine_artifact!r}")
    if family.modality != "text":
        raise ValueError(
            f"model {spec.id!r} has modality {family.modality!r}; "
            "only text models are supported")
    if (not isinstance(spec.context, int) or isinstance(spec.context, bool)
            or spec.context < 1):
        raise ValueError(f"invalid context {spec.context!r} for {spec.id!r}")
    if spec.context > family.limits.max_context:
        raise ValueError(
            f"context {spec.context} exceeds family maximum "
            f"{family.limits.max_context} for {spec.id!r}")
    if (not isinstance(spec.max_context, int)
            or isinstance(spec.max_context, bool) or spec.max_context < 1):
        raise ValueError(
            f"invalid max_context {spec.max_context!r} for {spec.id!r}")
    if spec.max_context > family.limits.max_context:
        raise ValueError(
            f"max_context {spec.max_context} exceeds family maximum "
            f"{family.limits.max_context} for {spec.id!r}")
    if spec.max_context < spec.context:
        raise ValueError(
            f"max_context {spec.max_context} is less than context "
            f"{spec.context} for {spec.id!r}")
    if engine_exists is not None:
        artifact = spec.engine_artifact or family.engine_artifact
        try:
            available = engine_exists(artifact)
        except Exception as e:
            raise ValueError(
                f"cannot verify engine artifact {artifact!r} for "
                f"{spec.id!r}: {e}") from e
        if not available:
            raise ValueError(
                f"engine artifact {artifact!r} for {spec.id!r} is not available")
    return spec


def load_config(config_path: str, roots: tuple = None) -> ModelRegistry:
    """Load and validate a model manager config file.

    Args:
        config_path: Path to JSON config file.
        roots: Tuple of root directories for path containment. If None, uses
            current directory.

    Returns:
        Validated ModelRegistry.

    Raises:
        ValueError: On any validation failure.
    """
    if roots is None:
        roots = (os.getcwd(),)

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except OSError as e:
        raise ValueError(f"cannot read config {config_path!r}: {e}")
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON in config {config_path!r}: {e}")

    if not isinstance(config, dict):
        raise ValueError(f"config must be an object, got {type(config).__name__}")

    models = config.get("models", [])
    if not isinstance(models, list):
        raise ValueError(f"config 'models' must be a list, got {type(models).__name__}")

    entries = []
    seen_ids = set()
    seen_paths = set()

    for i, entry in enumerate(models):
        if not isinstance(entry, dict):
            raise ValueError(f"model entry {i} must be an object")

        # Validate enabled is a real bool.
        if "enabled" in entry and not isinstance(entry["enabled"], bool):
            raise ValueError(f"model entry {i}: 'enabled' must be a boolean")

        spec = _validate_entry(entry, roots)

        # Duplicate ID check (both enabled and disabled).
        if spec.id in seen_ids:
            raise ValueError(f"duplicate model id {spec.id!r}")
        seen_ids.add(spec.id)

        # Duplicate resolved path check (enabled entries only).
        if spec.enabled:
            if spec.path in seen_paths:
                raise ValueError(f"duplicate resolved model path {spec.path!r}")
            seen_paths.add(spec.path)

        entries.append(spec)

    return ModelRegistry(entries=entries, roots=roots)
