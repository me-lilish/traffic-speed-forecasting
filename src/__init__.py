import os as _os
import warnings as _warnings

# joblib/loky tries `wmic` to count physical cores; it is absent on recent Windows 11,
# which prints a harmless traceback + warning. Pre-fill loky's cache to avoid the noise.
_os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(_os.cpu_count() or 4))
_warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
try:  # pragma: no cover - depends on joblib internals
    from joblib.externals.loky.backend import context as _loky_ctx

    if getattr(_loky_ctx, "physical_cores_cache", None) is None:
        _loky_ctx.physical_cores_cache = _os.cpu_count() or 4
except Exception:
    pass
