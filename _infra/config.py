from __future__ import annotations

import os
from dataclasses import dataclass, field, replace, fields
from pathlib import Path
from typing import Any, Mapping, get_type_hints, get_origin, Union

# ============================================================================
# CENTRALIZED .ENV LOADING - Load once from project root
# ============================================================================
from dotenv import load_dotenv

def _find_and_load_env():
    """Find project root .env and load it once on module import"""
    current = Path(__file__).resolve()
    
    # Walk up directory tree to find .env
    for parent in current.parents:
        env_file = parent / '.env'
        if env_file.exists():
            load_dotenv(env_file)
            return parent  # Return project root
    
    # Fallback: try known location
    fallback = Path('/ai/opt/jk-ai-suite/infrastructure')
    env_file = fallback / '.env'
    if env_file.exists():
        load_dotenv(env_file)
        return fallback
    
    # No .env found - continue without it (env vars may be set already)
    return Path.cwd()

# Load .env once when module is imported
PROJECT_ROOT = _find_and_load_env()

# ============================================================================
# DEPRECATED MODELS - Automatic migration
# ============================================================================
DEPRECATED_EMBED_MODELS = {
    "pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli": "pritamdeka/S-PubMedBert-MS-MARCO"
}

try:  # Python 3.11+ includes tomllib
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:  # pragma: no cover - fallback for older interpreters
    import tomli as tomllib  # type: ignore[import-not-found]


# ============================================================================
# CONFIGURATION DATACLASSES - Type-safe, immutable config sections
# ============================================================================

@dataclass(frozen=True)
class DBConf:
    """Database configuration - supports per-app databases"""
    url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://jk:jkpwPSTGRS_1955@127.0.0.1:5432/sciai",
    )
    
    @staticmethod
    def get_url_for_app(app_name: str) -> str:
        """Get database URL for specific app (sciai, pa, dionbot)"""
        # Check for app-specific env var first
        app_var = f"DATABASE_URL_{app_name.upper()}"
        if url := os.getenv(app_var):
            return url
        
        # Build from components
        host = os.getenv("POSTGRES_HOST", "127.0.0.1")
        port = os.getenv("POSTGRES_PORT", "5432")
        user = os.getenv("POSTGRES_USER", "jk")
        password = os.getenv("POSTGRES_PASSWORD", "jkpwPSTGRS_1955")
        db_name = os.getenv(f"POSTGRES_DB_{app_name.upper()}", app_name)
        
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"


@dataclass(frozen=True)
class WeavConf:
    """Weaviate vector database configuration"""
    url: str = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
    api_key: str | None = os.getenv("WEAVIATE_API_KEY") or None
    class_meta: str = "PaperMeta"
    class_chunk: str = "PaperChunk"


@dataclass(frozen=True)
class LLMConf:
    """LLM provider configuration"""
    primary_provider: str = os.getenv("PRIMARY_LLM_PROVIDER", "deepseek")
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    kimi_api_key: str = os.getenv("KIMI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")  # Legacy/optional


@dataclass(frozen=True)
class EmbedConf:
    """Embedding model configuration"""
    backend: str = "sbert"
    # ✅ safe biomedical default
    model: str = os.getenv("EMBED_MODEL", "pritamdeka/S-PubMedBert-MS-MARCO")
    normalize: bool = True


@dataclass(frozen=True)
class ChunkConf:
    """Text chunking configuration"""
    target_tokens: int = 1500
    overlap_tokens: int = 200


@dataclass(frozen=True)
class VocabConf:
    """Vocabulary configuration (MeSH terms, etc.)"""
    use_mesh: bool = False
    blacklist: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PathsConf:
    """File path configuration"""
    download_dir: str | None = None
    data_root: Path = Path(os.getenv("DATA_PATH", "/ai/data"))
    models_root: Path = Path(os.getenv("MODELS_PATH", "/ai/opt/models"))
    
    def app_data_path(self, app_name: str) -> Path:
        """Get data directory for specific app"""
        return self.data_root / app_name


@dataclass(frozen=True)
class Settings:
    """Main configuration object - immutable, type-safe"""
    profile: str = os.getenv("APP_PROFILE", "sciai")
    db: DBConf = field(default_factory=DBConf)
    weaviate: WeavConf = field(default_factory=WeavConf)
    llm: LLMConf = field(default_factory=LLMConf)
    embed: EmbedConf = field(default_factory=EmbedConf)
    chunking: ChunkConf = field(default_factory=ChunkConf)
    vocab: VocabConf = field(default_factory=VocabConf)
    paths: PathsConf = field(default_factory=PathsConf)

    def pg_sqlalchemy_url(self) -> str:
        """Get PostgreSQL URL for current profile"""
        return self.db.url
    
    def pg_url_for_app(self, app_name: str) -> str:
        """Get PostgreSQL URL for specific app"""
        return DBConf.get_url_for_app(app_name)


# ============================================================================
# CONFIGURATION LOADING - TOML + ENV merging
# ============================================================================

def _deep_update(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries"""
    for key, value in updates.items():
        if (
            isinstance(value, Mapping)
            and key in base
            and isinstance(base[key], dict)
        ):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_toml(path: Path) -> dict[str, Any]:
    """Load TOML configuration file"""
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _merge_dataclass(instance: Any, values: Mapping[str, Any]) -> Any:
    """Merge dictionary values into dataclass instance, with type coercion."""
    if not values:
        return instance

    # Get type hints for the dataclass
    try:
        hints = get_type_hints(type(instance))
    except Exception:
        hints = {}

    valid_fields = {f.name for f in fields(instance)}
    payload = {}

    for k, v in values.items():
        if k not in valid_fields:
            continue

        # Type coercion for Path fields
        if k in hints:
            field_type = hints[k]
            # Handle Optional[Path] or Path
            if field_type is Path or (get_origin(field_type) is Union and Path in getattr(field_type, '__args__', ())):
                if isinstance(v, str):
                    v = Path(v)

        payload[k] = v

    if not payload:
        return instance
    return replace(instance, **payload)


def load_settings(profile: str | None = None) -> Settings:
    """
    Load configuration from TOML files and environment variables.
    
    Priority (highest to lowest):
    1. Environment variables (from .env or system)
    2. Profile-specific config.toml
    3. Dataclass defaults
    
    Args:
        profile: App profile name (sciai, pa, dionbot). 
                 If None, uses APP_PROFILE env var or 'sciai' default.
    
    Returns:
        Immutable Settings object with merged configuration
    """
    if profile is None:
        profile = os.getenv("APP_PROFILE", "sciai")
    
    cfg: dict[str, Any] = {}

    # Search for config.toml in multiple locations
    # Support both config.toml and config.{profile}.toml naming conventions
    candidates = [
        Path.cwd() / "config.toml",
        Path.cwd() / f"config.{profile}.toml",
        Path.cwd() / "config" / "config.toml",
        PROJECT_ROOT / "apps" / profile / "config.toml",
        PROJECT_ROOT / "apps" / profile / f"config.{profile}.toml",
        PROJECT_ROOT / "apps" / profile / "config" / "config.toml",
        # Legacy paths for compatibility
        Path("/ai/opt/apps") / profile / "config.toml",
        Path("/ai/opt/apps") / profile / "config" / "config.toml",
    ]

    # Merge all found config files
    for path in candidates:
        if path.exists():
            cfg = _deep_update(cfg, _load_toml(path))

    # Build configuration objects with TOML + ENV merging
    
    # Database - env vars override TOML
    db_conf = _merge_dataclass(DBConf(), cfg.get("db", {}))
    if db_url := os.getenv("DATABASE_URL"):
        db_conf = replace(db_conf, url=db_url)
    else:
        # Use app-specific database URL
        db_conf = replace(db_conf, url=DBConf.get_url_for_app(profile))

    # Weaviate - env vars override TOML
    weav_conf = _merge_dataclass(WeavConf(), cfg.get("weaviate", {}))
    if weav_url := os.getenv("WEAVIATE_URL"):
        weav_conf = replace(weav_conf, url=weav_url)
    if (weav_key := os.getenv("WEAVIATE_API_KEY")) is not None:
        weav_conf = replace(weav_conf, api_key=weav_key or None)

    # LLM configuration
    llm_conf = _merge_dataclass(LLMConf(), cfg.get("llm", {}))

    # Embedding configuration
    # Support both [embed] section and [models] section (PA uses [models])
    embed_cfg = cfg.get("embed", {})
    models_cfg = cfg.get("models", {})

    # Map [models].embedding_model to embed.model if present
    if "embedding_model" in models_cfg and "model" not in embed_cfg:
        embed_cfg["model"] = models_cfg["embedding_model"]

    embed_conf = _merge_dataclass(EmbedConf(), embed_cfg)
    
    # Chunking configuration
    chunk_conf = _merge_dataclass(ChunkConf(), cfg.get("chunking", {}))
    
    # Vocabulary configuration
    vocab_conf = _merge_dataclass(VocabConf(), cfg.get("vocab", {}))
    
    # Paths configuration
    paths_conf = _merge_dataclass(PathsConf(), cfg.get("paths", {}))

    return Settings(
        profile=profile,
        db=db_conf,
        weaviate=weav_conf,
        llm=llm_conf,
        embed=embed_conf,
        chunking=chunk_conf,
        vocab=vocab_conf,
        paths=paths_conf,
    )


# ============================================================================
# CONVENIENCE EXPORTS
# ============================================================================

# Create default settings instance (lazy loaded when accessed)
_settings_cache: Settings | None = None

def get_settings(profile: str | None = None) -> Settings:
    """Get cached settings instance (creates on first call)"""
    global _settings_cache
    if _settings_cache is None or (profile and profile != _settings_cache.profile):
        _settings_cache = load_settings(profile)
    return _settings_cache


# Export for convenient import
settings = get_settings()