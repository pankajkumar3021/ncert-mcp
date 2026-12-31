"""
Registry of ingestion sources. Add a new input by writing a Source subclass and
listing it here. Sources that need configuration (e.g. sqlite_questions) are
registered as factories and built by the caller with their settings.
"""

from ingestion.base import Source
from ingestion.hf_dataset import HfDatasetSource
from ingestion.ncert_text import NcertTextSource
from ingestion.sqlite_questions import SqliteQuestionSource

# Sources that need no configuration
SOURCES: dict[str, type[Source]] = {
    NcertTextSource.name: NcertTextSource,
    HfDatasetSource.name: HfDatasetSource,
}

# Sources that must be built with settings, e.g. SqliteQuestionSource(db_path=..., ...)
CONFIGURED_SOURCES: dict[str, type[Source]] = {
    SqliteQuestionSource.name: SqliteQuestionSource,
}


def get_source(name: str) -> Source:
    if name in SOURCES:
        return SOURCES[name]()
    if name in CONFIGURED_SOURCES:
        raise ValueError(
            f"Source '{name}' needs settings (db_path, table, course, columns). "
            "Construct it in code and pass the instance to run_pipeline."
        )
    raise KeyError(f"Unknown source: {name}. Known: {sorted(SOURCES) + sorted(CONFIGURED_SOURCES)}")
