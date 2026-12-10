"""Typed access to the endpoint registry, and the rules that follow from dataset size.

Several training choices are functions of how much data an endpoint actually has,
so they are computed here rather than duplicated 29 times in the YAML:

* which feature set to use, because 89,852 columns against a few hundred rows is
  not a useful feature space;
* how aggressively to prune rare and ubiquitous columns, since a fixed absolute
  count means "present in 2.8% of molecules" at n=278 and "present in 0.06%" at
  n=13,445;
* how to split a fixed search budget between Optuna trials and repeated
  cross-validation, because past a point extra trials buy only winner's curse;
* whether to warn callers that a test set is too small to read confidently.

Anything stored in the YAML overrides the computed value.

The feature space is **not** one of these. Every endpoint gets the same one, as the
reference implementation does; the rule that used to pick by dataset size, and the
three measured overrides on top of it, were not asked for and are gone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

import yaml

from admetus.chem.spec import DEFAULT_STANDARDIZE, FeaturizerSpec, get_spec
from admetus.errors import UsageError

Task = Literal["classification", "regression"]
Metric = Literal["auroc", "auprc", "mae", "spearman"]

#: The dataset sources this install knows, and the packaged registry of each. A source
#: is a whole namespace -- its own endpoint keys, its own models directory, its own
#: manifests -- so that a bundle trained on one can never be served as the other.
TDC = "tdc"
OPENADMET = "openadmet"
REGISTRY_FILES: dict[str, str] = {TDC: "endpoints.yaml", OPENADMET: "openadmet.yaml"}

#: The registry file layout this install understands. Distinct from
#: `version.SCHEMA_VERSION`, which versions the JSON the CLI emits: these are
#: packaged files read by this same install, and the number exists so a registry
#: written for a later layout is refused rather than half-understood.
REGISTRY_SCHEMA_VERSION = 1

#: How a dataset file is read. The TDC datasets are tab-separated text; the OpenADMET
#: depositions are parquet, which `loader` reads with a lazily imported pyarrow so the
#: inference install does not grow a dependency it never uses.
Format = Literal["tsv", "parquet"]

#: Whether a larger value of each metric is better.
HIGHER_IS_BETTER: dict[str, bool] = {"auroc": True, "auprc": True, "spearman": True, "mae": False}

#: Below this many labelled rows, a held-out test set is too small to read as a
#: point estimate, so callers are told so explicitly.
LOW_CONFIDENCE_ROWS = 600


@dataclass(frozen=True)
class DatasetFile:
    """One published file, where it is fetched from and how it is read.

    Separate from :class:`Endpoint` because a file's identity is not an endpoint's.
    The TDC path can build both from the key -- the URL from the Dataverse id, the
    filename from ``<key>.tab`` -- and the OpenADMET depositions can do neither: the
    URL is a path inside a pinned commit and the name on disk has to be chosen, since
    two collections publish files of the same basename.

    It also means several endpoints *may* share one file without fetching the same
    bytes repeatedly under different names. The registry as it stands does not: all
    46 depositions are one file to one endpoint. The separation is for the first two
    reasons, which are live; the third is a property the shape allows, not one it is
    paying for today.
    """

    name: str
    url: str
    filename: str
    sha256: str | None = None
    fmt: Format = "tsv"
    #: Overrides :mod:`admetus.data.loader`'s candidate column names when the file
    #: does not use any of them. The OpenADMET depositions name their structure column
    #: ``OPENADMET_CANONICAL_SMILES`` and their identifier ``OPENADMET_INCHIKEY`` or,
    #: in the two Tox21 files, ``INCHIKEY``.
    smiles_column: str | None = None
    id_column: str | None = None


@dataclass(frozen=True)
class Endpoint:
    """One public dataset and everything needed to train and serve a model for it."""

    key: str
    tdc_name: str
    task: Task
    metric: Metric
    unit: str
    in_official_group: bool
    description: str
    #: Which registry this endpoint belongs to. Endpoint keys are unique within a
    #: source and disjoint between sources, and the source reaches the bundle record,
    #: the models directory and the tuning study name so the two cannot be mixed.
    source: str = TDC
    #: Harvard Dataverse file id. Required for ``tdc``, absent for every other source.
    dataverse_id: int | None = None
    #: Where the bytes come from. ``None`` keeps the original Dataverse convention.
    datafile: DatasetFile | None = None
    #: What the deposition says it measured. Declared from the published path, *not*
    #: verified against the file: the OpenADMET deposition guidelines require every
    #: aggregated file to carry ``OPENADMET_TARGET`` and ``OPENADMET_ENDPOINT``, and
    #: 69 of the 78 files carry neither, so there is nothing in the data to check.
    target: str | None = None
    endpoint_type: str | None = None
    expected_rows: int | None = None
    sha256: str | None = None
    label_name: str | None = None
    transform: str | None = None
    output_range: tuple[float | None, float | None] | None = None
    species_filter: str | None = None
    standardize: tuple[str, ...] = DEFAULT_STANDARDIZE
    correlated_with: tuple[str, ...] = ()
    notes: str | None = None

    @property
    def is_classification(self) -> bool:
        return self.task == "classification"

    @property
    def higher_is_better(self) -> bool:
        """Whether a larger metric value is better."""
        return HIGHER_IS_BETTER[self.metric]

    @property
    def download_url(self) -> str:
        """Where the published dataset file lives."""
        if self.datafile is not None:
            return self.datafile.url
        return f"https://dataverse.harvard.edu/api/access/datafile/{self.dataverse_id}"

    @property
    def dataset_filename(self) -> str:
        """What the fetched file is called on disk.

        One name, resolved here rather than rebuilt at each of the three places that
        used to spell it out, so that endpoints sharing a published file share a path
        and the file is fetched once.
        """
        if self.datafile is not None:
            return self.datafile.filename
        return f"{self.key}.tab"

    @property
    def dataset_format(self) -> Format:
        """How to read the fetched file."""
        return "tsv" if self.datafile is None else self.datafile.fmt

    def featurizer_spec(self, n_train: int | None = None) -> FeaturizerSpec:
        """Return the featurizer spec for this endpoint, with its standardization pipeline.

        Every endpoint gets the same feature space; ``n_train`` is accepted and
        ignored so callers that still pass it keep working. The size rule that used
        to read it, and the three per-endpoint overrides on top of it, were not asked
        for and are gone.
        """
        _ = n_train
        base = get_spec()
        if tuple(self.standardize) == tuple(base.standardize):
            return base
        # Datasets whose label describes the salt use a narrower pipeline.
        return FeaturizerSpec(
            feature_set=base.feature_set,
            morgan_radius=base.morgan_radius,
            morgan_bits=base.morgan_bits,
            pharm_max_points=base.pharm_max_points,
            pharm_min_points=base.pharm_min_points,
            pharm_bins=base.pharm_bins,
            pharm_fdef=base.pharm_fdef,
            triangle_prune_bins=base.triangle_prune_bins,
            standardize=tuple(self.standardize),
        )

    def low_confidence(self, n_rows: int | None = None) -> bool:
        """Whether the dataset is too small for its test metric to be read as a point estimate."""
        n = n_rows if n_rows is not None else self.expected_rows
        return n is not None and n < LOW_CONFIDENCE_ROWS

    def to_json(self, n_rows: int | None = None) -> dict[str, Any]:
        """Return the machine-readable description ``admetus endpoints --json`` serves."""
        n = n_rows if n_rows is not None else self.expected_rows
        return {
            "key": self.key,
            "source": self.source,
            "dataset": self.tdc_name,
            "target": self.target,
            "endpoint_type": self.endpoint_type,
            "label_name": self.label_name,
            "task": self.task,
            "metric": self.metric,
            "direction": "higher_is_better" if self.higher_is_better else "lower_is_better",
            "unit": self.unit,
            "transform": self.transform,
            "output_range": list(self.output_range) if self.output_range else None,
            "in_official_group": self.in_official_group,
            "n_rows": n,
            "low_confidence": self.low_confidence(n),
            "correlated_with": list(self.correlated_with),
            "description": self.description,
            "notes": self.notes,
        }


def _coerce(
    raw: dict[str, Any],
    defaults: dict[str, Any],
    source: str = TDC,
    datafiles: dict[str, DatasetFile] | None = None,
) -> Endpoint:
    """Build an :class:`Endpoint` from one YAML mapping."""
    known = {
        "key", "tdc_name", "dataverse_id", "sha256", "task", "metric", "unit",
        "in_official_group", "description", "expected_rows", "label_name", "transform",
        "output_range", "species_filter", "standardize", "correlated_with", "notes",
        "dataset", "target", "endpoint_type",
    }
    unknown = set(raw) - known
    if unknown:
        raise UsageError(f"endpoint {raw.get('key')!r} has unknown fields: {sorted(unknown)}")
    if raw["task"] not in ("classification", "regression"):
        raise UsageError(f"endpoint {raw['key']!r} has unknown task {raw['task']!r}")
    if raw["metric"] not in HIGHER_IS_BETTER:
        raise UsageError(f"endpoint {raw['key']!r} has unknown metric {raw['metric']!r}")
    if raw.get("transform") not in (None, "log10", "log10_safe"):
        raise UsageError(f"endpoint {raw['key']!r} has unknown transform {raw['transform']!r}")
    if raw["task"] == "classification" and raw.get("transform"):
        raise UsageError(f"endpoint {raw['key']!r} is classification but declares a transform")

    # Each source carries its bytes differently, and demanding both would make one of
    # them a lie. `tdc` names a Dataverse file id; every other source names an entry
    # of its registry's `datasets:` block.
    datafile: DatasetFile | None = None
    dataverse_id: int | None = None
    if source == TDC:
        if "dataset" in raw:
            raise UsageError(f"endpoint {raw['key']!r} is a {TDC} endpoint but names a dataset")
        dataverse_id = int(raw["dataverse_id"])
    else:
        if "dataverse_id" in raw:
            raise UsageError(
                f"endpoint {raw['key']!r} is a {source} endpoint but names a dataverse id"
            )
        name = raw["dataset"]
        if name not in (datafiles or {}):
            raise UsageError(
                f"endpoint {raw['key']!r} names dataset {name!r}, which the registry's "
                f"datasets block does not define"
            )
        datafile = (datafiles or {})[name]

    output_range = raw.get("output_range")
    return Endpoint(
        key=raw["key"],
        # Required where it means something. It names the published dataset and the
        # split-archive directory (`benchmark.split_directory` lowercases it), so a
        # TDC entry that omits it used to fail at load and would now resolve to the
        # key -- and `benchmark run` would report a missing split file for a
        # directory nobody ever published.
        tdc_name=raw["tdc_name"] if source == TDC else (raw.get("tdc_name") or raw["key"]),
        source=source,
        dataverse_id=dataverse_id,
        datafile=datafile,
        target=raw.get("target"),
        endpoint_type=raw.get("endpoint_type"),
        task=raw["task"],
        metric=raw["metric"],
        unit=raw["unit"],
        in_official_group=bool(raw["in_official_group"]),
        description=raw["description"],
        expected_rows=raw.get("expected_rows"),
        # The digest belongs to the file. Copying it onto the endpoint keeps the
        # use-time check in `loader.load` and the per-endpoint re-fetch instruction
        # working unchanged, and stays correct if two endpoints ever share a file.
        sha256=raw.get("sha256") if datafile is None else datafile.sha256,
        label_name=raw.get("label_name"),
        transform=raw.get("transform"),
        output_range=tuple(output_range) if output_range else None,
        species_filter=raw.get("species_filter"),
        standardize=tuple(raw.get("standardize") or defaults.get("standardize") or DEFAULT_STANDARDIZE),
        correlated_with=tuple(raw.get("correlated_with") or ()),
        notes=raw.get("notes"),
    )


def _read_datasets(raw: dict[str, Any]) -> dict[str, DatasetFile]:
    """The registry's ``datasets:`` block, with each entry's URL resolved.

    A registry that pins a repository states the base URL and the commit once; the
    per-file path is joined onto it here, so a deposition cannot be pinned to one
    commit while its neighbour silently reads another.
    """
    repository = raw.get("repository") or {}
    base = str(repository.get("base_url", "")).rstrip("/")
    commit = repository.get("commit")

    # The same allowlist `_coerce` applies to endpoints. Without it a typo is silent
    # and expensive: `sha_256:` leaves `sha256` None, which skips the fetch-time check
    # *and* the use-time one in `loader.load`, so a model trains on unverified bytes
    # while its record claims a pinned provenance. `fmt:` misspelled sends a parquet
    # file down the TSV reader. Rule 6 says a mismatch is refused; this is the case
    # where there would be nothing to mismatch against.
    known = {"name", "url", "path", "filename", "sha256", "bytes", "fmt",
             "smiles_column", "id_column"}
    files: dict[str, DatasetFile] = {}
    for entry in raw.get("datasets") or []:
        unknown = set(entry) - known
        if unknown:
            raise UsageError(
                f"dataset {entry.get('name')!r} has unknown fields: {sorted(unknown)}"
            )
        fmt = entry.get("fmt", "tsv")
        if fmt not in ("tsv", "parquet"):
            raise UsageError(f"dataset {entry.get('name')!r} has unknown format {fmt!r}")
        name = entry["name"]
        if name in files:
            raise UsageError(f"duplicate dataset name {name!r} in the registry")
        url = entry.get("url")
        if url is None:
            if not base or not commit:
                raise UsageError(
                    f"dataset {name!r} gives a path but the registry pins no repository "
                    "base_url and commit to resolve it against"
                )
            url = f"{base}/{commit}/{entry['path']}"
        files[name] = DatasetFile(
            name=name,
            url=url,
            filename=entry["filename"],
            sha256=entry.get("sha256"),
            fmt=fmt,
            smiles_column=entry.get("smiles_column"),
            id_column=entry.get("id_column"),
        )
    return files


@lru_cache(maxsize=len(REGISTRY_FILES) + 1)
def load_registry(source: str = TDC) -> dict[str, Endpoint]:
    """Load and validate one packaged endpoint registry, keyed by endpoint key.

    Each source is loaded and cached separately. They are never merged: a key is
    unique within a source, and the two sources' keys are asserted disjoint by test,
    but nothing here depends on that -- a lookup is always against one registry.
    """
    if source not in REGISTRY_FILES:
        raise UsageError(
            f"unknown dataset source {source!r}. Known sources: {sorted(REGISTRY_FILES)}"
        )
    filename = REGISTRY_FILES[source]
    text = resources.files("admetus.data").joinpath(filename).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    # The file names the source it is for, and it is loaded under a source taken
    # from REGISTRY_FILES. A disagreement means the mapping is wrong, which would
    # otherwise load one registry's endpoints under the other's name -- the exact
    # mixing the rest of this separation exists to prevent.
    declared = raw.get("source", TDC)
    if declared != source:
        raise UsageError(
            f"{filename} declares source {declared!r} but is registered as {source!r}"
        )
    # Both registries have carried a `schema_version` since the first one was
    # written and nothing has ever read it, so it could have said anything. A
    # declaration nobody checks is worse than no declaration: it reads like a
    # guarantee. Either this file is a shape `_coerce` understands or it is not.
    version = raw.get("schema_version", REGISTRY_SCHEMA_VERSION)
    if version != REGISTRY_SCHEMA_VERSION:
        raise UsageError(
            f"{filename} declares schema_version {version!r}, but this install reads "
            f"version {REGISTRY_SCHEMA_VERSION}. Upgrade admetus, or use the registry "
            "that matches it."
        )
    defaults = raw.get("defaults") or {}
    datafiles = _read_datasets(raw)

    registry: dict[str, Endpoint] = {}
    for entry in raw["endpoints"]:
        endpoint = _coerce(entry, defaults, source=source, datafiles=datafiles)
        if endpoint.key in registry:
            raise UsageError(f"duplicate endpoint key {endpoint.key!r} in the {source} registry")
        registry[endpoint.key] = endpoint

    # Two endpoints fetching the same Dataverse id would be the same dataset under two
    # names. Endpoints with no id are skipped rather than compared: a source whose
    # endpoints all carry `None` would otherwise collide with itself on the first two
    # entries and the registry would refuse to load at all.
    seen_ids: dict[int, str] = {}
    for endpoint in registry.values():
        if endpoint.dataverse_id is None:
            continue
        if endpoint.dataverse_id in seen_ids:
            raise UsageError(
                f"endpoints {seen_ids[endpoint.dataverse_id]!r} and {endpoint.key!r} "
                f"share dataverse id {endpoint.dataverse_id}"
            )
        seen_ids[endpoint.dataverse_id] = endpoint.key

    for endpoint in registry.values():
        for other in endpoint.correlated_with:
            if other not in registry:
                raise UsageError(
                    f"endpoint {endpoint.key!r} says it correlates with unknown endpoint {other!r}"
                )
    return registry


def command_for(source: str) -> str:
    """The command prefix that reaches a source, for use in error messages.

    A remediation string has to name a command that exists: ``admetus endpoints``
    lists the TDC registry and nothing else, so pointing a caller at it after an
    unknown OpenADMET key would send them somewhere the key will never appear.
    """
    return "admetus" if source == TDC else f"admetus {source}"


def example_train_command(source: str = TDC) -> str:
    """A command that would actually train something, for an error message to name.

    The example key is taken from the source's own registry rather than written in:
    "admetus train --endpoint dili" is useless advice under a source whose registry
    has no `dili`, and a remediation that names a command which cannot work is worse
    than saying nothing.
    """
    endpoints = all_endpoints(source)
    key = endpoints[0].key if endpoints else "KEY"
    return f"{command_for(source)} train --endpoint {key}"


def get_endpoint(key: str, source: str = TDC) -> Endpoint:
    """Look up one endpoint.

    Raises:
        UsageError: No such endpoint, with the available keys listed.
    """
    registry = load_registry(source)
    try:
        return registry[key]
    except KeyError:
        # The source is named only when it is not the default one. Spelling out "tdc"
        # on the path almost every caller takes would put an internal token in front
        # of people who have no second source to tell it apart from.
        what = "endpoint" if source == TDC else f"{source} endpoint"
        raise UsageError(
            f"unknown {what} {key!r}. Run "
            f"'{command_for(source)} endpoints' to list the {len(registry)} available."
        ) from None


def all_endpoints(source: str = TDC) -> list[Endpoint]:
    """Every endpoint of one source, in registry order."""
    return list(load_registry(source).values())


def official_endpoints(source: str = TDC) -> list[Endpoint]:
    """Only the endpoints of the official ADMET benchmark group."""
    return [e for e in all_endpoints(source) if e.in_official_group]


def resolve_keys(
    keys: tuple[str, ...] | list[str], select_all: bool = False, source: str = TDC
) -> list[Endpoint]:
    """Turn CLI endpoint selectors into endpoints.

    Raises:
        UsageError: Nothing was selected, or a key is unknown.
    """
    if select_all:
        return all_endpoints(source)
    if not keys:
        raise UsageError("no endpoint selected; pass --endpoint KEY (repeatable) or --all")
    return [get_endpoint(k, source) for k in keys]


__all__ = [
    "HIGHER_IS_BETTER",
    "LOW_CONFIDENCE_ROWS",
    "OPENADMET",
    "REGISTRY_FILES",
    "REGISTRY_SCHEMA_VERSION",
    "TDC",
    "DatasetFile",
    "Endpoint",
    "all_endpoints",
    "command_for",
    "example_train_command",
    "get_endpoint",
    "load_registry",
    "official_endpoints",
    "resolve_keys",
]
