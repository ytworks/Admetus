"""The ``admetus openadmet`` command group: the same pipeline, a different source.

There is no second implementation of anything here. A click command object can
belong to two groups, so the group below registers the *same* objects the top-level
commands use, and sets ``ctx.obj["source"]`` once on the way in. Each command body
reads that with :func:`admetus.cli.options.source_of` and resolves its registry, its
models directory and its manifest from it.

That keeps one code path per command, which is the point: a second copy of
``predict`` would be a second place for the CSV passthrough contract to drift.

Two commands are deliberately absent.

``doctor`` is not duplicated. It checks the install -- RDKit, LightGBM, the feature
space, the cores -- none of which is per source. Two of them would run the chemistry
check twice and invite a healthy machine to report exit 3 from one of them. The
single ``admetus doctor`` reports both models directories instead.

``models pull`` is offered, but has no default to pull from: there is no OpenADMET
release yet, and defaulting to the TDC release URL would fetch the wrong manifest
and refuse it, which is a confusing network failure in place of a plain "not yet".
It asks for ``--from`` instead, which also makes a locally packaged manifest
installable. The refusal in ``read_manifest`` for a manifest naming another source
can therefore name this command, because it exists.

``benchmark`` is this group's own, in :mod:`admetus.cli.cmd_openadmet_benchmark`.
The TDC one is gated on ``in_official_group`` and finds its split files by
lowercasing ``tdc_name`` inside one downloaded archive, neither of which applies
here, so it is a separate command over the published challenge splits.
"""

from __future__ import annotations

import click

from admetus.cli.cmd_data import data_group
from admetus.cli.cmd_endpoints import endpoints_command
from admetus.cli.cmd_models import models_group
from admetus.cli.cmd_openadmet_benchmark import openadmet_benchmark_group
from admetus.cli.cmd_predict import predict_command
from admetus.cli.cmd_train import evaluate_command, train_command
from admetus.data.registry import OPENADMET

#: Subcommands of ``models`` this source offers. Every one of them, today -- it is
#: an allowlist rather than a filter, so a subcommand added later is opted in
#: deliberately instead of appearing here because nobody looked. `_models_group`
#: raises at import if a name here stops existing, which is the point.
OPENADMET_MODEL_COMMANDS = ("list", "show", "package", "pull")


def _models_group() -> click.Group:
    """``models``, rebuilt from the subcommands this source opts into.

    A separate group object rather than the shared one, so the set can differ from
    the top-level ``models`` without either having to know about the other.
    """
    group = click.Group(
        "models",
        help="Inspect and package the OpenADMET model bundles.",
        short_help="Inspect and package bundles.",
    )
    for name in OPENADMET_MODEL_COMMANDS:
        group.add_command(models_group.commands[name])
    return group


@click.group("openadmet")
@click.pass_context
def openadmet_group(ctx: click.Context) -> None:
    """Predict ADMET properties from the OpenADMET data-catalogs models.

    A separate registry, a separate models directory and separate manifests, so these
    models and the Therapeutics Data Commons ones are never mixed. The endpoint keys
    of the two sources are disjoint, and a bundle records which source it came from.

    Paths follow the same rule as the top-level commands, with their own variables:
    $ADMETUS_OPENADMET_MODELS_DIR for the bundles, which otherwise live beside the
    others under the cache directory, and $ADMETUS_OPENADMET_DATA_DIR for the fetched
    datasets, which default to data/raw-openadmet.

    Reading the datasets needs the training extra, since they are parquet:
    pip install 'admetus[train]'.
    """
    ctx.ensure_object(dict)
    ctx.obj["source"] = OPENADMET


openadmet_group.add_command(endpoints_command)
openadmet_group.add_command(data_group)
openadmet_group.add_command(train_command)
openadmet_group.add_command(evaluate_command)
openadmet_group.add_command(predict_command)
openadmet_group.add_command(_models_group())
openadmet_group.add_command(openadmet_benchmark_group)


__all__ = ["openadmet_group"]
