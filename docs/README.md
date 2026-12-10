# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it.
- [`specs/`](specs/) -- what something is, by topic, and the owner's why: the record and its sampled layer
  ([record](specs/record/)), the hardware facts ([facts](specs/facts/)), the floor ([floor](specs/floor/)), the checker's
  model, notices, manifest and profile rules ([checker](specs/checker/)), the run manifest ([run](specs/run/)) and the two
  modules ([platform](specs/platform/)).
- [`guides/`](guides/) -- how to do a thing properly: [stamping a kernel](guides/stamping.md), [the commands](guides/commands.md),
  [the run layer](guides/run-layer.md), [checking a kernel](guides/checking.md), [writing a rule](guides/writing-a-rule.md)
  and [declaring](guides/declaring.md).

Beside them, [`cards/`](cards/) holds each shipped card's page, generated from its file (`python -m warpline card --format
markdown`, [the cards' page](specs/facts/hardware-facts.md#the-cards-page)) and held to it by the build: a doc cites a card's number by
its key and a link to the page's section, never by copying it.

The example kernel is [examples/](../examples/README.md). The rules hook shows an agent every rule and spec of a file a tool call uses as a parameter, on any
tool call, whole and once a file a session, in slices the harness delivers whole; `python -m fsla_devtools.rules for PATH` lists them. Each repository's docs hold its current state only:
what was removed, and why, is in commit messages, and what is planned is outside the repository.
