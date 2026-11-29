"""The batch one program call takes, and a step split into those calls.

A program's `batch` is its calling shape, and the shape is the contract: it
takes up to `groups` sequences (`docs/manifest.md`, serving protocol) of
`rows` rows each, `1` for one row per sequence or the `tokens` var for a
call as long as the step's rows. `vars.seqs.max` is how many sequences the
pool holds, which is a different number: a manifest can hold 256 slots and
still declare a `prefill` that packs one sequence per call, and a caller
must not hand the program more sequences than it declares, because its
kernels are laid out for the batch it named.

`prefill_seqs` reads that width once, when the model is built, so a
manifest that cannot drive the plugin fails there instead of mid-step.
`runs` splits a step's rows into the calls those widths allow.

`resolve` is `kern.host.resolve`, passed in rather than imported: this
module then loads where torch does not, which is how the widths are tested
on a CPU-only host.
"""
from collections.abc import Sequence


def prefill_seqs(m: dict, resolve) -> int:
    """The most sequences one `prefill` call covers; 0 when the manifest has none.

    A manifest without a `prefill` program only decodes, and `forward` refuses
    a step with a longer row. One with `prefill` must declare a batch the
    plugin can drive — rows over the `tokens` var, `groups` within the
    manifest's sequence slots — and is refused here otherwise, because a
    contradiction between its batch and its vars cannot be fixed by padding.
    """
    p = m["programs"].get("prefill")
    if p is None:
        return 0
    batch = p.get("batch") or {}
    if "groups" not in batch:
        raise ValueError(
            f"`{m['model']}` declares a `prefill` program but no `batch`: the plugin drives a call of up to "
            "`groups` sequences over `rows: \"tokens\"`; declare that batch, or drop `prefill` to decode only")
    if batch.get("rows") != "tokens":
        raise ValueError(
            f"`{m['model']}` `prefill` batch rows {batch.get('rows')!r}, not \"tokens\": the plugin packs a step's "
            "prefill rows into one call of as many rows as the step has, which only the `tokens` var counts")
    groups = resolve(m, batch["groups"])
    seqs = resolve(m, (m.get("vars", {}).get("seqs") or {}).get("max"))
    if not (isinstance(groups, int) and isinstance(seqs, int)):
        raise ValueError(
            f"`{m['model']}` `prefill` batch groups {groups!r} over `vars.seqs.max` {seqs!r}: both must resolve "
            "to integers through the manifest's `constants`")
    if not 1 <= groups <= seqs:
        raise ValueError(
            f"`{m['model']}` `prefill` batch groups {groups} outside 1..`vars.seqs.max` {seqs}: a call's "
            "sequences must fit the slots the manifest declares")
    return groups


def runs(qlens: Sequence[int], decode_rows: int, prefill_seqs: int, tokens: int) -> list[tuple[int, int]]:
    """Row ranges one program call each: runs of up to `decode_rows`
    one-token rows, and runs of longer rows up to `prefill_seqs` sequences
    and `tokens` rows."""
    def joins(r0: int, r: int) -> bool:
        if (qlens[r] == 1) != (qlens[r0] == 1):
            return False
        if qlens[r] == 1:
            return r - r0 < decode_rows
        return r - r0 < prefill_seqs and sum(qlens[r0 : r + 1]) <= tokens

    out: list[tuple[int, int]] = []
    for r, q in enumerate(qlens):
        if q > 0 and out and out[-1][1] == r and joins(out[-1][0], r):
            out[-1] = (out[-1][0], r + 1)
        elif q > 0:
            out.append((r, r + 1))
    return out
