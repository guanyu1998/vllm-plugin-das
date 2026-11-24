# SPDX-License-Identifier: Apache-2.0
"""Byte ranges for direct GDN head-state transfer between PCP widths.

A packed page contains conv(Q,K,V) followed by the recurrent value-head state.
Neither the whole page nor the concatenated Q/K/V channels can be sliced as a
single head interval. Return source/destination byte ranges for each component;
page padding and block IDs remain the connector's responsibility.
"""
from __future__ import annotations

from math import prod

# conv shape, conv element bytes, recurrent shape, recurrent element bytes.
GDNLayout = tuple[list[int], int, list[int], int]


def gdn_transfer_segments(
    source: GDNLayout, destination: GDNLayout,
    source_size: int, source_rank: int, destination_size: int, destination_rank: int,
    key_channels: int, value_channels: int,
) -> list[tuple[int, int, int]]:
    """Return (source offset, destination offset, byte count) for one page."""
    if (source_size <= 0 or destination_size <= 0
            or not 0 <= source_rank < source_size
            or not 0 <= destination_rank < destination_size):
        raise ValueError("invalid Qwen4 GDN head ownership")
    if any(channels % size for channels in (key_channels, value_channels)
           for size in (source_size, destination_size)):
        raise ValueError("Qwen4 GDN channels do not divide across PCP ranks")
    sc, sc_bytes, ss, ss_bytes = source
    dc, dc_bytes, ds, ds_bytes = destination
    if (len(sc) != 2 or len(dc) != 2 or len(ss) != 3 or len(ds) != 3
            or sc_bytes != dc_bytes or ss_bytes != ds_bytes
            or min(sc_bytes, ss_bytes, *sc, *dc, *ss, *ds) <= 0):
        raise ValueError("incompatible Qwen4 GDN state shapes or dtypes")
    channels = 2 * key_channels + value_channels
    source_channels, destination_channels = channels // source_size, channels // destination_size
    # Derive orientation from the actual cache shape, rather than an env var.
    def orientation(shape, width):
        if shape[1] == width:
            return False, shape[0]
        if shape[0] == width:
            return True, shape[1]
        raise ValueError("GDN conv state does not match its head partition")

    source_dim_first, window = orientation(sc, source_channels)
    destination_dim_first, destination_window = orientation(dc, destination_channels)
    if window != destination_window:
        raise ValueError("GDN conv windows differ; use matching P/D MTP settings")
    if source_dim_first != destination_dim_first:
        raise ValueError("Qwen4 PD requires matching conv state layouts")
    if ss[0] * source_size != ds[0] * destination_size or ss[1:] != ds[1:]:
        raise ValueError("GDN recurrent state head dimensions differ")
    if ss[0] * source_size * ss[1] != value_channels:
        raise ValueError("GDN recurrent heads do not match value channels")
    ranges = []
    source_base = destination_base = 0
    for width in (key_channels, key_channels, value_channels):
        sw, dw = width // source_size, width // destination_size
        start = max(source_rank * sw, destination_rank * dw)
        end = min((source_rank + 1) * sw, (destination_rank + 1) * dw)
        if start < end:
            so = source_base + start - source_rank * sw
            do = destination_base + start - destination_rank * dw
            if source_dim_first and destination_dim_first:
                ranges.append((so * window * sc_bytes, do * window * sc_bytes,
                               (end - start) * window * sc_bytes))
            elif not source_dim_first and not destination_dim_first:
                for row in range(window):
                    ranges.append(((row * source_channels + so) * sc_bytes,
                                   (row * destination_channels + do) * sc_bytes,
                                   (end - start) * sc_bytes))
        source_base += sw
        destination_base += dw
    start = max(source_rank * ss[0], destination_rank * ds[0])
    end = min((source_rank + 1) * ss[0], (destination_rank + 1) * ds[0])
    if start < end:
        head_bytes = prod(ss[1:]) * ss_bytes
        ranges.append((prod(sc) * sc_bytes + (start - source_rank * ss[0]) * head_bytes,
                       prod(dc) * dc_bytes + (start - destination_rank * ds[0]) * head_bytes,
                       (end - start) * head_bytes))
    return ranges
