# SPDX-License-Identifier: Apache-2.0
"""Bounded HIP-IPC receive staging for ordinary-P / host-backed-D QSA.

Only the inbox is registered with Mooncake. The receiver must obtain a
successful transport completion before publishing, then wait for the returned
copy event before reusing the inbox, releasing a page, or scheduling decode.
"""
import torch


class QsaPageInbox:
    def __init__(self, inbound, host, resident):
        if (not inbound.is_cuda or inbound.ndim != 4 or not inbound.is_contiguous()
                or inbound.size(1) != 2 or inbound.size(-1) != 512 or not len(inbound)
                or inbound.dtype != torch.uint8 or inbound.size(2) <= 0):
            raise ValueError('expected a BLHNC E5M2 device inbox')
        page = inbound.size(2)
        if (host.device.type != 'cpu' or host.shape[1:] != (page, 1024)
                or not host.is_contiguous() or host.dtype != torch.uint8
                or resident.device != inbound.device or resident.dtype != torch.uint8
                or resident.shape[1:] != (page, 1024)
                or resident.stride()[1:] != (1024, 1)
                or resident.stride(0) < page * 1024
                or resident.untyped_storage().data_ptr() == inbound.untyped_storage().data_ptr()):
            raise ValueError('invalid host or resident QSA destination')
        self.inbound = inbound
        self.host = host
        self.resident = resident
        self.staged = torch.empty((len(inbound), page, 1024), device=inbound.device,
                                  dtype=torch.uint8)
        self.event = None

    def publish(self, block_ids, *, tail_block=None):
        """Receive complete P pages, optionally promoting the last as D's tail."""
        if self.event is not None:
            raise RuntimeError('previous QSA copy has not been drained')
        count = len(block_ids)
        if (not 0 < count <= len(self.inbound) or len(set(block_ids)) != count
                or any(type(v) is not int or not 0 < v < len(self.host) for v in block_ids)
                or (tail_block is not None and (type(tail_block) is not int
                                               or not 0 < tail_block < len(self.resident)))):
            raise ValueError('invalid QSA receive or tail page list')
        stream = torch.cuda.current_stream(self.inbound.device)
        self.event = torch.cuda.Event()
        staged = self.staged[:count]
        staged.view(count, -1, 2, 512).copy_(self.inbound[:count].transpose(1, 2))
        if tail_block is not None:
            self.resident[tail_block].copy_(staged[-1])
        for i, block in enumerate(block_ids):
            self.host[block].copy_(staged[i], non_blocking=True)
        self.event.record(stream)
        return self.event

    def drain(self):
        if self.event is not None:
            self.event.synchronize()
            self.event = None
