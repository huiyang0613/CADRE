"""Host-local GPU ownership and transient-failure handling for trial workers.

One Isaac process with thousands of worlds holds most of a 24 GiB card, so two
workers on one card, from this run or another, fail on allocation or simulator
start. A worker claims its card through a host-local lock, waits for the card to
have room, and a worker that dies of an out-of-memory or simulator-start error
is started again instead of invalidating the comparison.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

LOCK_DIRECTORY = Path(os.environ.get('CADRE_GPU_LOCK_DIRECTORY', '/tmp'))
MIN_FREE_MIB = int(os.environ.get('CADRE_GPU_MIN_FREE_MIB', '15000'))
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 60
LOG_TAIL_BYTES = 400_000
# Failures a later start on a free card is expected to avoid.
TRANSIENT = ('out of memory', 'cuda error', 'cudaerrormemoryallocation', 'cuda_error_out_of_memory',
             'failed to get dof velocities', 'physx internal cuda error', 'failed to allocate',
             "'nonetype' object has no attribute 'create_articulation_view'", 'non-finite simulator state')
# What the retry keeps: the branch as prepared, not what its worker produced.
PREPARED = ('config.json', 'start.pt', 'branch_initialization.json')


class WaitingStopped(RuntimeError):
    """The caller's stop check fired while a card was being awaited."""


def free_mib(index):
    """Free memory of a physical card in MiB, or None when it cannot be read."""
    try:
        out = subprocess.run(['nvidia-smi', '-i', str(index), '--query-gpu=memory.free',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip().splitlines()[0]) if out.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class Claim:
    """Exclusive use of one card on this host until released (or the process exits)."""

    def __init__(self, index, stream):
        self.index, self.stream = index, stream

    def release(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def claim(index, check_stop, poll=1.0):
    """Wait for the card's host-local lock; it is held until released or the process exits.

    Callers take several cards in ascending index order so that two comparisons that
    need the same cards cannot each wait on the one the other holds.
    """
    LOCK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stream = (LOCK_DIRECTORY/f'cadre_gpu_{index}.lock').open('a')
    try:
        while True:
            check_stop()
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return Claim(index, stream)
            except BlockingIOError:
                time.sleep(poll)
    except BaseException:
        stream.close()
        raise


def wait_for_room(index, check_stop, poll=1.0, minimum=None):
    """Wait until the card has room for a worker (a card that cannot be read counts as free)."""
    minimum = MIN_FREE_MIB if minimum is None else minimum
    while True:
        check_stop()
        free = free_mib(index)
        if free is None or free >= minimum:
            return
        time.sleep(poll)


def failure_text(folder, log, since=0.):
    """The failure records of a process in `folder` written after `since`, and the tail of its log."""
    folder, text = Path(folder), ''
    for name in sorted(folder.glob('failed_*.json')):
        if name.stat().st_mtime >= since:
            text += name.read_text(errors='replace')[-LOG_TAIL_BYTES:]
    log = Path(log)
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size-LOG_TAIL_BYTES))
            text += stream.read().decode(errors='replace')
    return text.lower()


def is_transient(text):
    return any(signature in text for signature in TRANSIENT)


def transient(folder):
    """Whether a dead worker's own records show an allocation or simulator-start failure."""
    folder = Path(folder)
    if (folder/'branch_complete.json').exists():
        return False
    return is_transient(failure_text(folder, folder/'worker.log'))


def nonfinite(folder):
    """Whether a dead worker's own records show a non-finite simulator state."""
    folder = Path(folder)
    if (folder/'branch_complete.json').exists():
        return False
    return 'non-finite simulator state' in failure_text(folder, folder/'worker.log')


def archive_attempt(folder, attempt):
    """Move a failed attempt's outputs aside so the worker restarts from the prepared branch."""
    folder = Path(folder)
    target = folder/f'failed_attempt_{attempt}'
    target.mkdir()
    for entry in sorted(folder.iterdir()):
        if entry.name in PREPARED or entry.name.startswith('failed_attempt_'):
            continue
        shutil.move(str(entry), str(target/entry.name))
    return target
