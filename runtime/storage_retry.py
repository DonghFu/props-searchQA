"""Bounded retries for shared-filesystem reads in this training job."""
import builtins
import errno
import functools
import io
import logging
import os
import stat
import sys
import time

DELAYS = (2, 5, 15, 30, 60)
ROOTS = tuple(os.path.abspath(root) for root in os.environ.get('PROPS_SHARED_READ_ROOTS', '').split(os.pathsep) if root)
log = logging.getLogger('props.storage')
native_open = io.open
native_stat = os.stat

def on_shared_storage(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    absolute = os.path.abspath(os.fsdecode(path))
    return any(absolute == root or absolute.startswith(root + '/') for root in ROOTS)

def retry(operation, description, rewind=None):
    for index in range(len(DELAYS) + 1):
        try:
            return operation()
        except OSError as exc:
            if exc.errno != errno.EIO or index == len(DELAYS):
                raise
            delay = DELAYS[index]
            log.warning('Shared I/O retry %d/%d in %ds: %s', index + 1, len(DELAYS), delay, description)
            time.sleep(delay)
            if rewind is not None:
                retry(rewind, 'restore read offset')

class RetryingFile(io.FileIO):
    def _read(self, fn, *args):
        position = retry(super().tell, 'tell')
        return retry(lambda: fn(*args), 'read', lambda: super(RetryingFile, self).seek(position))

    def read(self, size=-1):
        return self._read(super().read, size)

    def readinto(self, buf):
        return self._read(super().readinto, buf)

    def readall(self):
        return self._read(super().readall)

    def seek(self, offset, whence=0):
        return retry(lambda: super(RetryingFile, self).seek(offset, whence), 'seek')

@functools.wraps(native_open)
def shared_open(file, mode='r', buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
    args = (file, mode, buffering, encoding, errors, newline, closefd, opener)
    if not on_shared_storage(file):
        return native_open(*args)
    regular_read = mode in ('r','rt','tr','rb','br') and closefd and opener is None
    binary = 'b' in mode
    invalid = (binary and any(x is not None for x in (encoding, errors, newline))) or (not binary and buffering == 0)
    if not regular_read or invalid:
        return native_open(*args)
    if not stat.S_ISREG(retry(lambda: native_stat(file), 'stat before read').st_mode):
        return retry(lambda: native_open(*args), 'open read')
    raw = retry(lambda: RetryingFile(file, 'r'), 'open read')
    try:
        if binary and buffering == 0:
            return raw
        size = buffering if buffering > 1 else getattr(raw, '_blksize', io.DEFAULT_BUFFER_SIZE)
        buffered = io.BufferedReader(raw, buffer_size=size)
        if binary:
            return buffered
        text = io.TextIOWrapper(buffered, encoding=io.text_encoding(encoding), errors=errors, newline=newline,
                                line_buffering=buffering == 1)
        text.mode = mode
        return text
    except BaseException:
        raw.close()
        raise

def install():
    if io.open is shared_open:
        return
    io.open = builtins.open = shared_open
    for name in ('stat','lstat','listdir','readlink','scandir'):
        fn = getattr(os, name)
        def wrap(original):
            @functools.wraps(original)
            def guarded(path='.', *args, **kwargs):
                operation = lambda: original(path, *args, **kwargs)
                return retry(operation, original.__name__) if on_shared_storage(path) else operation()
            return guarded
        setattr(os, name, wrap(fn))
