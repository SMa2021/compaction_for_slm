"""Run one stdin/stdout program with read-only Python libraries and syscall isolation."""
import ctypes as c
import errno
import os
from pathlib import Path
import platform
import resource
import sys
import sysconfig


class Ruleset(c.Structure):
    _fields_ = [('filesystem', c.c_uint64)]


class PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [('access', c.c_uint64), ('fd', c.c_int32)]


def isolate():
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise RuntimeError('The TACO executor requires Linux x86_64')
    libc = c.CDLL(None, use_errno=True)
    libc.syscall.restype = c.c_long
    seccomp = c.CDLL('libseccomp.so.2', use_errno=True)
    seccomp.seccomp_init.argtypes = [c.c_uint32]
    seccomp.seccomp_init.restype = c.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    seccomp.seccomp_load.argtypes = [c.c_void_p]
    seccomp.seccomp_release.argtypes = [c.c_void_p]

    def require(value):
        if value < 0:
            raise OSError(c.get_errno(), 'Unable to apply executor isolation')
        return value

    abi = require(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError('Landlock ABI 3 or newer is required')
    # Handle execute, reads, writes, creation, renaming, and truncation. Allow only library reads.
    rules = Ruleset((1 << 15) - 1)
    fd = require(libc.syscall(444, c.byref(rules), c.sizeof(rules), 0))
    try:
        library_paths = {Path(sysconfig.get_path('stdlib')).resolve(), Path('/usr/lib/x86_64-linux-gnu')}
        for path in sorted(library_paths):
            directory = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule((1 << 2) | (1 << 3), directory)
                require(libc.syscall(445, fd, 1, c.byref(rule), 0))
            finally:
                os.close(directory)
        require(libc.prctl(38, 1, 0, 0, 0))
        require(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)

    # Default-deny. No sockets, subprocesses, exec, signals to other processes,
    # namespace changes, tracing, mounts, or asynchronous kernel submission APIs.
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise RuntimeError('Unable to create syscall filter')
    safe_calls = ('read write readv writev close fstat newfstatat statx lseek pread64 '
        'mmap mprotect munmap brk mremap madvise rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack '
        'getrandom gettid getpid futex rseq set_robust_list fcntl openat getdents64 readlink readlinkat '
        'getcwd clock_gettime gettimeofday time getrusage exit exit_group')
    try:
        for name in safe_calls.split():
            syscall = seccomp.seccomp_syscall_resolve_name(name.encode('ascii'))
            if syscall < 0 or seccomp.seccomp_rule_add(context, 0x7fff0000, syscall, 0) != 0:
                raise RuntimeError(f'Unable to configure syscall {name}')
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError('Unable to activate syscall filter')
    finally:
        seccomp.seccomp_release(context)


def main():
    code = Path(sys.argv[1]).read_text()
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        isolate()
    except (OSError, RuntimeError) as error:
        print(f'TACO isolation setup failed: {error}', file=sys.stderr)
        sys.exit(125)
    sys.argv = ['solution.py']
    user_globals = {'__name__': '__main__', '__file__': 'solution.py'}
    exec(compile(code, 'solution.py', 'exec'), user_globals)


if __name__ == '__main__':
    main()
