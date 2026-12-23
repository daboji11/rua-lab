'use strict';

// Launch with --wasm-max-mem-pages=3072 (192 MiB). The parent also bounds
// output and wall time and can terminate this disposable process at any point.
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { WASI } = require('node:wasi');
const [root, bootstrap] = process.argv.slice(2);
const wasi = new WASI({
  version: 'preview1',
  args: ['/usr/local/bin/python', '-I', '-B', '-S', '-u', '-c', readFileSync(bootstrap, 'utf8')],
  env: {},
  preopens: { '/usr/local/lib': join(root, 'lib') },
  returnOnExit: true,
});

// Only trusted CPython startup and the fixed bootstrap may read stdlib files.
// Seal the mount *before* returning the first byte of user input. Even handles
// opened earlier cannot be used for filesystem I/O after that point.
const imports = wasi.getImportObject();
const api = imports.wasi_snapshot_preview1;
const basic = new Set([
  'args_get', 'args_sizes_get', 'environ_get', 'environ_sizes_get',
  'clock_res_get', 'clock_time_get', 'random_get', 'sched_yield', 'proc_exit',
]);
const loading = new Set([
  'fd_close', 'fd_fdstat_get', 'fd_filestat_get', 'fd_pread', 'fd_prestat_get',
  'fd_prestat_dir_name', 'fd_read', 'fd_readdir', 'fd_seek', 'fd_tell',
  'path_filestat_get', 'path_readlink',
]);
const NOTCAPABLE = 76; // WASI Preview 1 errno
let sealed = false;
for (const [name, call] of Object.entries(api)) {
  if (basic.has(name)) continue;
  api[name] = (...args) => {
    const fd = args[0];
    if (name === 'fd_read' && fd === 0) {
      sealed = true;
      return call(...args);
    }
    if (name === 'fd_write' && (fd === 1 || fd === 2)) return call(...args);
    if (sealed) return NOTCAPABLE;
    // path_open allows only plain reads or O_DIRECTORY (2), never FD_WRITE (64).
    if (name === 'path_open' && !(args[4] & ~2) && !(args[5] & 64n)) return call(...args);
    return loading.has(name) ? call(...args) : NOTCAPABLE;
  };
}

const mod = new WebAssembly.Module(readFileSync(join(root, 'python.wasm')));
process.exitCode = wasi.start(new WebAssembly.Instance(mod, imports));
