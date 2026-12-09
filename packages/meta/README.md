# MemMachine Meta-Package

This package is a meta-package that installs the full MemMachine suite, including:

- `memmachine-client`: The Python client library.
- `memmachine-server`: The MemMachine server.

## Installation

```bash
pip install memmachine
```

This will automatically install both the client and server packages.

The server's default configuration needs nothing more. Other providers need
the extra named after them, the same extras as `memmachine-server`'s, for
example:

```bash
pip install "memmachine[postgres,milvus]"
```

See the install guide for the extra each provider needs.
