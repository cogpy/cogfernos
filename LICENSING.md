# Licensing

This repository holds two kinds of work under different licences.

**The original system** (Inferno) stays under its own
licences, which this file does not change: see [NOTICE](NOTICE) and the `NOTICE` files in subfolders.

**The parts added for OpenCog** are Copyright (C) 2026 and earlier years
by OpenCog Foundation and are free software under the GNU Affero General
Public License, version 3 or (at your option) any later version
(`AGPL-3.0-or-later`; text in [LICENSE.agpl](LICENSE.agpl)). They come
with no warranty. Source files say so in an `SPDX-License-Identifier`
line; for files without one (documents, manual pages, sample and test
data), this list applies:

- `p9kit/`, `p9studio/`
- `os/port/opencog.c`, `os/port/devopencog.c`, `os/init/cogtest.b`
- `module/opencog.m`, `appl/lib/opencog.b`, `appl/cmd/cog.b`, `cogfs.b`, `opencog_demo.b`
- `agentic_cognitive_grammar/`, `python/`
- `tests/`, `scripts/`, and `install.sh`, `test-*.sh` and `opencog_*` at the top
- the OpenCog documents at the top level

**Not covered**, though added since:

- `libfreetype/`, `include/ft2build.h`: FreeType, under the FreeType licence
- `include/lib9.h`, `include/linux-compat.h`, `Linux/386/include/u.h`: compatibility headers for Inferno itself, under its licence
- `os/pc/pccog`: a kernel configuration made from Inferno's own, under Inferno's licence
- the Guix files (`*.scm`, `*.scm.md`, `GUIX-README.md`) and `.github/`

Changes made inside files of the original system keep that file's
licence. The permissive licences used there allow combining the two, but
a program or kernel built with any of the AGPL parts is a combined work:
when it is distributed, or used by others over a network, all of it has
to be offered with its source under terms the AGPL allows. A build
without those parts is not affected.
