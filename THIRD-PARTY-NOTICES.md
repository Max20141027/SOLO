# Third-party notices

SOLO's own code is under the MIT licence (see [LICENSE](LICENSE)). SOLO also uses
work by other people. This page lists what is shipped inside SOLO's files, what an
install downloads, and the data and services SOLO relies on.

## Shipped inside this repository

These are part of the built web page in `solo/app/web/assets`. Their licence
banners are kept inside the built files.

| What | Licence | Copyright |
|---|---|---|
| Plotly.js (`plotly.js-gl2d-dist-min`) | MIT | Plotly Technologies Inc. |
| react-plotly.js | MIT | Plotly Technologies Inc. |
| React and React DOM | MIT | Meta Platforms, Inc. and affiliates |
| React Router | MIT | Remix Software Inc. |
| IBM Plex Sans and IBM Plex Mono fonts (from Fontsource) | SIL Open Font License 1.1 | IBM Corp. |

The font licence asks that its text travels with the fonts, so it is printed in
full at the end of this page.

## Shipped inside the installers

| What | Licence |
|---|---|
| uv (the tool that sets up Python and SOLO's parts) | MIT or Apache-2.0, Astral Software Inc. |

The installers download Python (Python Software Foundation licence) and the
Python packages below from their public homes. They are not copied into SOLO's
own files.

## Python packages an install downloads

SOLO needs these to run. Each keeps its own licence. The full list with exact
versions is in `uv.lock`.

| Package | Licence |
|---|---|
| numpy, scipy, pandas, astropy, astroquery, numba, llvmlite, scikit-learn, starlette, uvicorn, psutil, pywebview | BSD |
| lightkurve, wotan, celerite2, dynesty, emcee, transitleastsquares, pydantic, typer, rich, fastapi, onnxruntime, onnxruntime-genai, truststore, pyyaml | MIT |
| pyarrow, requests | Apache-2.0 |
| structlog | MIT or Apache-2.0 |
| matplotlib | Python Software Foundation style licence |
| certifi, tqdm | MPL-2.0 (tqdm: MPL-2.0 and MIT) |
| **batman-package** | **GNU GPL version 3** |

A note on **batman**: SOLO uses it to draw the shape of a transit. It is under
the GNU General Public License version 3. SOLO's MIT licence is compatible with
that, and SOLO does not include batman's code, it only downloads and calls it.
Anyone who hands out a single package with batman built in must follow the GPL
for that package.

## Optional parts

| What | Licence | When it is fetched |
|---|---|---|
| Phi-3.5 mini language model (Microsoft) | MIT | Only if you press the button to download "Ask SOLO" |
| kete (asteroid orbit calculations, Caltech/IPAC) | BSD-3-Clause | Only if you install it yourself for the local asteroid check |

## Data and services

SOLO downloads public data and looks stars up in public catalogues. Please credit
them in any work that uses SOLO's results, following each service's own guidance:

- NASA TESS mission data from the Mikulski Archive for Space Telescopes (MAST) at STScI.
- MIT Quick-Look Pipeline light curves and TESS target lists.
- NASA Exoplanet Archive and ExoFOP-TESS (Caltech/IPAC).
- ESA Gaia archive, and the copy at ARI Heidelberg.
- SIMBAD and VizieR (CDS, Strasbourg), and the Harvard copy of SIMBAD.
- IMCCE SkyBoT and NASA JPL Horizons, and the Minor Planet Center orbit file.

The small test files in `tests/fixtures` are cut from public TESS data.

## SIL Open Font License 1.1 (IBM Plex)

Copyright © 2017 IBM Corp. with Reserved Font Name "Plex"

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://openfontlicense.org

SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007

PREAMBLE

The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS

"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS

Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION

This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
