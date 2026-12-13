# SOLO

**Single-transit Orbit Locator for Overlooked planets**: a search for single
transit dips in NASA TESS light curves, with vetting checks and a local app for
looking at the results.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24638536.svg)](https://doi.org/10.5281/zenodo.24638536)

> **Please credit SOLO.** If you find a candidate with SOLO, please credit
> "SOLO (Maxwell Gergely)" when you report or publish it. See
> [How to cite](#how-to-cite).

A planet on a long orbit may cross its star only once while TESS is watching.
Most searches need two or more dips, so they miss these. SOLO looks for the
single dips, then runs checks that throw out the usual false alarms: spacecraft
effects, asteroids, nearby stars, eclipsing pairs and stars that vary.

**What SOLO finds is a candidate, never a discovery.** A dip that passes every
check still needs a second look: another dip, another telescope, an astronomer's
opinion.

## What it looks like

These pictures show SOLO's made-up example stars (the "Example data" label at
the top right), not real ones. You can open the same pages yourself: on Windows
from the Start menu entry "SOLO (example stars)", elsewhere with
`solo-desktop --demo`.

A run, with the dips that passed every check:

![A run in SOLO: three example dips that passed every check](docs/screenshots/run.png)

One dip that passed, with SOLO's summary in plain words and a place for your
own rating:

![A dip that passed, with its light curve and a plain-words summary](docs/screenshots/dip-passed.png)

One dip that SOLO threw out, with the reason at the top:

![A dip that was rejected because the centre of light moved during the dip](docs/screenshots/dip-rejected.png)

## Install

SOLO runs on:

- **Windows** 10 or 11 (64-bit),
- **Mac** with an Apple chip (M1 or newer) and macOS 14 or newer,
- **Linux** on a 64-bit Intel or AMD computer.

Intel Macs, older macOS and small ARM computers such as a Raspberry Pi are not
supported yet (see [Known limits](#known-limits)). SOLO needs an internet
connection. Setting it up downloads about 300 MB (Python and the science
packages). Searching one whole TESS sector downloads about 26 GB of public NASA
data, so use a drive with room.

Get the files from the [releases page](https://github.com/Max20141027/SOLO/releases).

**Windows, with one line:** open PowerShell (press Start, type `PowerShell`,
press Enter), paste this line and press Enter:

```powershell
irm https://github.com/Max20141027/SOLO/releases/latest/download/get-solo.ps1 | iex
```

It installs SOLO for your user only (no administrator rights), sets up its own
Python, adds SOLO to the Start menu and the desktop, and opens it. There is no
Setup file this way, so Windows has nothing to show its blue "Windows protected
your PC" box for. Paste the line again to repair SOLO. Uninstall it from
Settings > Apps; your data folder and settings stay.

**Windows, with Setup:** unzip `SOLO-Setup-<version>-windows.zip` and run
`SOLO-Setup-<version>.exe`. It installs the same thing in the same place. The
installer is not code-signed yet, so Windows shows the blue box: choose
**More info**, then **Run anyway**. If Windows blocks it outright (see
[Known limits](#known-limits)), use the one line above instead.

**macOS and Linux, with one line:** open a terminal, paste this line and press
Enter:

```bash
curl -LsSf https://github.com/Max20141027/SOLO/releases/latest/download/get-solo.sh | sh
```

It installs SOLO for your user only (no administrator password), sets up its
own Python and adds SOLO to your apps. On a Mac this builds SOLO's app on your
Mac instead of downloading it, so Apple's warning about downloaded apps should
not appear. Paste the line again to repair SOLO. To remove it, paste the same
line with ` -s -- --uninstall` added at the end.

**macOS, with the app:** open `SOLO-<version>-mac.dmg` and drag SOLO into
Applications. The first time, right-click SOLO and choose **Open** (newer macOS:
System Settings > Privacy & Security > **Open Anyway**), because the app is not
signed by Apple yet. The first start sets SOLO up and takes a few minutes.

**Linux, with the AppImage:** make `SOLO-<version>-x86_64.AppImage` executable
and run it. The first start sets SOLO up and adds it to the apps menu.

**macOS and Linux, from the files:** unzip `SOLO-<version>-mac-linux.zip`, open
a terminal in that folder and run `sh install/install.sh`. Remove it with
`sh install/install.sh --uninstall`.

**From the source (any system):** you need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Max20141027/SOLO.git
cd SOLO
uv sync --extra app
uv run solo app --demo      # the app with made-up example stars
```

## First steps

**In the app.** Open SOLO and follow the tour. On the **Search** page pick a
sector, put `200` in **Only the brightest** for a first try (a few minutes
instead of a few hours), and press Start. SOLO shows the download size and waits
for your OK. When the checks finish, open the run and step through the dips.

**In a terminal.** The same steps, one command each:

```bash
uv run solo fetch --sector 1 --limit 200             # download 200 light curves (about 400 MB)
uv run solo sector --sector 1 --limit 200 --run-id first_try
uv run solo vet --run-id first_try                   # run the vetting checks
uv run solo report --run-id first_try                # write tables and figures
uv run solo app                                      # look at the results in your browser
```

Other useful commands:

```bash
uv run solo search --tic 261136679 --sectors 1   # a quick look at one star (search only, no checks)
uv run solo status --run-id first_try            # where a run has got to
uv run solo-desktop                              # the app in its own window
uv run solo --help                               # every command
```

The checks download a "pixel file" for each star that still has a dip standing.
Most are about 50 MB, but a very bright star's can be over 1 GB, and "only the
brightest" picks exactly those stars. SOLO stops at a limit instead of filling
your disk: 2 GB for `solo vet` (change it with `--max-download-gb`) and 8 GB in
the app. To carry on with a higher limit:
`uv run solo vet --run-id first_try --resume --max-download-gb 8`.

Add `--data-dir <folder>` to any command to choose where downloads and runs go.
Without it SOLO uses `C:\SOLO_data` on Windows and `~/solo_data` elsewhere, or
the folder in the `SOLO_DATA_DIR` environment variable.

## What SOLO does on your computer and online

- It reads and writes only in the data folder you choose, plus a small folder
  for its own settings and job list.
- The app listens on `127.0.0.1` only, so other computers cannot open it.
- There are no accounts and no tracking. Your results, ratings and notes stay on
  your computer.
- It downloads public data and looks stars up in public catalogues, straight
  from your computer: NASA's MAST archive, MIT's TESS pages, the NASA Exoplanet
  Archive and ExoFOP, Gaia, SIMBAD and VizieR, and the asteroid services at
  IMCCE and NASA JPL. Those services see your internet address and which stars
  you ask about, as with any website.
- It asks GitHub whether a newer SOLO exists and asks you before installing it.
- If you switch on Ask SOLO, its language model (2.8 GB) is downloaded once from
  its public page on Hugging Face. Your questions are answered on your computer
  and go nowhere.
- "Report a problem" opens a GitHub page with the report filled in. Nothing is
  sent until you press the button there, and reports on GitHub are public.

## Known limits

- **Unsigned installers.** Windows and macOS warn about SOLO's installer files
  because they are not code-signed yet. On Windows the one-line install has no
  installer file and avoids the warning. On Windows 11 with **Smart App
  Control** switched on, Windows may refuse the Setup program outright (use the
  one line instead), and now and then it blocks one of SOLO's parts with "An
  Application Control policy has blocked this file". That block comes and goes:
  it can pass in a minute or last for hours. The one-line install tries again
  by itself. Most updates change only SOLO's own code and are installed without
  the parts Windows blocks. An update that needs them keeps the old version if
  it cannot be installed, and tries again six hours later.
- **Free disk space.** SOLO always leaves 50 GB of the data drive free, and
  refuses any download that would go below that, even a small one. On a small
  disk, lower the amount by setting the environment variable
  `SOLO_DISK_FLOOR_GB` (for example to `10`) before starting SOLO.
- **Planet models.** After the checks, two "planet models" give every dip a
  score from 0 to 1 as a second opinion. They come with SOLO. For the first
  of the two you can pick Base or the newer AstraScout 1.0 when you start a
  search. The models only sort the dips a search found: they do not find more
  planets, and the leads are still chosen by SOLO's checks, not by a model.
  AstraScout 1.0 is new and has been tried on nine searches so far.
- **Ask SOLO** needs a one-time 2.8 GB download and can be wrong. Everything
  else works without it.
- **Local asteroid check.** `solo asteroids` and `solo vet --asteroids local`
  need the extra package `kete` (`uv pip install kete`). The default asteroid
  check uses a web service and needs nothing extra.
- **Which computers.** Two parts SOLO needs (the transit model `batman` and the
  engine behind Ask SOLO) are only published ready-made for some systems. So
  SOLO cannot be set up on Macs with an Intel chip, on macOS 13 or older, or on
  ARM computers running Linux, such as a Raspberry Pi. On Linux it needs a
  system from about 2019 or later (glibc 2.28, for example Ubuntu 20.04).
- **Tested on** Windows 11 and Ubuntu with Python 3.12. Every release is also
  installed and opened automatically on a Windows, a Mac and a Linux machine
  before it is published, but the Mac app and the Linux AppImage have had far
  less use by people than the Windows version.
- **Two-minute data only.** SOLO searches the TESS 2-minute light curves from
  the SPOC pipeline. Stars that only have full-frame data are not searched.
- **False alarms.** Most dips that pass the checks are still not planets. The
  fake-planet tests (`solo inject`) show what SOLO can and cannot find.

## Run record

Every report writes a `RUN_RECORD.txt` next to its results: the SOLO version,
the code commit, when the run started, a fingerprint of the settings and the
vetting rules used. The app adds the same record to its exports. It helps show
when and how a result was made, but it is not proof on its own, since files on
your own computer can be edited.

## Private skip list

To make your copy of SOLO skip some stars (for example ones you are already
following up), put their TIC numbers, one per line, in a file called
`ignore_list.local` in your data folder or next to the code, or point the
`SOLO_IGNORE_LIST` environment variable at a file. Git ignores `*.local`
files, so the list never goes into the repository.

## Building the app's web page

The page lives in `web/` (React, TypeScript, Vite, Tailwind, Plotly):

```bash
cd web
npm ci
npm run build      # writes the page into solo/app/web
```

## Tests

```bash
uv sync --extra app --extra fit
uv run pytest          # tests that need the internet are skipped
```

## How to cite

If SOLO helped you find or check a candidate, please cite it:

> Gergely, M. (2026). SOLO: Single-transit Orbit Locator for Overlooked planets
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24638536

Add the version you used, for example "(Version 0.6.1)" after the title. The
number is a DOI and always leads to the newest version. In the app, the
**How to cite** button at the top of every page gives the full line for your
version and a BibTeX entry. On GitHub, the "Cite this repository" button reads
[CITATION.cff](CITATION.cff).

## Licence and credits

SOLO is under the MIT licence. See [LICENSE](LICENSE). It builds on other
people's software, data and services, listed with their licences in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). One of them, the transit
model `batman`, is under the GNU GPL version 3.

This work uses data collected by NASA's TESS mission, obtained from the MAST
archive at the Space Telescope Science Institute.
