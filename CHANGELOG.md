# SOLO changelog

Newest first. Each update of the app shows the entries since the version you had.

## 0.7.0 (2026-12-13)
- New: the planet models now come with SOLO. Until now they were separate files that were not part of SOLO, so the Planet models page stayed empty. From this version on, every search is scored by them after the checks. A run you checked earlier can be scored from its Planet models page.
- New: a second planet model to pick from, AstraScout 1.0, next to the first one, Base. The Search page asks which of the two scores a search, and a run's Planet models page can score the run again with the other one. In a terminal: `--model base` or `--model astrascout_1.0` on `solo vet` and `solo ml-rank`.
- What to expect from AstraScout 1.0. It reads the results of five more checks than Base and gives a much shorter list of planet-like new dips, while keeping about as many known planets. On a sector that neither model had seen, it called 47 new dips planet-like where Base called 294, and it called 137 of the 200 dips of known planets planet-like where Base called 132. Most of the dips it leaves out are ones that SOLO's own checks reject anyway. It is new and has been tried on nine searches so far.
- What the models do not do. They only sort the dips a search found: they do not find more planets, and they do not choose the leads. The leads are still chosen by SOLO's checks.
- For the new dips with the highest scores (at most 80 per search), SOLO also fetches MIT's own light curve of the star from NASA's MAST archive, a small file of about 0.2 MB each, to see whether the dip shows there too.
- If your data folder has model files of its own (in `models/phase4`), SOLO keeps using those.
- The automatic checks of SOLO's code on Linux pass again. They had stopped at a type check since 0.6.3. Nothing changes inside SOLO from this.

## 0.6.4 (2026-12-11)
- Fixed on Windows: on a computer with Smart App Control switched on, an update could fail for hours, because Windows refused one of SOLO's starter programs ("An Application Control policy has blocked this file"). Most updates change only SOLO's own code. Those are now put in place without the starter programs, so that refusal no longer stops them. An update that also changes the other parts SOLO is built from still needs them, and may have to wait until Windows allows them again.
- Fixed: with "Install updates by themselves" switched on, an update that failed was tried again about every two minutes, and every try closed SOLO and opened it again. After a failed update SOLO now waits six hours before it tries again. "Check now" in Settings tries at once.

## 0.6.3 (2026-11-30)
- Fixed on Windows: while SOLO was open, the taskbar showed a small picture of coloured squares in place of SOLO's icon. SOLO's window never said which icon it has, so Windows drew a stand-in. The window and its taskbar button now show SOLO's icon.
- On Windows, SOLO now tells the taskbar that its window and its shortcuts are one program. If you pinned SOLO to the taskbar, the open window should now sit on that pinned icon and no longer appear as a second one. If you still see two, unpin SOLO once and pin it again.

## 0.6.2 (2026-11-28)
- Fixed: after "Check now" found an update, SOLO said to look at the bar at the top, but the bar only appeared up to a minute later. It now appears at once, and a few seconds after SOLO opens. "Check now" also brings the bar back if you had pressed "Later".
- The GitHub key box in Settings is gone. SOLO's code is public, so no key is needed, and updates always come from the public releases. A key that was saved earlier is removed from this computer.
- "How to cite" is now a button at the top of every page, and the Runs page points to it.
- The Downloads page is open to everyone. It shows GitHub's own public counts per version: how often SOLO was installed, and how often a copy updated to that version. SOLO still sends nothing about anyone: from this version on it fetches its update as one named file, checked against the release's checksum, and GitHub counts those fetches.
- The test machines that try every release no longer add to the download counts.

## 0.6.1 (2026-11-28)
- New: a "How to cite" page. SOLO now has a permanent reference number (a DOI at Zenodo), and the page gives the full reference for the version you are using, with a copy button and a BibTeX entry. The link is at the bottom of every page and in Settings.
- Run records and saved dip summaries now carry the same "How to cite" line.
- The README on GitHub shows pictures of the app and how to cite it.

## 0.6.0 (2026-11-28)
- The first public version. SOLO's code is now open to everyone on GitHub. The one-line installs work from this version on, and SOLO updates itself from the public releases without a GitHub key.
- Nothing changes inside SOLO since 0.5.13. The README now also names the site that the Ask SOLO model is downloaded from.

## 0.5.13 (2026-11-28)
- The test that every release goes through now also runs the Windows one-line install the normal way: into the real folder, with the Start menu and desktop shortcuts and the entry under Settings > Apps. It checks that SOLO opens by itself and that the Apps entry removes everything again. Nothing changes inside SOLO.

## 0.5.12 (2026-11-28)
- New: a one-line install for macOS and Linux, like the Windows one. Paste one line from the README into a terminal. It checks its download against the release's checksum and then runs SOLO's own install script.
- Honest about which computers SOLO runs on: Windows 10 or 11, Macs with an Apple chip and macOS 14 or newer, and Linux on 64-bit Intel or AMD computers. On an Intel Mac, on macOS 13 or older, and on ARM computers such as a Raspberry Pi, two parts SOLO needs do not exist, and the set-up used to fail there with a long error. It now says so in one plain sentence before anything is downloaded. The README said "macOS 11 or newer", which was wrong.
- Every release is now tried before anyone gets it. GitHub installs each download on a real Windows, Mac and Linux machine, opens SOLO and checks that it answers. Only then does the release become visible, so a broken build stays hidden.
- The Mac and Linux install now prints the exact command that removes SOLO again.

## 0.5.11 (2026-11-28)
- New: a one-line install for Windows. Open PowerShell, paste one line from the README and press Enter. It sets SOLO up exactly as Setup does (same folder, own Python, Start menu and desktop shortcuts, an entry under Settings > Apps), but with no Setup file, so Windows has nothing to show its blue "Windows protected your PC" box for. It checks its download against the release's checksum, tries again by itself when a part is blocked for a moment, and refuses to run while SOLO is open. Pasting the line again repairs an install. It works once a public release exists.
- Nothing changes inside SOLO itself.

## 0.5.10 (2026-11-28)
- New: on a small disk you can lower the free space SOLO always keeps on the data drive (50 GB) by setting `SOLO_DISK_FLOOR_GB` before starting SOLO, for example to `10`. Until now every download was refused on a drive with less than 50 GB free, however small the download.
- SOLO's own tests now pass on GitHub's test machines, which have small disks and write help text with colour codes. Nothing else changes inside SOLO.

## 0.5.9 (2026-11-28)
- Fixed: the Linux download (AppImage) could not be built, because a small checking tool was missing on the build machine. Nothing changes inside SOLO itself.

## 0.5.8 (2026-11-28)
- Fixed: the Windows installer could not be built since 0.5.2. A quoting mistake in the installer script stopped the build, so no new installer file could be made. Copies that were already installed kept updating and were not affected.
- "Report a problem" now leaves out two kinds of harmless log lines that used to fill the report and hide the real error, and hides folder names however they are written in the log.
- The automatic checks and builds on GitHub now stop after 45 minutes at most instead of running for hours when something hangs.

## 0.5.7 (2026-11-28)
- Fixed: the checks stopped at stage 2 with "gaia, simbad unavailable" whenever a main star catalogue answered with an error page instead of not answering at all. On 28 November both SIMBAD in Strasbourg and ESA's Gaia archive did. SOLO now switches to the Harvard and Heidelberg copies for any bad answer. On a run that paused, run the checks again.
- Fixed: the download limit did not hold for pixel images. SOLO assumed every pixel file is about 50 MB, but a very bright star's is over 1 GB, so a 0.2 GB limit let 1.8 GB through. SOLO now asks NASA's archive for each file's real size before it downloads it.
- Safer: the app now answers only its own page on this computer. A web page open in a browser can no longer send it orders.
- "Report a problem" hides star and dip numbers in the log lines it includes, and says clearly that a report sent on GitHub is public.
- The Start panel shows the real download size when "Only the brightest" is filled in or the checks stop before the pixel stage. The Runs list says "paused" when the checks stopped part-way.
- Plain messages instead of errors for: the checks or the status on a one-star `solo search` run, the planet models when their files are not on this computer, and the local asteroid check without its extra package.
- `solo --help` now describes every command. `solo inject` needs `--sources` with your own run names. `solo search` writes its log entry to the data folder's research log, the one the app shows.
- New README and a third-party notices file with the licences of everything SOLO uses.

## 0.5.6 (2026-11-07)
- Faster pages. Going back to a page now shows what it showed before straight away and quietly refreshes it, instead of starting blank. The full list of dips for a search (up to about 9 MB for a whole sector) is now downloaded once and only checked for changes after that, instead of on every dip you open and every return to the list. Big answers are sent compressed, and the chart tool (about two thirds of the app's page code) loads in the background after start-up instead of before the first page appears.
- A sector that NASA hasn't released yet now stops at once with "Sector N isn't released yet; try again in a few weeks" instead of "HTTPError: 404". The sector grid also stops offering sectors that are probably not out yet (on 7 November 2026 the newest was 107).
- No more "10 hours left" downloads when several sectors run at once. On a spinning hard drive (most USB backup drives, like a WD Elements), downloads now take turns with searches and checks instead of running beside them. Measured on 7 November: three downloads together ran at 13-14 MB/s each, but beside a search they fell to 0.25-0.64 MB/s within a minute, and beside checks to 0.03 MB/s, because the drive's arm kept jumping between reading and writing. Several downloads can still run together, and on an SSD nothing changes. A job held back says "Waiting for the data drive" and starts by itself.
- Only one set of checks runs at a time. Two together made Windows refuse SOLO's helper processes, so both dropped to one star at a time, and they could clash over the same file.
- When a step does drop to one star at a time, it now tries the helper processes again every 5 minutes on its own, instead of staying slow until you stop and continue it.
- Fixed: the "Download size" step showed as failed for any sector over the 2 GB ask-first limit, even though the download itself went ahead. It now uses the same limit as the download.

## 0.5.5 (2026-11-03)
- Fixed: right after SOLO reopened from an update, the Search page could show no "already searched" dots until you changed page, because it read the run list once while SOLO was still starting. It now tries again for about a minute.
- Fixed: a SOLO icon pinned to the Windows taskbar kept pointing at the old starter that Smart App Control blocks. Updates now fix taskbar pins too, along with the Start menu and desktop shortcuts.
- Searches now run one at a time; a download or the checks can still run beside one. Measured on a 32-thread PC, two searches together each ran at about a third of the speed of one alone, so together they were slower than one after the other, and they used about 20 GB of memory, enough for the window to drop pages. Queued searches start by themselves when the one before finishes, so starting several sectors at once still works and their times are far more predictable.
- When Windows won't start SOLO's helper processes and a step falls back to one star at a time, the job's status line now says so in plain words.
- Steadier "time left". The number beside Stop now counts down with the clock and only moves gradually toward each new estimate, instead of jumping by hours whenever one minute ran slow or fast (for example while the asteroid or star-catalogue services were slow, or another job started). A new stage still starts with its own fresh estimate.
- Fixed: a job that continued after SOLO reopened kept its old end time, so the jobs list could show the wrong running time.

## 0.5.4 (2026-11-03)
- A stopped or failed download now has a Continue button, like a search. It downloads the rest (files already on the drive are skipped) and then runs the search, checks and report that were planned after it.

## 0.5.3 (2026-11-02)
- New check, "light leak from a nearby star": a dip is rejected when a star within about 2 minutes of arc (6 pixels) has a much bigger dip at the same moment and a small share of its lost light reaching our star would explain ours. Stars closer than one pixel are marked unsure instead, because then SOLO can't tell which one dims. Tested on all the saved searches: it rejects the lead that prompted it, none of about 39,000 dips on known planets and planet candidates, and none of the 7,233 fake planets. It only sees neighbours that were searched in the same run. The planet models always count it as a veto.
- A dip less than 70% covered by data (cut by a gap) can no longer be a lead. It is not thrown out, only kept off the leads list. About 1.6% of fake planets are affected.
- About 400 dips that were "already known" (mostly listed eclipsing stars and NASA pipeline signals) become rejected by the new check when their run is checked again.
- These are vetting rules 6. A run checked with older rules keeps its stored results; continuing a check started with older rules asks for a fresh start. None of the rated stars change.

## 0.5.2 (2026-11-02)
- Fixed: on Windows with Smart App Control switched on, SOLO could stop opening after an update ("uv trampoline failed to spawn Python child process ... os error 4551"). Each update rebuilt the small unsigned starter programs in SOLO's folder, and Windows blocked the new copy. SOLO now opens, reopens after an update, and starts its jobs with its own Python directly, so those starters are never used. This update also points the SOLO shortcuts on the Start menu and desktop at the new way of opening. Smart App Control can stay on.
- Fixed: jobs started while SOLO was opened by hand could fail at once with "No module named 'solo'" (bug #9).

## 0.5.1 (2026-11-02)
- The asteroid check now asks the asteroid service once per dip instead of 5 to 12 times. It asks at the middle of the dip with a wider circle and follows each asteroid along its reported motion, so the answer is the same while stage 2 of the checks becomes several times faster (a full sector was taking about 12 hours there).

## 0.5.0 (2026-11-02)
- New copies of SOLO ask before installing an update ("Update now" / "Later") instead of updating by themselves. Anyone who already had SOLO keeps automatic updates; it can be switched either way in Settings.
- Before any search that downloads, SOLO now shows how much it will download (light curves, plus pixel images during the checks) and the free space left, and waits for "Download and start".
- New "Be gentle" setting: two processor cores per job and one job at a time, so the computer stays cool and usable.
- A welcome screen for new users, before the tour, saying exactly what SOLO touches on the computer and which websites it contacts. It can be read again from Settings.
- When Windows refuses to start SOLO's helper processes ("WinError 6"), SOLO now waits 15 seconds and tries again, up to three times, before falling back to one star at a time. The refusal comes and goes, so a retry usually gets full speed back.
- The checks' first step ("Reading all ... light curves") now prints "compared N of M" every 1,000 light curves. A counting mistake meant the first line only came at 8,000, so it looked stuck for an hour or more.
- No more screens of "All-NaN slice encountered" warnings at the start of the checks. They were harmless (stars with no data in part of the sector), now silenced in the last two places that printed them.
- The "Checks up to" hint now says what Stage 3 really does: it downloads other sectors for every star that passes, which can add several hours.
- The checks' pixel stage no longer stops early at half the download limit (bug report #8). The two download helpers used to get 4 GB each of the 8 GB limit, so one helper given the big files paused the job with only 6.3 GB needed in total. They now share the whole limit.

## 0.4.17 (2026-11-02)
- Light curves page: the star list has Leads / Passed / All tabs (it opens on Leads when a run has any). Leads are tagged "lead", stars with a dip that passed the checks say "passed", and the list shows leads first.
- Above a star's light curve, each dip link now says "lead", "passed" or "rejected"; rejected dips are greyed out and shaded lighter on the plot.
- "Strongest candidates first" on the dips list now puts leads at the very top.

## 0.4.16 (2026-11-01)
- The "So far" summary in the checks log now names up to three leads by TIC number instead of "and 1 more". When the line gets long, it shortens the list of reasons for rejection first.

## 0.4.15 (2026-11-01)
- New "Leads" tab on a run's dips list: the dips SOLO named as leads while checking, with a small "lead" tag (and its grade) beside each one everywhere in the list. Updates as the checks find more.

## 0.4.14 (2026-11-01)
- New "Order" menu on a run's dips list: strongest candidates first (the new default), clearest dip, deepest, longest, smallest if a planet, brightest star, your rating, or time in the sector. Clicking a column heading still sorts by that column.
- "Strongest candidates first" puts dips that passed the checks on top, then those with the fewest failed and unsure checks, then the planet models' scores (when the run has them), then signal-to-noise.
- While SOLO is still checking a run, its dips list re-reads itself every minute ("updating as checks finish"), so the order keeps up. The checks save their results at the end of each stage, so the order changes stage by stage.

## 0.4.13 (2026-11-01)
- Clearer label in the dips list: a star with several dips now shows "dip 2 of 3" (this star's second-strongest of three) instead of "#2". Each star is counted on its own; hover for a note.

## 0.4.12 (2026-11-01)
- The checks no longer fill the log with hundreds of "All-NaN slice encountered" lines. They came from time stretches where no star has data (such as the gap in the middle of a sector) and were harmless.

## 0.4.11 (2026-11-01)
- New: the Search page lists every TESS sector as a button. Click the ones you want instead of typing numbers; click again to unpick, or press Clear. A green dot marks sectors you already searched on this computer.
- If you pick more sectors than this computer should run at once, or more than its free disk space can hold, a warning explains why. You can still start them: SOLO runs as many at once as the computer can take and the rest wait their turn.
- The tour shows the new sector buttons.

## 0.4.10 (2026-11-01)
- Fixed (bug report #6): searches in the installed Windows app still failed with "worker pool terminated abnormally". SOLO now finds the real Python from the app's own settings file instead of trusting Windows to say where it is, and starts its helper processes with that.
- Safety net: if the helper processes still never finish a single star, SOLO no longer gives up. It carries on searching one star at a time by itself. That is slower (roughly 7 seconds a star), but the search finishes. The log says when this happens.
- Press Continue on a failed search to pick it up again.

## 0.4.9 (2026-11-01)
- Fixed: on Windows, searches in the installed app could fail at once with "worker pool terminated abnormally" and "[WinError 6] The handle is invalid". The helper processes were being started through a small launcher instead of Python itself, so they lost the connection to the search. They now start Python directly. Press Continue on a failed search to pick it up again.

## 0.4.8 (2026-11-01)
- Much faster on big runs. SOLO now keeps a run's tables in memory once read, instead of reading them from disk again for every page, every dip and every little dip picture. Opening a dip after the first one is now near-instant, even on whole-sector runs.
- A run with tens of thousands of dips shows them 300 at a time ("Show 300 more"), so the page no longer freezes. j and k still step through all of them.
- "Not looked at yet" on the Runs page only fetches the dips that passed, not every dip of six runs.
- The jobs list no longer re-measures the computer every 2 seconds.
- SOLO reads your newest runs in the background when it starts, so the first click is quick too.

## 0.4.7 (2026-11-01)
- Easier installs for Mac and Linux. Mac: a SOLO app you drag into Applications; the first time you open it, it sets itself up with a message on screen and then opens, no Terminal needed. Linux: a single AppImage file that does the same and adds SOLO to the apps menu. Both are built with each release.
- SOLO's own icon on Mac and in the Linux apps menu.

## 0.4.6 (2026-11-01)
- Mac: a double-click installer, `Install SOLO (Mac).command`, in the SOLO folder. If macOS says it can't open it, right-click it, choose Open, then Open again.

## 0.4.5 (2026-11-01)
- A brand-new user's first tour now has a made-up example run to show (dips, light curves, checks), so every step has something to point at. It disappears as soon as the tour ends or is skipped, and it is never written to your data folder. Anyone who already has runs or has finished the tour never sees it.
- During the tour, keys like 1-5 no longer act on the page behind it.

## 0.4.4 (2026-11-01)
- Light curves open much faster on big runs. SOLO used to search a folder of tens of thousands of files for every star you clicked; now it reads the folder once and remembers it. The first star in a run can still take a moment.

## 0.4.3 (2026-11-01)
- Fixed: after an update the window could keep showing the old page (so, for example, the Sector box still refused commas). SOLO now always loads the newest page.

## 0.4.2 (2026-11-01)
- A new guided tour. It opens each page for you, highlights the part it's talking about and shows how it works, for example typing "81, 82" into the Sector box. It covers searching, time left, runs, the dip pages, SOLO's brief and suggestion, Ask SOLO, the planet models, fake-planet tests, the research log, updates and Report a problem.
- Start the tour any time with the new Tour button at the top right. Arrow keys move through it and Esc ends it.

## 0.4.1 (2026-11-01)
- Each running job in Search now shows about how many minutes it has left, next to Stop. For the checks it is the time left in the current stage. It says "working out time left" for the first minute or so.
- Search several sectors at once: type them with commas, like "81, 82". Each sector gets its own run (your run name plus _s81, _s82) and they take turns.

## 0.4.0 (2026-11-01)
- SOLO AI. Every dip and every run now has a "SOLO brief": a plain summary of what was found, the checks and the planet model scores.
- "SOLO's suggestion" on every dip: a suggested rating with its reasons, by fixed rules. It is never above 3 and never replaces your own rating.
- Running jobs in Search show a plain progress line, such as which vetting stage they are on.
- "Ask SOLO": ask questions about a dip or a run. It uses a small free model (Microsoft Phi-3.5 mini) that runs on your own computer; download it once (about 2.8 GB) from the dip page or Settings. Your questions never leave your computer. It can be wrong, so check what it says.

## 0.3.0 (2026-11-01)
- Phase 4 is in. The checks now use vetting rules 5 (adds the periodic-wave check and fixes from the fake-planet tests), and after the checks every dip is scored by the two planet models.
- New "Planet models" page for each run (button at the top right of a run): new dips not on any catalogue, every kept dip best score first, what each model thinks, and why dips were dropped. Older runs can be scored from that page.
- New "Fake-planet tests" page: how many made-up planets SOLO found, by planet size, dip length, star brightness and kind of star, with the likely range for each.
- The Gaia star catalogue now falls back to Heidelberg's copy when ESA can't be reached, like SIMBAD does with Harvard's.

## 0.2.10 (2026-11-01)
- Mac and Linux: a new install script (`sh install/install.sh`) sets SOLO up in its own folder with a menu or Applications entry, and SOLO then keeps itself up to date there too. `--uninstall` removes it.
- Getting ready for the first public release: a release build on GitHub and a release checklist.

## 0.2.9 (2026-11-01)
- "Report a problem" is now a button at the top right of every page, and a job that failed in Search has a "Report this" link next to it.

## 0.2.8 (2026-11-01)
- Downloads page: counts the copy installed on the owner's laptop.

## 0.2.7 (2026-11-01)
- "Run checks again" button on a finished, stopped or failed checks job in Search: runs all the checks on that run again from the start, then writes the report.
- An update now waits at most 10 minutes for running checks and reports. After that they are paused and start over once the update is in, so an update can't get stuck behind a slow check.

## 0.2.6 (2026-11-01)
- "Report a problem" at the bottom of every page. Describe what went wrong, see the whole report (with the last lines of SOLO's log and your folder names hidden), then send it on GitHub or copy it. Nothing is sent until you press Send on the GitHub page.

## 0.2.5 (2026-11-01)
- When the SIMBAD star catalogue in Strasbourg can't be reached, SOLO now uses Harvard's copy of the same catalogue instead of skipping the check. Each computer running SOLO asks the catalogue directly; nothing goes through anyone else's computer.

## 0.2.4 (2026-11-01)
- "What's new" is now called "Changelog".
- A Downloads page for the owner's copy of SOLO: how many times SOLO has been downloaded, by version. GitHub does the counting when someone downloads an installer from a release page; SOLO itself still sends nothing about the people who use it.

## 0.2.3 (2026-11-01)
- Fixes "The update could not be installed". Updating now waits until the old SOLO window and its jobs have fully closed before swapping in the new version, and tries the install up to three times if Windows or a virus scanner is still holding a file.
- From now on each update uses the newest update steps, so fixes to updating work straight away.

## 0.2.2 (2026-11-01)
- A short tutorial for new users: what SOLO does, choosing the data folder (SOLO can make it), what this computer can handle, a first search, rating dips, and what a result means. It opens once by itself; "Tutorial" at the bottom of every page opens it again.

## 0.2.1 (2026-11-01)
- Runs list: Stars, Dips, Passed and Rejected are now filled in for runs that never had a report written (counted straight from the run's tables).
- "Not looked at yet" now skips dips that are too big to be a planet or already on NASA's lists, shows one line per star, and puts dips with the fewest unsure checks first.

## 0.2.0 (2026-11-01)
- SOLO now updates itself. It checks for a new version, pauses running searches, installs the update and continues the searches afterwards.
- A "What's new" page lists the changes in each version.
- Web checks use the computer's own certificate list, which fixes "CERTIFICATE_VERIFY_FAILED" downloads on some Windows computers.
- On the first start SOLO looks for an existing SOLO_data folder on your drives.

## 0.1.0 (2026-11-01)
- First app: runs, dips with close-ups and checks, ratings 1 to 5, research log, light-curve viewer.
- Its own window on Windows, with a Start menu and desktop icon, and an installer.
- Search page: download, search, checks and report for a sector, with a live log.
- "This computer": how many sectors this computer can safely search at once.
