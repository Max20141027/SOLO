// Plain-language names for SOLO's vetting checks. Stage = the order SOLO runs them in.
export type CheckInfo = { label: string; asks: string };

export const CHECKS: Record<string, CheckInfo> = {
  systematics_window: { label: "Spacecraft timing", asks: "Does the dip line up with a known spacecraft event, such as a momentum dump or the start of an orbit?" },
  shape: { label: "Dip shape", asks: "Is the shape like a planet crossing a star (flat bottom, sloped edges), rather than a spike, a step or a V?" },
  depth_radius: { label: "Size makes sense", asks: "Would the dip's depth mean an object too big to be a planet around this star?" },
  flare_artifact: { label: "Flare or glitch", asks: "Is the dip really the edge of a stellar flare or a one-off data glitch?" },
  secondary: { label: "Second eclipse", asks: "Is there a matching shallower dip half an orbit away, which would point to two stars eclipsing?" },
  sector_coincidence: { label: "Same time on other stars", asks: "Did many other stars dim at the same moment? That points to the camera, not the star." },
  known_object: { label: "Already known", asks: "Is this star already listed as having a planet candidate or an eclipsing companion?" },
  neighbours: { label: "Nearby stars", asks: "Could a nearby star that falls on the same pixels have made the dip?" },
  asteroid: { label: "Passing asteroid", asks: "Did a known asteroid cross this star's pixels during the dip?" },
  centroid: { label: "Light-centre shift", asks: "Does the centre of light move during the dip? A shift means the dimming star is not the target." },
  pixel_blur: { label: "Pixel check", asks: "Do the individual pixels show the dip where the target star is, not off to one side?" },
  multi_sector: { label: "Other sectors", asks: "Do other TESS sectors of this star show more dips that fit the same orbit?" },
  bkg_excursion: { label: "Background light", asks: "Did the sky background change at the same time (for example scattered sunlight)?" },
  codip: { label: "Shared dips", asks: "Do neighbouring stars on the detector show the same dip?" },
  dump_jitter: { label: "Pointing jitter", asks: "Was the spacecraft's pointing unsteady during the dip?" },
  flux_recovery: { label: "Returns to normal", asks: "Does the star come back to its normal brightness after the dip?" },
  sap_concordance: { label: "Raw vs corrected light", asks: "Is the dip the same depth before and after NASA's correction step?" },
  stellar_companion: { label: "Hidden companion", asks: "Is there a sign the star has a close companion that could dilute or mimic the dip?" },
  neighbour_leak: { label: "Light leak from a nearby star", asks: "Does a nearby star dip much more at the same moment, so that a little of its light leaking in explains this dip?" },
  variability: { label: "Star's own wobble", asks: "Could the star's own brightness changes have produced a dip this size?" },
};

export const checkLabel = (name?: string | null) => (name ? CHECKS[name]?.label ?? name.replace(/_/g, " ") : "");

export const STAGE_NAMES: Record<number, string> = {
  0: "Stage 0 · light curve",
  1: "Stage 1 · catalogues",
  2: "Stage 2 · pixels",
  3: "Stage 3 · other data",
};

export const RATINGS: { n: number; word: string }[] = [
  { n: 1, word: "Ruled out" },
  { n: 2, word: "Weak" },
  { n: 3, word: "Real dip, much unknown" },
  { n: 4, word: "Strong" },
  { n: 5, word: "Confirmed planet" },
];
