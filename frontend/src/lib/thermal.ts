/*
  Diverging coolant-temperature scale: cold pole → neutral grey at the design mean → hot pole.
  Interpolated in OKLab so equal temperature steps look like equal colour steps.
*/

const COLD = "#3b82d6";
const NEUTRAL = "#8b95a3";
const HOT = "#e4643b";
export const SCALE_MIN_C = 22;
export const SCALE_MID_C = 38;
export const SCALE_MAX_C = 56;

type Oklab = [number, number, number];

function srgbToLinear(channel: number): number {
  const c = channel / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linearToSrgb(channel: number): number {
  const c = channel <= 0.0031308 ? channel * 12.92 : 1.055 * channel ** (1 / 2.4) - 0.055;
  return Math.round(Math.min(Math.max(c, 0), 1) * 255);
}

function hexToOklab(hex: string): Oklab {
  const value = Number.parseInt(hex.slice(1), 16);
  const r = srgbToLinear((value >> 16) & 255);
  const g = srgbToLinear((value >> 8) & 255);
  const b = srgbToLinear(value & 255);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToHex([L, a, b]: Oklab): string {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const r = linearToSrgb(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
  const g = linearToSrgb(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
  const bl = linearToSrgb(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s);
  return `#${[r, g, bl].map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

const STOPS = [hexToOklab(COLD), hexToOklab(NEUTRAL), hexToOklab(HOT)];

function mix(from: Oklab, to: Oklab, t: number): Oklab {
  return [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t, from[2] + (to[2] - from[2]) * t];
}

export function coolantColor(temperatureC: number): string {
  if (temperatureC <= SCALE_MID_C) {
    const t = Math.min(Math.max((temperatureC - SCALE_MIN_C) / (SCALE_MID_C - SCALE_MIN_C), 0), 1);
    return oklabToHex(mix(STOPS[0], STOPS[1], t));
  }
  const t = Math.min(Math.max((temperatureC - SCALE_MID_C) / (SCALE_MAX_C - SCALE_MID_C), 0), 1);
  return oklabToHex(mix(STOPS[1], STOPS[2], t));
}

export const LEGEND_STOPS = [22, 30, 38, 47, 56].map((t) => ({ t, color: coolantColor(t) }));

/*
  Sequential junction-temperature scale for the rack heat map: one warm hue from a dark,
  recessive tone (cool die) to a bright one at the 85 °C throttle point.
*/
export const JUNCTION_MIN_C = 40;
export const JUNCTION_MAX_C = 85;
const JUNCTION_STOPS = [hexToOklab("#323b46"), hexToOklab("#f0894f")];

export function junctionColor(temperatureC: number): string {
  const t = Math.min(Math.max((temperatureC - JUNCTION_MIN_C) / (JUNCTION_MAX_C - JUNCTION_MIN_C), 0), 1);
  return oklabToHex(mix(JUNCTION_STOPS[0], JUNCTION_STOPS[1], t));
}
