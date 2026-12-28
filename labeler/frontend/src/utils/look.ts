// label_ui_kit: how an object is drawn everywhere. The last digit of its number picks the color and the tens pick
// the line style, so #3, #13 and #23 are all yellow but solid, dashed and dotted: 50 looks in all.
import type { CSSProperties } from "react";

const COLORS = ["#b0764a", "#ff4d4d", "#4d94ff", "#ffd60a", "#2fd158", "#ff5ccf", "#22d9ee", "#ff9226", "#a874ff", "#a6e22e"];
const DARK_COLORS = new Set(["#b0764a"]);  // white text reads better on these
const DASHES = [[], [7, 4], [2.5, 3], [10, 3, 2.5, 3], [18, 5]];  // screen pixels
const PENDING = "#e2e8f0";  // clicked, SAM has not answered yet

export interface Look { color: string; ink: string; dash: number[] }

export function lookOf(objectId: number): Look {
  if (objectId < 0) return { color: PENDING, ink: "#17212b", dash: [] };
  const color = COLORS[objectId % 10];
  return { color, ink: DARK_COLORS.has(color) ? "#ffffff" : "#17212b", dash: DASHES[Math.floor(objectId / 10) % DASHES.length] };
}

/** Dash pattern for an SVG stroke; `px` is the size of one screen pixel in the drawing. */
export function dashArray(dash: number[], px = 1): string | undefined {
  return dash.length ? dash.map(length => length * px).join(" ") : undefined;
}

/** Colors for a chip or row that stands for the object. */
export function lookVars(objectId: number): CSSProperties {
  const { color, ink } = lookOf(objectId);
  return { "--object": color, "--object-ink": ink } as CSSProperties;
}
