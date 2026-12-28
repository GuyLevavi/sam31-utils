import type { MaskPolygon } from "../types/annotation";

interface Outlined { objectId: number; polygons?: MaskPolygon[] }

/** Objects whose mask is at the point, smallest first; if there is none, the nearest one within reach. */
export function objectsAt(objects: Outlined[], x: number, y: number, reach: number): number[] {
  const hits: Array<{ objectId: number; area: number }> = [];
  let near: { objectId: number; distance: number } | undefined;
  for (const { objectId, polygons = [] } of objects) {
    let inside = false;
    let area = 0;
    for (const polygon of polygons) {
      let twice = 0;
      polygon.forEach(([x2, y2], index) => {
        const [x1, y1] = polygon[(index || polygon.length) - 1];
        twice += x1 * y2 - x2 * y1;
        if ((y1 > y) !== (y2 > y) && x < x1 + ((y - y1) / (y2 - y1)) * (x2 - x1)) inside = !inside;
        const along = Math.max(0, Math.min(1, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2 || 1)));
        const distance = Math.hypot(x1 + along * (x2 - x1) - x, y1 + along * (y2 - y1) - y);
        if (distance <= reach && (!near || distance < near.distance)) near = { objectId, distance };
      });
      area += Math.abs(twice) / 2;
    }
    if (inside) hits.push({ objectId, area });
  }
  if (hits.length) return hits.sort((a, b) => a.area - b.area).map(({ objectId }) => objectId);
  return near ? [near.objectId] : [];
}
