// label_ui_kit: where the number of each object goes on the picture.
export type Box = [number, number, number, number];  // left, top, right, bottom
export interface TagItem { id: number; box: Box; selected: boolean }
export interface Tag { id: number; x: number; y: number; width: number; height: number; selected: boolean }

const overlaps = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

/** Puts each tag beside its object, on the first side where it covers no other tag. `px` is the size of one screen pixel. */
export function placeTags(items: TagItem[], px: number, imageWidth: number, imageHeight: number): Tag[] {
  const taken: Box[] = [];
  const tags: Tag[] = [];
  for (const { id, box, selected } of [...items].sort((a, b) => Number(b.selected) - Number(a.selected))) {
    const width = (String(id).length * (selected ? 9 : 7) + (selected ? 18 : 14)) * px;
    const height = (selected ? 18 : 14) * px;
    const gap = (selected ? 9 : 4) * px;  // the selected one has corner marks around it
    const [left, top, right, bottom] = box;
    const places: Array<[number, number]> = [[left, top - gap - height], [left, bottom + gap], [right + gap, top], [left - gap - width, top], [right + gap, bottom - height], [left - gap - width, bottom - height]];
    const inside = places.map(([x, y]): Box => {
      const x1 = Math.max(0, Math.min(imageWidth - width, x));
      const y1 = Math.max(0, Math.min(imageHeight - height, y));
      return [x1, y1, x1 + width, y1 + height];
    });
    const place = inside.find(spot => !overlaps(spot, box) && !taken.some(other => overlaps(spot, other))) ?? inside[0];
    taken.push(place);
    tags.push({ id, x: place[0], y: place[1], width, height, selected });
  }
  return tags;
}

export function boundsOf(polygons: Array<Array<[number, number]>>): Box | undefined {
  let box: Box | undefined;
  for (const polygon of polygons) for (const [x, y] of polygon) {
    box = box ? [Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y)] : [x, y, x, y];
  }
  return box;
}
