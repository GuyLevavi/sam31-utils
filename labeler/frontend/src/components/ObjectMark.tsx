import { dashArray, lookOf } from "../utils/look";

/** Small sample of an object's color and line style, the same as its outline on the picture. */
export default function ObjectMark({ id }: { id: number }) {
  const { color, dash } = lookOf(id);
  return (
    <svg className="object-mark" width={20} height={14} viewBox="0 0 20 14" aria-hidden="true">
      <rect x={2} y={2} width={16} height={10} rx={2.5} fill={color} fillOpacity={0.25} stroke="#17212b" strokeWidth={3.6} />
      <rect x={2} y={2} width={16} height={10} rx={2.5} fill="none" stroke={color} strokeWidth={2.4} strokeDasharray={dashArray(dash, 0.75)} />
    </svg>
  );
}
