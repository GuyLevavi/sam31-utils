// label_ui_kit: what SAM and the viewer hold in memory on the pod, also when another clip is open here.
import { create } from "zustand";
import { getMemory, type MemoryState } from "../api/sam";

export const useMemoryStore = create<{ memory?: MemoryState }>(() => ({}));

export async function loadMemory() {
  try { useMemoryStore.setState({ memory: await getMemory() }); } catch { /* the next poll catches up */ }
}

/** "31 to 46, 0" */
export const rangesText = (ranges: Array<[number, number]>) => ranges.map(([from, to]) => from === to ? `${from}` : `${from} to ${to}`).join(", ");
