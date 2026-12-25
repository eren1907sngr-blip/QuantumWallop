import type { CSSProperties } from "react";
import "./mascot.css";

/** Row order of sprites.png. Every row is a 48-frame loop of 64x60 px frames. */
const STATES = ["idle", "scan", "alert", "clean", "think", "sleep"] as const;
export type MascotState = (typeof STATES)[number];

const LABELS: Record<MascotState, string> = {
  idle: "waiting",
  scan: "scanning a transaction",
  alert: "raising a fraud alert",
  clean: "happy, the transaction looks fine",
  think: "thinking",
  sleep: "asleep",
};

/** The QuantumWallop atom. `scale` is a whole number so the pixels stay square. */
export function Mascot({ state, scale = 2 }: { state: MascotState; scale?: number }) {
  const style = { "--row": STATES.indexOf(state), "--scale": scale } as CSSProperties;
  return <div key={state} className="mascot" role="img" aria-label={`QuantumWallop mascot, ${LABELS[state]}`} style={style} />;
}
