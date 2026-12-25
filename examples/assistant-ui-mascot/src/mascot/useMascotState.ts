import { useAuiState } from "@assistant-ui/react";
import { useEffect, useLayoutEffect, useState } from "react";
import type { MascotState } from "./Mascot";

const MIN_SCAN_MS = 1200; // answers can arrive in milliseconds; keep the scan long enough to see
const REACTION_MS = 12_000;
const SLEEP_AFTER_MS = 60_000;

const REACTIONS: Record<string, MascotState> = { high: "alert", elevated: "think", low: "clean" };

/** Maps the current assistant-ui thread to a mascot state. Use it inside AssistantRuntimeProvider. */
export function useMascotState(): MascotState {
  const running = useAuiState((s) => s.thread.isRunning);
  const draft = useAuiState((s) => s.thread.composer.text);
  const lastId = useAuiState((s) => s.thread.messages.at(-1)?.id);
  const risk = useAuiState((s) => s.thread.messages.at(-1)?.metadata.custom.risk);
  const reaction = typeof risk === "string" ? REACTIONS[risk] : undefined;

  const [scanning, setScanning] = useState(false);
  const [phase, setPhase] = useState<"reacting" | "resting" | "asleep">("resting");

  useEffect(() => {
    if (running) {
      setScanning(true);
      return;
    }
    const timer = setTimeout(() => setScanning(false), MIN_SCAN_MS);
    return () => clearTimeout(timer);
  }, [running]);

  // A finished answer starts a reaction (layout effect: no idle frame in between).
  useLayoutEffect(() => {
    if (scanning) return;
    setPhase(reaction ? "reacting" : "resting");
    const timer = setTimeout(() => setPhase("resting"), REACTION_MS);
    return () => clearTimeout(timer);
  }, [scanning, lastId, reaction]);

  // Typing wakes the mascot and restarts the countdown to sleep.
  useEffect(() => {
    if (scanning) return;
    setPhase((p) => (p === "asleep" ? "resting" : p));
    const timer = setTimeout(() => setPhase("asleep"), SLEEP_AFTER_MS);
    return () => clearTimeout(timer);
  }, [scanning, lastId, draft]);

  if (running || scanning) return "scan";
  if (phase === "asleep") return "sleep";
  return phase === "reacting" && reaction ? reaction : "idle";
}
