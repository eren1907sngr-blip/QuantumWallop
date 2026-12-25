import { AssistantRuntimeProvider, useLocalRuntime } from "@assistant-ui/react";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { quantumWallopAdapter } from "./quantumwallop";
import { Thread } from "./Thread";
import "./styles.css";

function App() {
  const runtime = useLocalRuntime(quantumWallopAdapter);
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
