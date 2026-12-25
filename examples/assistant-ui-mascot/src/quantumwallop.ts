import type { ChatModelAdapter } from "@assistant-ui/react";

type ChatReply = { reply: string; risk: "high" | "elevated" | "low" | null; model: string };

/** Sends each message to QuantumWallop's /api/chat and keeps the risk level in the message metadata. */
export const quantumWallopAdapter: ChatModelAdapter = {
  async run({ messages, abortSignal }) {
    const message = (messages.at(-1)?.content ?? [])
      .map((part) => (part.type === "text" ? part.text : ""))
      .join("\n");
    // The server keeps no history, so the last answer says which model the chat is using.
    const model = messages.findLast((m) => typeof m.metadata.custom.model === "string")?.metadata.custom.model;

    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, model: model ?? "card" }),
      signal: abortSignal,
    });
    if (!response.ok) {
      throw new Error(`QuantumWallop did not answer (HTTP ${response.status}). Try again in a minute.`);
    }
    const data = (await response.json()) as ChatReply;
    return {
      content: [{ type: "text", text: data.reply }],
      metadata: { custom: { risk: data.risk, model: data.model } },
    };
  },
};
