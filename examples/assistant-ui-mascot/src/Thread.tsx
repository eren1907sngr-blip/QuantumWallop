import { AuiIf, ComposerPrimitive, ErrorPrimitive, MessagePrimitive, ThreadPrimitive } from "@assistant-ui/react";
import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import remarkGfm from "remark-gfm";
import { Mascot } from "./mascot/Mascot";
import { useMascotState } from "./mascot/useMascotState";

const SUGGESTIONS = [
  ["Check a fraud", "example fraud"],
  ["Check a normal payment", "example normal"],
  ["Switch to Bitcoin", "use bitcoin"],
  ["Show the circuit", "circuit"],
] as const;

const Markdown = () => <MarkdownTextPrimitive remarkPlugins={[remarkGfm]} className="markdown" smooth={false} />;

function UserMessage() {
  return (
    <MessagePrimitive.Root className="message user">
      <MessagePrimitive.Parts />
    </MessagePrimitive.Root>
  );
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="message assistant">
      <MessagePrimitive.Parts components={{ Text: Markdown }} />
      <MessagePrimitive.Error>
        <ErrorPrimitive.Root className="error">
          <ErrorPrimitive.Message />
        </ErrorPrimitive.Root>
      </MessagePrimitive.Error>
    </MessagePrimitive.Root>
  );
}

export function Thread() {
  const mascot = useMascotState();
  return (
    <ThreadPrimitive.Root className="thread">
      <ThreadPrimitive.Viewport className="viewport">
        <AuiIf condition={(s) => s.thread.isEmpty}>
          <div className="welcome">
            <h1>Which transaction should I check?</h1>
            <p>Paste a transaction's numbers, or try a real one from the test data.</p>
          </div>
        </AuiIf>
        <ThreadPrimitive.Messages>
          {({ message }) => (message.role === "user" ? <UserMessage /> : <AssistantMessage />)}
        </ThreadPrimitive.Messages>
      </ThreadPrimitive.Viewport>

      <footer className="dock">
        <div className="perch">
          <Mascot state={mascot} />
          <div className="suggestions">
            {SUGGESTIONS.map(([label, prompt]) => (
              <ThreadPrimitive.Suggestion key={prompt} prompt={prompt} send>
                {label}
              </ThreadPrimitive.Suggestion>
            ))}
          </div>
        </div>
        <ComposerPrimitive.Root className="composer">
          <ComposerPrimitive.Input aria-label="Message" placeholder="Paste numbers, or type help" rows={1} autoFocus />
          <AuiIf condition={(s) => !s.thread.isRunning}>
            <ComposerPrimitive.Send>Send</ComposerPrimitive.Send>
          </AuiIf>
          <AuiIf condition={(s) => s.thread.isRunning}>
            <ComposerPrimitive.Cancel>Stop</ComposerPrimitive.Cancel>
          </AuiIf>
        </ComposerPrimitive.Root>
        <p className="disclaimer">Research demo, not financial advice.</p>
      </footer>
    </ThreadPrimitive.Root>
  );
}
