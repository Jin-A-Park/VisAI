import { type Command, createSession } from "./session.ts";

// A message to ourselves queues behind commands that already arrived, without setTimeout's 4 ms floor.
const channel = new MessageChannel();
const waiting: (() => void)[] = [];
channel.port1.onmessage = () => waiting.shift()?.();

const handle = createSession(
  (report) => self.postMessage(report),
  (callback) => { waiting.push(callback); channel.port2.postMessage(null); },
);
self.onmessage = (event: MessageEvent<Command>) => handle(event.data);
