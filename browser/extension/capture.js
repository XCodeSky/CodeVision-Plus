// Captures live only in the worker until the new extension tab claims them.
const pending = new Map();
const workspace = chrome.runtime.getURL("reader.html");

async function capture(tab, selectFirst) {
  const token = crypto.randomUUID();
  let shot;
  try {
    if (!tab?.active || typeof tab.id !== "number") throw new Error();
    const [visible] = await chrome.tabs.query({ active: true, windowId: tab.windowId });
    if (visible?.id !== tab.id) throw new Error();
    shot = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
    const [current] = await chrome.tabs.query({ active: true, windowId: tab.windowId });
    if (current?.id !== tab.id) throw new Error();
  } catch {
    shot = null;
  }
  // The fragment contains only a one-use nonce. No URL or page data goes to storage.
  const url = workspace + "#" + token;
  const target = chrome.tabs.create({ url, windowId: tab?.windowId });
  pending.set(token, { target, shot, selectFirst });
  setTimeout(() => pending.delete(token), 20000);
  try {
    await target;
  } catch {
    pending.delete(token);
    if (tab?.id) await chrome.action.setBadgeText({ tabId: tab.id, text: "!" });
  }
}

chrome.action.onClicked.addListener(tab => capture(tab, false));
chrome.commands.onCommand.addListener((name, tab) => {
  if (name === "select-region") capture(tab, true);
});
chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  const entry = msg?.kind === "take" && pending.get(msg.token);
  if (!entry || sender.id !== chrome.runtime.id || sender.url !== workspace + "#" + msg.token)
    return false;
  entry.target.then(tab => {
    if (sender.tab?.id !== tab.id || !pending.delete(msg.token)) return reply(null);
    reply({ shot: entry.shot, selectFirst: entry.selectFirst });
  }).catch(() => reply(null));
  return true;
});
