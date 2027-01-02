"use strict";
/* Menu (the page is the part of the address after #), copy buttons, and always the light look. */
(() => {
  const root = document.documentElement, pages = ["chat", "score", "pilot", "leaderboard", "api", "mcp", "mascot"];
  const show = () => {
    const name = location.hash.slice(1), page = pages.includes(name) ? name : "chat";
    const changed = root.dataset.page && root.dataset.page !== page;
    root.dataset.page = page;
    document.querySelectorAll("#menu nav a").forEach(a =>
      a.dataset.page === page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
    document.querySelectorAll("[data-address]").forEach(e => { e.textContent = location.origin; });
    if (changed) scrollTo(0, 0);
  };
  show();
  addEventListener("hashchange", show);
  const light = () => document.querySelectorAll(".dark").forEach(e => e.classList.remove("dark"));
  const ready = () => {
    light();
    new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ["class"]});
    const wait = new MutationObserver(() => {  // Gradio draws the menu a moment after the page opens
      if (document.querySelector("#menu nav a") && document.querySelector("[data-address]")) { wait.disconnect(); light(); show(); }
    });
    wait.observe(document.body, {childList: true, subtree: true});
  };
  document.body ? ready() : addEventListener("DOMContentLoaded", ready);

  const write = text => navigator.clipboard ? navigator.clipboard.writeText(text) : new Promise((done, failed) => {
    const box = Object.assign(document.createElement("textarea"), {value: text});  // plain http on a private network
    document.body.append(box); box.select();
    document.execCommand("copy") ? done() : failed(); box.remove();
  });
  addEventListener("click", event => {
    const button = event.target.closest?.("[data-copy]");
    if (!button) return;
    const say = text => { button.dataset.said = text; setTimeout(() => delete button.dataset.said, 1800); };
    write(button.dataset.copy.replaceAll("$URL", location.origin)).then(() => say("Copied"), () => say("Couldn't copy"));
  });
})();
