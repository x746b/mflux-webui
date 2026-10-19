"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const { el } = MF;
  const PAGE = 60;
  let offset = 0;
  let current = null;
  // Loaded cards in display order, so shift-click can select a range.
  let cards = [];
  const selection = { active: false, names: new Set(), anchor: null, deleting: false };

  async function load(reset = false) {
    if (reset) {
      offset = 0;
      cards = [];
      $("gallery-grid").replaceChildren();
    }
    const data = await MF.api(`/api/gallery?offset=${offset}&limit=${PAGE}`);
    offset += data.items.length;
    $("gallery-count").textContent = `${data.total} image${data.total === 1 ? "" : "s"}`;
    $("gallery-more").hidden = offset >= data.total;
    for (const item of data.items) $("gallery-grid").append(card(item));
    if (!data.total) $("gallery-grid").replaceChildren(el("p", { class: "muted", text: "Nothing here yet. Generated images appear in this gallery." }));
    // Images deleted elsewhere drop out of the selection on reload.
    const loaded = new Set(cards.map((c) => c.item.name));
    selection.names.forEach((name) => { if (!loaded.has(name)) selection.names.delete(name); });
    renderSelection();
  }

  function card(item) {
    const node = el("button", { class: "gallery-card", type: "button", title: item.prompt || item.name, "aria-pressed": "false", onclick: (e) => (selection.active ? toggle(item, e.shiftKey) : open(item)) },
      el("img", { src: `/api/images/${encodeURIComponent(item.name)}`, alt: item.prompt || item.name, loading: "lazy" }),
      el("span", { class: "select-mark", "aria-hidden": "true" }),
      el("span", { class: "caption", text: item.prompt || item.name }),
    );
    if (item.source && item.source !== "web") node.append(el("span", { class: "source-badge", text: sourceLabel(item.source) }));
    cards.push({ item, node });
    return node;
  }

  // Images queued by scripted clients carry their source; "mcp" means an AI agent made it.
  function sourceLabel(source) {
    return source === "mcp" ? "Agent" : source;
  }

  // ---------- selection ----------

  function setSelecting(active) {
    selection.active = active;
    selection.names.clear();
    selection.anchor = null;
    renderSelection();
  }

  function toggle(item, range) {
    const index = cards.findIndex((c) => c.item === item);
    if (range && selection.anchor !== null) {
      const [from, to] = [Math.min(selection.anchor, index), Math.max(selection.anchor, index)];
      cards.slice(from, to + 1).forEach((c) => selection.names.add(c.item.name));
    } else if (selection.names.has(item.name)) {
      selection.names.delete(item.name);
    } else {
      selection.names.add(item.name);
    }
    selection.anchor = index;
    renderSelection();
  }

  function renderSelection() {
    const count = selection.names.size;
    const allSelected = cards.length > 0 && count === cards.length;
    $("gallery-grid").classList.toggle("selecting", selection.active);
    $("selection-tools").hidden = !selection.active;
    $("select-toggle").textContent = selection.active ? "Done" : "Select";
    $("select-toggle").setAttribute("aria-pressed", String(selection.active));
    $("selection-count").textContent = `${count} selected`;
    $("select-all").textContent = allSelected ? "Select none" : "Select all";
    $("delete-selected").disabled = !count || selection.deleting;
    for (const { item, node } of cards) {
      const selected = selection.names.has(item.name);
      node.classList.toggle("selected", selected);
      node.setAttribute("aria-pressed", String(selected));
      node.querySelector(".select-mark").textContent = selected ? "✓" : "";
    }
  }

  function selectAll() {
    if (selection.names.size === cards.length) selection.names.clear();
    else cards.forEach((c) => selection.names.add(c.item.name));
    renderSelection();
  }

  async function deleteSelected() {
    const names = [...selection.names];
    if (!names.length || selection.deleting) return;
    if (!window.confirm(`Delete ${names.length} image${names.length === 1 ? "" : "s"}? This removes the images and their metadata.`)) return;
    selection.deleting = true;
    renderSelection();
    let failed = 0;
    for (const name of names) {
      $("selection-count").textContent = `Deleting ${names.indexOf(name) + 1}/${names.length}…`;
      try {
        await MF.api(`/api/images/${encodeURIComponent(name)}`, { method: "DELETE" });
      } catch {
        failed += 1;
      }
    }
    selection.deleting = false;
    selection.names.clear();
    selection.anchor = null;
    MF.toast(failed ? `Deleted ${names.length - failed}; ${failed} could not be deleted` : `Deleted ${names.length} image${names.length === 1 ? "" : "s"}`);
    await load(true);
  }

  // ---------- viewer ----------

  async function open(item) {
    current = item;
    const src = `/api/images/${encodeURIComponent(item.name)}`;
    $("viewer-image").src = src;
    $("viewer-download").href = src;
    $("viewer-download").setAttribute("download", item.name);
    $("viewer-prompt").textContent = item.prompt || "";
    $("viewer-reuse").hidden = !item.reloadable;
    $("viewer-meta").replaceChildren();
    $("viewer").showModal();
    try {
      const { metadata, web } = await MF.api(`/api/images/${encodeURIComponent(item.name)}/metadata`);
      current.web = web;
      const rows = [["File", item.name], ["Command", web?.command]];
      if (item.source && item.source !== "web") rows.push(["Source", sourceLabel(item.source)]);
      if (metadata) {
        for (const key of ["model", "base_model", "seed", "steps", "guidance", "width", "height", "quantize", "scheduler", "lora_paths", "lora_scales", "image_path", "image_strength", "negative_prompt", "generation_time_seconds", "mflux_version"]) {
          const value = metadata[key];
          if (value !== undefined && value !== null && value !== "" && !(Array.isArray(value) && !value.length)) rows.push([key.replace(/_/g, " "), Array.isArray(value) ? value.join(", ") : String(value)]);
        }
      }
      $("viewer-meta").replaceChildren(...rows.filter(([, v]) => v).flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
    } catch (exc) {
      MF.toast(exc.message);
    }
  }

  function reuse() {
    if (!current?.web?.payload) return;
    const payload = { ...current.web.payload, seeds: [String(current.web.seed)], image: null };
    try { localStorage.setItem("mflux-web:reuse", JSON.stringify(payload)); } catch { /* ignore */ }
    window.location.href = "/";
  }

  async function remove() {
    if (!current || !window.confirm(`Delete ${current.name}? This removes the image and its metadata.`)) return;
    await MF.api(`/api/images/${encodeURIComponent(current.name)}`, { method: "DELETE" });
    $("viewer").close();
    load(true);
  }

  $("gallery-more").addEventListener("click", () => load());
  $("viewer-reuse").addEventListener("click", reuse);
  $("viewer-delete").addEventListener("click", remove);
  $("viewer-close").addEventListener("click", () => $("viewer").close());
  $("viewer").addEventListener("click", (e) => { if (e.target === $("viewer")) $("viewer").close(); });
  $("select-toggle").addEventListener("click", () => setSelecting(!selection.active));
  $("select-all").addEventListener("click", selectAll);
  $("delete-selected").addEventListener("click", deleteSelected);
  // Esc closes the viewer natively; outside it, Esc leaves selection mode.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && selection.active && !$("viewer").open && !selection.deleting) setSelecting(false);
  });
  MF.ready.then(() => load(true)).catch((exc) => MF.toast(exc.message));
})();
