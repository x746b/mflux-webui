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

  // ---------- viewer zoom ----------

  // scale is image pixels to CSS pixels; null means fit to the stage.
  const zoom = { scale: null, drag: null, gestureStart: null };
  const ZOOM_STEP = 1.25;
  const ZOOM_MIN = 0.05;
  const ZOOM_MAX = 8;
  const FIT_HEIGHT = 0.88; // .viewer-stage max-height in vh

  function fitScale() {
    const img = $("viewer-image");
    if (!img.naturalWidth) return 1;
    return Math.min($("viewer-stage").clientWidth / img.naturalWidth, (window.innerHeight * FIT_HEIGHT) / img.naturalHeight);
  }

  // Where the picture itself is drawn; in fit mode object-fit letterboxes it inside the element.
  function pictureRect() {
    const img = $("viewer-image");
    const box = img.getBoundingClientRect();
    if (zoom.scale !== null || !img.naturalWidth) return box;
    const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
    const width = img.naturalWidth * scale;
    const height = img.naturalHeight * scale;
    return { left: box.left + (box.width - width) / 2, top: box.top + (box.height - height) / 2, width, height };
  }

  // Zoom keeping the picture point under (clientX, clientY) in place; the stage centre by default.
  function setZoom(scale, clientX, clientY) {
    const img = $("viewer-image");
    const stage = $("viewer-stage");
    if (scale === null || !img.naturalWidth) {
      zoom.scale = null;
      stage.classList.remove("zoomed");
      stage.style.height = "";
      img.style.width = "";
      img.style.height = "";
      renderZoom();
      return;
    }
    const bounds = stage.getBoundingClientRect();
    const x = clientX ?? bounds.left + stage.clientWidth / 2;
    const y = clientY ?? bounds.top + stage.clientHeight / 2;
    const before = pictureRect();
    const fx = Math.min(Math.max((x - before.left) / before.width, 0), 1);
    const fy = Math.min(Math.max((y - before.top) / before.height, 0), 1);
    // Keep the stage the size it had at fit, so the dialog does not jump while zooming.
    if (zoom.scale === null) stage.style.height = `${stage.clientHeight}px`;
    zoom.scale = Math.min(Math.max(scale, ZOOM_MIN), ZOOM_MAX);
    stage.classList.add("zoomed");
    img.style.width = `${Math.round(img.naturalWidth * zoom.scale)}px`;
    img.style.height = `${Math.round(img.naturalHeight * zoom.scale)}px`;
    const after = img.getBoundingClientRect();
    stage.scrollLeft += after.left + fx * after.width - x;
    stage.scrollTop += after.top + fy * after.height - y;
    renderZoom();
  }

  // Zooming out past fit snaps to fit; only an explicit 1:1 goes below it.
  function zoomTo(scale, clientX, clientY) {
    const fit = fitScale();
    const currentScale = zoom.scale ?? fit;
    setZoom(scale < fit && currentScale >= fit * 0.999 ? null : scale, clientX, clientY);
  }

  function zoomBy(factor, clientX, clientY) {
    zoomTo((zoom.scale ?? fitScale()) * factor, clientX, clientY);
  }

  function renderZoom() {
    const img = $("viewer-image");
    const stage = $("viewer-stage");
    const loaded = img.naturalWidth > 0;
    const percent = (scale) => `${Math.round(scale * 100)}%`;
    $("zoom-level").textContent = loaded ? percent(zoom.scale ?? fitScale()) : "";
    $("zoom-fit").disabled = !loaded || zoom.scale === null;
    $("zoom-actual").disabled = !loaded || zoom.scale === 1;
    $("zoom-in").disabled = !loaded || (zoom.scale ?? 0) >= ZOOM_MAX;
    $("zoom-out").disabled = !loaded || zoom.scale === null || zoom.scale <= ZOOM_MIN;
    const overflows = stage.scrollWidth > stage.clientWidth + 1 || stage.scrollHeight > stage.clientHeight + 1;
    stage.classList.toggle("pannable", zoom.scale !== null && overflows);
  }

  function setupZoom() {
    const stage = $("viewer-stage");
    $("viewer-image").addEventListener("load", () => setZoom(null));
    $("zoom-in").addEventListener("click", () => zoomBy(ZOOM_STEP));
    $("zoom-out").addEventListener("click", () => zoomBy(1 / ZOOM_STEP));
    $("zoom-fit").addEventListener("click", () => setZoom(null));
    $("zoom-actual").addEventListener("click", () => setZoom(1));
    // Pinch on a trackpad arrives as a ctrl+wheel event; Cmd/Ctrl+wheel zooms with a mouse. Plain wheel scrolls.
    stage.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      zoomBy(Math.exp(-Math.max(-60, Math.min(60, delta)) * 0.01), e.clientX, e.clientY);
    }, { passive: false });
    // Safari reports trackpad pinches as gesture events instead.
    stage.addEventListener("gesturestart", (e) => { e.preventDefault(); zoom.gestureStart = zoom.scale ?? fitScale(); });
    stage.addEventListener("gesturechange", (e) => {
      e.preventDefault();
      if (zoom.gestureStart !== null) zoomTo(zoom.gestureStart * e.scale, e.clientX, e.clientY);
    });
    stage.addEventListener("gestureend", (e) => { e.preventDefault(); zoom.gestureStart = null; });
    stage.addEventListener("dblclick", (e) => {
      if (zoom.scale !== null) return setZoom(null);
      const fit = fitScale();
      setZoom(fit < 1 ? 1 : Math.min(fit * 2, ZOOM_MAX), e.clientX, e.clientY);
    });
    // Drag to pan with the mouse; touch and trackpads scroll natively.
    stage.addEventListener("pointerdown", (e) => {
      if (e.pointerType !== "mouse" || e.button !== 0 || !stage.classList.contains("pannable")) return;
      e.preventDefault();
      zoom.drag = { x: e.clientX, y: e.clientY, left: stage.scrollLeft, top: stage.scrollTop };
      stage.setPointerCapture(e.pointerId);
      stage.classList.add("dragging");
    });
    stage.addEventListener("pointermove", (e) => {
      if (!zoom.drag) return;
      stage.scrollLeft = zoom.drag.left - (e.clientX - zoom.drag.x);
      stage.scrollTop = zoom.drag.top - (e.clientY - zoom.drag.y);
    });
    const endDrag = () => {
      zoom.drag = null;
      stage.classList.remove("dragging");
    };
    stage.addEventListener("pointerup", endDrag);
    stage.addEventListener("pointercancel", endDrag);
    // + / - / 0 / 1 while the viewer is open; modified keys stay with the browser (Cmd+= is page zoom).
    document.addEventListener("keydown", (e) => {
      if (!$("viewer").open || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.("input, textarea, select")) return;
      const actions = { "+": () => zoomBy(ZOOM_STEP), "=": () => zoomBy(ZOOM_STEP), "-": () => zoomBy(1 / ZOOM_STEP), _: () => zoomBy(1 / ZOOM_STEP), 0: () => setZoom(null), 1: () => setZoom(1) };
      const action = actions[e.key];
      if (action) {
        e.preventDefault();
        action();
      }
    });
    window.addEventListener("resize", () => { if ($("viewer").open) renderZoom(); });
    $("viewer").addEventListener("close", () => { endDrag(); setZoom(null); });
  }

  // ---------- viewer ----------

  async function open(item) {
    current = item;
    const src = `/api/images/${encodeURIComponent(item.name)}`;
    setZoom(null);
    $("viewer-image").src = src;
    $("viewer-open").href = src;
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
        for (const key of ["model", "base_model", "seed", "steps", "guidance", "width", "height", "quantize", "weights_repo", "scheduler", "lora_paths", "lora_scales", "image_path", "image_strength", "negative_prompt", "generation_time_seconds", "mflux_version"]) {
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

  setupZoom();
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
