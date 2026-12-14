/* global window, document */

async function _putJson(url, payload) {
  const r = await fetch(url, {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(((typeof d === "string") ? d : JSON.stringify(d || data)) || `PUT ${url} failed`);
  }
  return data;
}

const api = {
  async getConfig() {
    return fetch("/api/config").then(r => r.json());
  },
  async loadVideo(videoName, loadExistingExports=false, batch=null) {
    return fetch("/api/video/load", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({video_name: videoName, load_existing_exports: !!loadExistingExports, batch: batch || null}),
    }).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to load video");
      return r.json();
    });
  },
  // MDQ-4b: videos inside one handoff_<session> batch, or the flat list (same
  // as config.videos) when batch is falsy — used when the batch selector
  // changes without a full page reload.
  async listVideos(batch=null) {
    const q = batch ? `?batch=${encodeURIComponent(batch)}` : "";
    return fetch(`/api/video/list${q}`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to list videos");
      return (await r.json()).videos || [];
    });
  },
  async getVideoInfo(videoName) {
    return fetch(`/api/video/info?video_name=${encodeURIComponent(videoName)}`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to get video info");
      return r.json();
    });
  },
  async getVideoHints(videoName, batch=null) {
    const b = batch ? `&batch=${encodeURIComponent(batch)}` : "";
    return fetch(`/api/video/hints?video_name=${encodeURIComponent(videoName)}${b}`).then(r => r.ok ? r.json() : {hints: null});
  },
  async getVideoCaseInfo(videoName, batch=null) {
    const b = batch ? `&batch=${encodeURIComponent(batch)}` : "";
    return fetch(`/api/video/case_info?video_name=${encodeURIComponent(videoName)}${b}`).then(r => r.ok ? r.json() : {instruction: null});
  },
  async getBgConfig() {
    return fetch(`/api/background_labeler/config`).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to load bg config");
      return data;
    });
  },
  async bgStart(payload) {
    return fetch(`/api/background_labeler/start`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to start bg session");
      return data;
    });
  },
  async bgGetImage() {
    // Add a cache buster; some browsers otherwise keep showing the first image.
    const r = await fetch(`/api/background_labeler/image?ts=${Date.now()}`);
    if (!r.ok) throw new Error((await r.json()).detail || "Failed to get bg image");
    const blob = await r.blob();
    const idx = parseInt(r.headers.get("X-Index") || "0", 10);
    const name = r.headers.get("X-Name") || "";
    const decision = r.headers.get("X-Decision") || "skip";
    return {blob, idx, name, decision};
  },
  async bgSetIndex(index) {
    return fetch(`/api/background_labeler/set_index?index=${encodeURIComponent(index)}`, {method: "POST"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to set index");
      return data;
    });
  },
  async bgDecide(action) {
    return fetch(`/api/background_labeler/decide`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action}),
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to decide");
      return data;
    });
  },
  async bgStatus() {
    return fetch(`/api/background_labeler/status`).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to get bg status");
      return data;
    });
  },
  async bgFinish() {
    return fetch(`/api/background_labeler/finish`, {method: "POST"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((data.detail && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))) || "Failed to finish");
      return data;
    });
  },
  async listDatasets() {
    return fetch(`/api/datasets`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to list datasets");
      return r.json();
    });
  },
  async loadDataset(datasetName, model) {
    return fetch(`/api/datasets/load`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({dataset_name: datasetName, model})
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to load dataset");
      }
      return data;
    });
  },
  async getDatasetImage(index) {
    const r = await fetch(`/api/datasets/image?index=${index}`);
    if (!r.ok) throw new Error((await r.json()).detail || "Dataset image fetch failed");
    const blob = await r.blob();
    const imageIdx = parseInt(r.headers.get("X-Image-Index") || String(index), 10);
    const imageName = r.headers.get("X-Image-Name") || "";
    return {blob, imageIdx, imageName};
  },
  async getDatasetAnnotations(index) {
    return fetch(`/api/datasets/annotations?index=${index}`).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to get dataset annotations");
      }
      return data;
    });
  },
  async getDatasetStatus() {
    return fetch(`/api/datasets/status`).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to get dataset status");
      }
      return data;
    });
  },
  async addDatasetAnnotation(payload) {
    return fetch(`/api/datasets/annotations`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to add dataset annotation");
      }
      return data;
    });
  },
  async updateDatasetAnnotation(annId, payload) {
    return _putJson(`/api/datasets/annotations/${encodeURIComponent(annId)}`, payload);
  },
  async updateAnnotation(annId, payload) {
    return _putJson(`/api/annotations/${encodeURIComponent(annId)}`, payload);
  },
  async confirmDatasetProposal(annId) {   // MDQ-17c
    return fetch(`/api/datasets/annotations/${encodeURIComponent(annId)}/confirm`, {method: "POST"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((typeof data.detail === "string" && data.detail) || "Failed to confirm proposal");
      return data;
    });
  },
  async nextPendingImage(index, direction) {   // MDQ-17c
    return fetch(`/api/datasets/next_pending?index=${index}&direction=${direction}`).then(r => r.json());
  },
  async deleteDatasetAnnotation(annId) {
    return fetch(`/api/datasets/annotations/${encodeURIComponent(annId)}`, {method: "DELETE"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to delete dataset annotation");
      }
      return data;
    });
  },
  async saveDataset(strategy) {
    return fetch(`/api/datasets/save`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({strategy})
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to save dataset");
      }
      return data;
    });
  },
  async markDatasetBackground(imageIdx) {
    return fetch(`/api/datasets/background`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image_idx: imageIdx})
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to mark dataset background");
      }
      return data;
    });
  },
  async unmarkDatasetBackground(imageIdx) {
    return fetch(`/api/datasets/background?image_idx=${encodeURIComponent(imageIdx)}`, {method: "DELETE"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to unmark dataset background");
      }
      return data;
    });
  },
  async getClasses(modelName) {
    return fetch(`/api/model/${encodeURIComponent(modelName)}/classes`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to load classes");
      return r.json();
    });
  },
  async getPickerClasses(modelName) {
    return fetch(`/api/model/${encodeURIComponent(modelName)}/picker-classes`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to load classes");
      return r.json();
    });
  },
  async getFrame(index) {
    const r = await fetch(`/api/frame?index=${index}`);
    if (!r.ok) throw new Error((await r.json()).detail || "Frame fetch failed");
    const blob = await r.blob();
    const realIdx = parseInt(r.headers.get("X-Frame-Index") || String(index), 10);
    const endReached = (r.headers.get("X-End-Reached") === "1");
    const requestedIdx = parseInt(r.headers.get("X-Requested-Index") || String(index), 10);
    return {blob, frameIdx: realIdx, endReached, requestedIdx};
  },
  async getNextFrame(step) {
    const r = await fetch(`/api/frame/next?step=${step}`);
    if (!r.ok) throw new Error((await r.json()).detail || "Next frame fetch failed");
    const blob = await r.blob();
    const frameIdx = parseInt(r.headers.get("X-Frame-Index") || "0", 10);
    const endReached = (r.headers.get("X-End-Reached") === "1");
    return {blob, frameIdx, endReached};
  },
  async getFrameAnnotations(frameIdx) {
    return fetch(`/api/annotations?frame=${frameIdx}`).then(r => r.json());
  },
  async getAllAnnotations() {
    return fetch(`/api/annotations`).then(r => r.json());
  },
  async addAnnotation(payload) {
    return fetch(`/api/annotations`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    }).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to add annotation");
      return r.json();
    });
  },
  async deleteAnnotation(annId) {
    return fetch(`/api/annotations/${encodeURIComponent(annId)}`, {method: "DELETE"}).then(r => r.json());
  },
  async markBackground(frameIdx, model) {
    return fetch(`/api/background`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({frame_idx: frameIdx, model})
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to mark background");
      }
      return data;
    });
  },
  async unmarkBackground(frameIdx, model) {
    return fetch(`/api/background?frame_idx=${encodeURIComponent(frameIdx)}&model=${encodeURIComponent(model)}`, {method: "DELETE"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        const msg = (typeof d === "string") ? d : JSON.stringify(d || data);
        throw new Error(msg || "Failed to unmark background");
      }
      return data;
    });
  },
  async exportAll() {
    return fetch(`/api/export`, {method: "POST"}).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        if (d && typeof d === "object" && d.error) {
          const err = new Error(d.error);
          err.code = d.error;
          err.options = d.options || [];
          err.video_name = d.video_name;
          err.provided = d.provided;
          throw err;
        }
        throw new Error(d || "Export failed");
      }
      return data;
    });
  },
  async getTestMode() {
    return fetch("/api/datasets/test_mode").then(r => r.json());
  },
  async setTestMode(testMode) {
    return fetch("/api/datasets/test_mode", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({test_mode: testMode}),
    }).then(r => r.json());
  },
  async getImageTags(imageIdx) {
    return fetch(`/api/datasets/tags?image_idx=${encodeURIComponent(imageIdx)}`).then(r => r.json());
  },
  async setImageTags(imageIdx, tags) {
    return fetch("/api/datasets/tags", {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image_idx: imageIdx, tags}),
    }).then(r => r.json());
  },
  async getFrameTags(frameIdx) {
    return fetch(`/api/frame/tags?frame_idx=${frameIdx}`).then(r => r.json());
  },
  async setFrameTags(frameIdx, frameTags, bboxTags, bboxVariations) {
    return fetch("/api/frame/tags", {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({frame_idx: frameIdx, frame_tags: frameTags, bbox_tags: bboxTags, bbox_variations: bboxVariations || {}}),
    }).then(r => r.json());
  },
  async getDatasetTags(imageIdx) {
    return fetch(`/api/datasets/tags?image_idx=${imageIdx}`).then(r => r.json());
  },
  async setDatasetTags(imageIdx, frameTags, bboxTags, bboxVariations) {
    return fetch("/api/datasets/tags", {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image_idx: imageIdx, frame_tags: frameTags, bbox_tags: bboxTags, bbox_variations: bboxVariations || {}}),
    }).then(r => r.json());
  },
  async getClassVariations() {
    return fetch("/api/class_variations").then(r => r.json());
  },
  async exportAllWithBarCounter(barCounter) {
    return fetch(`/api/export`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({bar_counter: barCounter})
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = data.detail;
        if (d && typeof d === "object" && d.error) {
          const err = new Error(d.error);
          err.code = d.error;
          err.options = d.options || [];
          err.video_name = d.video_name;
          err.provided = d.provided;
          throw err;
        }
        throw new Error(d || "Export failed");
      }
      return data;
    });
  },
  async rawListModels() {
    return fetch(`/api/raw/models`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to list raw models");
      return r.json();
    });
  },
  async rawListClasses(model) {
    return fetch(`/api/raw/classes?model=${encodeURIComponent(model)}`).then(async r => {
      if (!r.ok) throw new Error((await r.json()).detail || "Failed to list raw classes");
      return r.json();
    });
  },
  async rawLoad(model, className, camera) {
    return fetch(`/api/raw/load`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model, class_name: className, camera: camera || "ALL"}),
    }).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || "Failed to load raw dataset");
      return data;
    });
  },
  async getRawImage(index) {
    const r = await fetch(`/api/raw/image?index=${index}`);
    if (!r.ok) throw new Error((await r.json()).detail || "Raw image fetch failed");
    const blob = await r.blob();
    const imageIdx = parseInt(r.headers.get("X-Image-Index") || String(index), 10);
    const imageName = r.headers.get("X-Image-Name") || "";
    return {blob, imageIdx, imageName};
  },
  async getRawAnnotations(index) {
    return fetch(`/api/raw/annotations?index=${index}`).then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || "Failed to get raw annotations");
      return data;
    });
  },
  // MDQ-3 flags: write a sidecar entry only, never touch the image/label.
  async _flagFetch(url, method, body) {
    const r = await fetch(url, {
      method,
      headers: body ? {"Content-Type": "application/json"} : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `Flag request failed (${r.status})`);
    return data;
  },
  async rawAction(imageKey, pool, action, comment) {     // MDQ-16b: D / R / flag / undo (action null)
    return this._flagFetch("/api/raw/action", "POST", {image_key: imageKey, pool, action, comment});
  },
  async frameFlagGet(model, frameIdx) {
    return this._flagFetch(`/api/frame/flag?model=${encodeURIComponent(model)}&frame_idx=${frameIdx}`, "GET");
  },
  async frameFlagSet(model, frameIdx, category, comment) {
    return this._flagFetch("/api/frame/flag", "POST", {model, frame_idx: frameIdx, category, comment});
  },
  async frameFlagRemove(model, frameIdx) {
    return this._flagFetch(`/api/frame/flag?model=${encodeURIComponent(model)}&frame_idx=${frameIdx}`, "DELETE");
  }
};

function buildSpeedMap() {
  return {
    1: {step: 1,  delay: 50, label: "x1"},
    2: {step: 2,  delay: 40, label: "x2"},
    3: {step: 4,  delay: 30, label: "x4"},
    4: {step: 8,  delay: 22, label: "x8"},
    5: {step: 16, delay: 18, label: "x16"},
    6: {step: 32, delay: 14, label: "x32"},
  };
}
let speedMap = buildSpeedMap();

const state = {
  config: null,
  videoLoaded: false,
  videoName: null,
  currentBatch: null,   // MDQ-4b: handoff_<session_id> the selected/loaded video lives in, or "" for flat
  totalFrames: 0,
  fps: 0,
  imgW: 0,
  imgH: 0,
  frameIdx: 0,

  // rendering
  canvas: null,
  ctx: null,
  img: new Image(),
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  zoom: null,           // Z: {cx, cy, factor, imgW, imgH} — image-px center + magnification over the fit; null = whole frame
  mouseClient: null,    // last mouse position over the canvas (client px), where Z zooms in

  // annotations
  frameAnnotations: [],
  allAnnotations: [],

  // playback
  playing: false,
  playTimer: null,
  speed: 4,
  dirty: false, // changes since last Export
  navSeq: 0, // increments to invalidate in-flight frame renders (fixes End/Play fighting)
  playCursor: 0,

  // mode
  mode: "video", // "video" | "dataset"

  // dataset fixer
  datasetLoaded: false,
  rawLoaded: false,
  datasetName: null,
  datasetModel: null,
  datasetImageCount: 0,
  datasetImageIdx: 0,
  datasetImageName: "",

  testMode: false,
  imageTags: [],
  videoFrameTags: {},  // {frame_idx: {frame_tags: [], bbox_tags: {ann_id: []}, bbox_variations: {ann_id: "LABEL"}}}
  classVariations: {},  // {model: {class: [variation_labels]}} — loaded from server on init

  // labeling hints (UV/MPI sidecar)
  hintData: null,   // parsed _hints.json for current video (UV ghost bbox)
  caseInfo: null,   // parsed _info.json or _hints.json for current video (instruction banner)

  // background labeler
  bgLoaded: false,
  bgDataset: null,
  bgModel: null,
  bgTotal: 0,
  bgIdx: 0,
  bgSelected: 0,
  bgSkipped: 0,
  bgOutRoot: "",

  // drawing
  dragging: false,
  dragStart: null,
  dragRect: null,

  // modal
  modalOpen: false,
  modalRect: null,
  modalModel: null,
  modalClasses: [],
  modalSelectedClass: null,
  modalEditAnn: null,    // set = the class modal changes this box's class instead of adding a new box

  // box focus: hover/click a row in "Current … boxes" (or click a box on the canvas) highlights that box
  hoverAnnId: null,
  canvasHoverAnnId: null,   // box whose top-right corner zone the mouse is in → its X (delete) button is drawn
  selectedAnnId: null,

  // flag panel (MDQ-3)
  flagPanelOpen: false,
  flagTarget: null,      // {kind: "raw"|"frame", pool, imageKey?, frameIdx?, label}
  flagMode: "flag",      // flag panel: "flag" (X) | "relabel" (R, RAW only)
  rawStatus: null,       // /api/raw/annotations raw_status of the current RAW image (badge + lock)
  flagExisting: null,
  lastFlagPool: null,
  rawImageKey: null,     // "<class>/<filename>" of the RAW image on screen
  relabelNote: null,     // relabel-batch note of the current Dataset Fixer image (MDQ-15c-2)
  datasetRelabel: false, // Dataset Fixer holds a relabel batch: Delete = archive on apply, no _fixed save
  rawFlag: null,         // existing flag entry of that image, if any
};

function $(id) { return document.getElementById(id); }

function setStatus(text) {
  $("status").textContent = text;
}

function resetWorkspaceUI(message) {
  stopPlayback();
  // close modal if open
  if (state.modalOpen) {
    try { closeModal(); } catch (_e) {}
  }

  state.videoLoaded = false;
  state.videoName = null;
  state.totalFrames = 0;
  state.fps = 0;
  state.imgW = 0;
  state.imgH = 0;
  state.frameIdx = 0;
  state.playCursor = 0;
  state.dirty = false;

  state.datasetLoaded = false;
  state.rawLoaded = false;
  state.datasetRelabel = false;
  updateSaveButtons();
  state.datasetName = null;
  state.datasetModel = null;
  state.datasetImageCount = 0;
  state.datasetImageIdx = 0;
  state.datasetImageName = "";

  state.bgLoaded = false;
  state.bgDataset = null;
  state.bgModel = null;
  state.bgTotal = 0;
  state.bgIdx = 0;
  state.bgSelected = 0;
  state.bgSkipped = 0;
  state.bgOutRoot = "";

  state.dragging = false;
  state.dragStart = null;
  state.dragRect = null;
  setZoom(null);

  state.frameAnnotations = [];
  state.allAnnotations = [];
  state.navSeq++;

  $("currentList").innerHTML = "";
  $("globalList").innerHTML = "";

  try {
    // Clear any previously displayed image (prevents "ghost frame" staying visible)
    state.img.src = "";
  } catch (_e) {}

  if (state.ctx && state.canvas) {
    state.ctx.clearRect(0, 0, state.canvas.width, state.canvas.height);
  }

  state.hintData = null;
  state.caseInfo = null;
  renderCaseInfoBanner();
  state.rawImageKey = null;
  state.rawFlag = null;
  state.rawStatus = null;
  state.relabelNote = null;
  closeFlagPanel();
  updateFlagBadge();

  if (message) setStatus(message);
}

// KATALOG-1 ticket 18: a clip sent from the Catalog comes with its model and class already chosen.
function applyCatalogPreselect(hint) {
  state.preselectClass = null;
  const pre = hint && hint.catalog && hint.preselect;
  if (!pre) return;
  for (const id of ["modelSelect", "modalModelSelect"]) {
    const sel = $(id);
    if (!sel) continue;
    const opt = Array.from(sel.options).find(o => o.value.toLowerCase() === String(pre.model).toLowerCase());
    if (opt) sel.value = opt.value;
  }
  state.preselectClass = pre.class || null;
}

function renderCaseInfoBanner() {
  const banner = document.getElementById("caseInfoBanner");
  if (!banner) return;
  const info = state.caseInfo || state.hintData;
  if (!info || !info.instruction) {
    banner.style.display = "none";
    return;
  }
  const isUV  = (info.case_type === "UV");
  const isCatalog = (info.case_type === "KATALOG");
  const color = isUV ? "#f97316" : (isCatalog ? "#22c55e" : "#3b82f6");
  const bg    = isUV ? "rgba(249,115,22,0.12)" : (isCatalog ? "rgba(34,197,94,0.12)" : "rgba(59,130,246,0.12)");
  const badge = isUV ? "UV hallucination" : (isCatalog ? "Novi artikal" : "MPI missing");
  const cls   = info.detected_class || info.target_class || "";
  banner.style.display = "block";
  banner.style.cssText = `display:block; padding:6px 12px; background:${bg}; border-left:3px solid ${color}; font-size:12px; color:#e2e8f0; line-height:1.5;`;
  const collapsed = !!state.bannerCollapsed;
  const plain = String(info.instruction).replace(/<[^>]*>/g, "");
  const shown = collapsed ? (plain.length > 110 ? plain.slice(0, 110) + "…" : plain) : info.instruction;
  banner.innerHTML =
    `<button id="bannerToggle" class="btn" style="float:right;margin-left:10px;padding:1px 8px;font-size:11px;">${collapsed ? "▸ Prikaži uputstvo" : "▾ Sakrij uputstvo"}</button>` +
    `<span style="background:${color};color:#fff;border-radius:3px;padding:1px 6px;font-weight:700;margin-right:8px;">${badge}</span>` +
    (cls ? `<strong>${cls}</strong> — ` : "") +
    shown;
  const tg = document.getElementById("bannerToggle");
  if (tg) tg.onclick = () => { state.bannerCollapsed = !state.bannerCollapsed; renderCaseInfoBanner(); };
}

function setMode(mode) {
  setPeek(false);
  state.mode = mode;
  const isVideo    = (mode === "video");
  const isDataset  = (mode === "dataset");
  const isBg       = (mode === "bg");
  const isAnalyzer = (mode === "analyzer");

  $("tabVideo").classList.toggle("tabActive", isVideo);
  $("tabDataset").classList.toggle("tabActive", isDataset);
  $("tabBg").classList.toggle("tabActive", isBg);
  $("tabAnalyzer").classList.toggle("tabActive", isAnalyzer);

  // Modestrip
  $("videoControls").classList.toggle("hidden", !isVideo);
  $("datasetControls").classList.toggle("hidden", !isDataset);
  $("bgControls").classList.toggle("hidden", !isBg);
  $("analyzerControls").classList.toggle("hidden", !isAnalyzer);

  // Main area: hide normal viewer+sidebar for analyzer, show analyzer panel
  const mainEl = document.querySelector(".main");
  if (mainEl) mainEl.style.display = isAnalyzer ? "none" : "";
  $("analyzerPanel").classList.toggle("hidden", !isAnalyzer);
  if (isAnalyzer && typeof window.__setAnalyzerSubMode === "function") {
    window.__setAnalyzerSubMode(analyzerState ? analyzerState.subMode : "inspector");
  }

  $("startBtn").closest(".transport").classList.toggle("hidden", !isVideo);

  if (isVideo) {
    $("currentTitle").textContent = "Current frame boxes";
    $("globalTitle").textContent = "All annotations (click to jump)";
  } else if (isDataset) {
    $("currentTitle").textContent = "Current image boxes";
    $("globalTitle").textContent = "All annotations";
  } else {
    $("currentTitle").textContent = "Background Labeler";
    $("globalTitle").textContent = "All annotations";
  }
  $("globalList").classList.toggle("hidden", !isVideo);
  if (!isVideo) {
    $("globalList").innerHTML = "";
  }
}

function detectModelsFromDatasetName(datasetName) {
  const ds = normalizeText(datasetName);
  const models = (state.config?.models || []).map(m => m.name).filter(Boolean);
  const matches = [];
  for (const m of models) {
    const nm = normalizeText(m);
    if (!nm) continue;
    if (ds.includes(nm)) matches.push(m);
  }
  return matches;
}

function normalizeText(s) {
  return String(s || "").toLowerCase().replaceAll(" ", "").replaceAll("-", "").replaceAll("_", "");
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function canvasSizeToDisplaySize(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, Math.floor(rect.width * dpr));
  const h = Math.max(100, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    return true;
  }
  return false;
}

function computeScaleAndOffset() {
  const cW = state.canvas.width;
  const cH = state.canvas.height;
  const z = state.zoom;
  if (z && (z.imgW !== state.imgW || z.imgH !== state.imgH)) setZoom(null);   // different frame size: zoom no longer applies
  const fit = Math.min(cW / state.imgW, cH / state.imgH);
  const scale = state.zoom ? fit * state.zoom.factor : fit;
  const newW = Math.floor(state.imgW * scale);
  const newH = Math.floor(state.imgH * scale);
  state.scale = scale;
  // Whole frame: centered (letterbox). Zoomed: the zoom center in the middle of the canvas, clamped so the
  // image always covers the canvas on an axis where it is larger than it (no empty band at the edges).
  const place = (cSize, size, center) => {
    if (!state.zoom || size <= cSize) return Math.floor((cSize - size) / 2);
    return Math.floor(clamp(cSize / 2 - center * scale, cSize - size, 0));
  };
  state.offsetX = place(cW, newW, state.zoom ? state.zoom.cx : 0);
  state.offsetY = place(cH, newH, state.zoom ? state.zoom.cy : 0);
}

// ---------------- Zoom (Z) ----------------
// Magnifies the shared canvas only: everything else (class popup, sidebar lists, transport) is untouched, and
// boxes are still stored in full-image pixels because every draw/mouse path goes through state.scale/offset
// (computeScaleAndOffset, canvasToImage, imageToCanvas). Z = zoom in at the mouse / back to the whole frame;
// mouse wheel while zoomed = more/less magnification around the mouse. Kept across frames of the same video.
const ZOOM_DEFAULT = 3, ZOOM_MIN = 1.5, ZOOM_MAX = 8;

function canvasImageReady() {
  if (!state.imgW || !state.imgH) return false;
  if (state.mode === "video") return state.videoLoaded;
  if (state.mode === "dataset") return state.datasetLoaded || state.rawLoaded;
  return state.bgLoaded;
}

// Image point under the mouse (unclamped), or the image center when the mouse isn't over the canvas.
function zoomAnchor() {
  const m = state.mouseClient;
  if (!m) return {x: state.imgW / 2, y: state.imgH / 2};
  const dpr = window.devicePixelRatio || 1;
  const rect = state.canvas.getBoundingClientRect();
  return {x: ((m.x - rect.left) * dpr - state.offsetX) / (state.scale || 1),
          y: ((m.y - rect.top) * dpr - state.offsetY) / (state.scale || 1)};
}

function setZoom(z) {
  state.zoom = z;
  const b = document.getElementById("zoomBadge");
  if (!b) return;
  b.textContent = z ? `ZOOM ${Math.round(z.factor * 10) / 10}× — Z = whole frame · wheel = more/less` : "";
  b.classList.toggle("hidden", !z);
}

// Zoom to `factor` keeping the image point under the mouse where it is (image center if the mouse is elsewhere).
function zoomTo(factor) {
  const a = zoomAnchor();
  const dpr = window.devicePixelRatio || 1;
  const cW = state.canvas.width, cH = state.canvas.height;
  const scale = Math.min(cW / state.imgW, cH / state.imgH) * factor;
  let mx = cW / 2, my = cH / 2;
  if (state.mouseClient) {
    const rect = state.canvas.getBoundingClientRect();
    mx = (state.mouseClient.x - rect.left) * dpr;
    my = (state.mouseClient.y - rect.top) * dpr;
  }
  // computeScaleAndOffset puts (cx, cy) at the canvas center: offset = c/2 - cx*scale, and we want a*scale + offset = m
  setZoom({factor, imgW: state.imgW, imgH: state.imgH,
           cx: clamp(a.x + (cW / 2 - mx) / scale, 0, state.imgW),
           cy: clamp(a.y + (cH / 2 - my) / scale, 0, state.imgH)});
  draw();
}

function toggleZoom() {
  if (state.zoom) { setZoom(null); draw(); return; }
  if (canvasImageReady()) zoomTo(ZOOM_DEFAULT);
}

// Wheel while zoomed: more/less magnification around the mouse.
function wheelZoom(evt) {
  if (!state.zoom || !canvasImageReady()) return;
  evt.preventDefault();
  const factor = clamp(state.zoom.factor * (evt.deltaY < 0 ? 1.25 : 0.8), ZOOM_MIN, ZOOM_MAX);
  if (factor !== state.zoom.factor) zoomTo(factor);
}

function canvasToImage(cx, cy) {
  const dpr = window.devicePixelRatio || 1;
  const rect = state.canvas.getBoundingClientRect();
  const x = (cx - rect.left) * dpr;
  const y = (cy - rect.top) * dpr;
  const ix = Math.floor((x - state.offsetX) / (state.scale || 1));
  const iy = Math.floor((y - state.offsetY) / (state.scale || 1));
  return {x: clamp(ix, 0, state.imgW - 1), y: clamp(iy, 0, state.imgH - 1)};
}

function imageToCanvas(ix, iy) {
  const x = Math.floor(ix * (state.scale || 1) + state.offsetX);
  const y = Math.floor(iy * (state.scale || 1) + state.offsetY);
  return {x, y};
}

// draw() = the shared canvas renderer (drawCanvas) + the separate crop-zone layer (syncFixerZone).
function draw() {
  drawCanvas();
  syncFixerZone();
}

function drawCanvas() {
  if (state.mode === "video") {
    if (!state.videoLoaded) return;
  } else if (state.mode === "dataset") {
    if (!state.datasetLoaded && !state.rawLoaded) return;
  } else {
    if (!state.bgLoaded) return;
  }

  canvasSizeToDisplaySize(state.canvas);
  computeScaleAndOffset();
  const ctx = state.ctx;
  ctx.clearRect(0, 0, state.canvas.width, state.canvas.height);

  // image
  const drawW = Math.floor(state.imgW * state.scale);
  const drawH = Math.floor(state.imgH * state.scale);
  ctx.drawImage(state.img, state.offsetX, state.offsetY, drawW, drawH);

  // boxes (only when paused, matching v6_1-ish)
  ctx.save();
  ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
  ctx.strokeStyle = "#00ff88";
  ctx.fillStyle = "#00ff88";
  ctx.font = `${Math.floor(12 * (window.devicePixelRatio || 1))}px ui-sans-serif`;

  // #n = the box's number in the "Current … boxes" list. A hovered/selected box is drawn on top,
  // thick yellow and filled; while one is focused the others are dimmed.
  const dpr = window.devicePixelRatio || 1;
  const focusId = state.hoverAnnId || state.selectedAnnId;
  const anns = state.frameAnnotations || [];
  const hasFocus = !!focusId && anns.some(a => a.id === focusId);
  const drawAnn = (a, n, focused) => {
    const c1 = imageToCanvas(a.x1, a.y1);
    const c2 = imageToCanvas(a.x2, a.y2);
    const w = c2.x - c1.x, h = c2.y - c1.y;
    const label = `#${n} ${a.proposal ? "P " : ""}${a.model ? a.model + ":" : ""}${a.class_name}`;
    ctx.globalAlpha = (hasFocus && !focused) ? 0.3 : 1;
    // MDQ-17c: a model proposal is dashed magenta until it is confirmed / re-classed / deleted.
    ctx.setLineDash(a.proposal ? [10 * dpr, 6 * dpr] : []);
    if (focused) {
      ctx.fillStyle = "rgba(255,214,0,0.22)";
      ctx.fillRect(c1.x, c1.y, w, h);
      ctx.lineWidth = 4 * dpr;
      ctx.strokeStyle = "#ffd600";
      ctx.strokeRect(c1.x, c1.y, w, h);
      ctx.font = `bold ${Math.floor(13 * dpr)}px ui-sans-serif`;
      const tw = ctx.measureText(label).width;
      const ty = c1.y > 22 * dpr ? c1.y - 20 * dpr : c1.y + 4 * dpr;
      ctx.fillStyle = "#ffd600";
      ctx.fillRect(c1.x - 2 * dpr, ty, tw + 10 * dpr, 18 * dpr);
      ctx.fillStyle = "#111";
      ctx.fillText(label, c1.x + 3 * dpr, ty + 14 * dpr);
    } else {
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = "#00ff88";
      ctx.fillStyle = "#00ff88";
      ctx.font = `${Math.floor(12 * dpr)}px ui-sans-serif`;
      if (a.proposal) { ctx.strokeStyle = "#ff3dd8"; ctx.fillStyle = "#ff3dd8"; ctx.lineWidth = 3 * dpr; }
      ctx.strokeRect(c1.x, c1.y, w, h);
      ctx.fillText(label, c1.x + 6, c1.y + 16);
    }
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  // Labelers: while a new box is being dragged the existing boxes are hidden (they got in the way).
  if (!state.peek && !isDrawingBox()) {   // B held: boxes hidden
    anns.forEach((a, i) => { if (a.id !== focusId) drawAnn(a, i + 1, false); });
    const fi = anns.findIndex(a => a.id === focusId);
    if (fi >= 0) drawAnn(anns[fi], fi + 1, true);
    for (const xr of visibleDeleteRects().reverse()) {   // hovered X drawn last = on top
      ctx.globalAlpha = 1;
      if (xr.hover) {   // which box this X belongs to
        const c1 = imageToCanvas(xr.ann.x1, xr.ann.y1), c2 = imageToCanvas(xr.ann.x2, xr.ann.y2);
        ctx.strokeStyle = "#dc2626";
        ctx.lineWidth = 3 * dpr;
        ctx.strokeRect(c1.x, c1.y, c2.x - c1.x, c2.y - c1.y);
      }
      ctx.fillStyle = "#dc2626";
      ctx.fillRect(xr.x, xr.y, xr.s, xr.s);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.5 * dpr;
      const m = xr.s * 0.28;
      ctx.beginPath();
      ctx.moveTo(xr.x + m, xr.y + m); ctx.lineTo(xr.x + xr.s - m, xr.y + xr.s - m);
      ctx.moveTo(xr.x + xr.s - m, xr.y + m); ctx.lineTo(xr.x + m, xr.y + xr.s - m);
      ctx.stroke();
    }
  }
  ctx.lineWidth = 2 * dpr;

  // temporary drag rect
  if ((state.dragging && state.dragRect) || (state.modalOpen && state.modalRect)) {
    const r = state.dragRect || state.modalRect;   // new box stays visible while its class is picked
    const c1 = imageToCanvas(r.x1, r.y1);
    const c2 = imageToCanvas(r.x2, r.y2);
    ctx.strokeStyle = "#60a5fa";
    ctx.strokeRect(c1.x, c1.y, c2.x - c1.x, c2.y - c1.y);
  }

  ctx.restore();

  // UV ghost bbox hint (visual only — never stored or exported)
  if (!state.peek && state.hintData && Array.isArray(state.hintData.tlwh_norm) && state.hintData.at_second != null) {
    const currentSec = state.frameIdx / (state.fps || 25);
    const halfWindow = (state.hintData.window_seconds || 120) / 2;
    if (Math.abs(currentSec - state.hintData.at_second) <= halfWindow) {
      const [tx, ty, tw, th] = state.hintData.tlwh_norm;
      const c1 = imageToCanvas(tx * state.imgW, ty * state.imgH);
      const c2 = imageToCanvas((tx + tw) * state.imgW, (ty + th) * state.imgH);
      ctx.save();
      ctx.setLineDash([8, 4]);
      ctx.strokeStyle = "rgba(255,165,0,0.85)";
      ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
      ctx.strokeRect(c1.x, c1.y, c2.x - c1.x, c2.y - c1.y);
      ctx.setLineDash([]);
      ctx.font = `${Math.floor(11 * (window.devicePixelRatio || 1))}px ui-sans-serif`;
      ctx.fillStyle = "rgba(255,165,0,0.9)";
      ctx.fillText(`HINT: ${state.hintData.detected_class}`, c1.x + 4, c1.y > 14 ? c1.y - 4 : c1.y + 14);
      ctx.restore();
    }
  }
}

function renderFrameTagsPanel(frameIdx, frameTagsData) {
  const panel = $("frameTagsPanel");
  if (!state.testMode) { panel.classList.add("hidden"); return; }
  panel.classList.remove("hidden");

  const FRAME_TAGS = ["low_light", "busy", "force_day", "force_night"];
  const OVERRIDE_TAGS = ["force_day", "force_night"];
  const currentFrameTags = (frameTagsData && frameTagsData.frame_tags) ? [...frameTagsData.frame_tags] : [];

  const content = $("frameTagsContent");
  content.innerHTML = "";
  const grid = document.createElement("div");
  grid.style.cssText = "display:flex; flex-wrap:wrap; gap:6px;";

  for (const tag of FRAME_TAGS) {
    const isOverride = OVERRIDE_TAGS.includes(tag);
    const lbl = document.createElement("label");
    lbl.style.cssText = `display:flex; align-items:center; gap:3px; font-size:12px; cursor:pointer; padding:2px 6px; border-radius:4px; background:${isOverride ? "#fef3c7" : "#ede9fe"}; border:1px solid ${isOverride ? "#f59e0b" : "#a78bfa"}; color:${isOverride ? "#713f12" : "#3b0764"};`;
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.dataset.tag = tag;
    cb.checked = currentFrameTags.includes(tag);
    cb.addEventListener("change", async () => {
      let tags = [...currentFrameTags];
      if (cb.checked) {
        if (tag === "force_day") tags = tags.filter(t => t !== "force_night");
        if (tag === "force_night") tags = tags.filter(t => t !== "force_day");
        if (!tags.includes(tag)) tags.push(tag);
      } else {
        tags = tags.filter(t => t !== tag);
      }
      // update currentFrameTags in place
      currentFrameTags.length = 0;
      tags.forEach(t => currentFrameTags.push(t));
      // get current bbox_tags from state and save
      const existing = state.videoFrameTags[frameIdx] || {};
      await api.setFrameTags(frameIdx, tags, existing.bbox_tags || {}, existing.bbox_variations || {});
      state.videoFrameTags[frameIdx] = {frame_tags: tags, bbox_tags: existing.bbox_tags || {}, bbox_variations: existing.bbox_variations || {}};
      // re-render checkboxes to update visual state
      renderFrameTagsPanel(frameIdx, state.videoFrameTags[frameIdx]);
    });
    const span = document.createElement("span");
    span.textContent = tag;
    lbl.appendChild(cb); lbl.appendChild(span);
    grid.appendChild(lbl);
  }
  content.appendChild(grid);
}

// ---------------- Box focus: "Current … boxes" list ↔ canvas ----------------
// Hover a row = that box lights up on the canvas (others dimmed). Click a row (or click inside a box on
// the canvas) = sticky selection; click again / Esc = clear. Selected box: Del = delete, C = change class.
function setHoverAnn(id) {
  if (state.hoverAnnId === id) return;
  state.hoverAnnId = id;
  draw();
}

function selectAnn(id, scroll) {
  state.selectedAnnId = id || null;
  for (const li of $("currentList").querySelectorAll("li[data-ann-id]")) {
    const on = li.dataset.annId === state.selectedAnnId;
    li.classList.toggle("annSelected", on);
    if (on && scroll) li.scrollIntoView({block: "nearest"});
  }
  draw();
}

function selectedAnn() {
  return (state.frameAnnotations || []).find(a => a.id === state.selectedAnnId) || null;
}

const annArea = a => (a.x2 - a.x1) * (a.y2 - a.y1);

// All boxes containing the image point, smallest first (nested/overlapping boxes: the inner one first).
function annsAtPoint(p) {
  return (state.frameAnnotations || [])
    .filter(a => p.x >= a.x1 && p.x <= a.x2 && p.y >= a.y1 && p.y <= a.y2)
    .sort((a, b) => annArea(a) - annArea(b));
}

// Click on overlapping boxes: the first click picks the smallest; clicking again on the same spot while one of
// them is selected moves on to the next one under the cursor (so a box behind another can be reached).
function annForClick(p) {
  const hits = annsAtPoint(p);
  if (!hits.length) return null;
  const i = hits.findIndex(a => a.id === state.selectedAnnId);
  return i < 0 ? hits[0] : hits[(i + 1) % hits.length];
}

// Class changes only where the box can be saved: video frames and the Dataset Fixer session (not RAW browse).
function canChangeClass() {
  return state.mode === "video" ? state.videoLoaded : (state.mode === "dataset" && state.datasetLoaded && !state.rawLoaded);
}

// A drag counts as "drawing a box" once it is bigger than a click (same 4 px rule as mouseup), and it lasts
// until the class popup for that new box is saved or cancelled.
function isDrawingBox() {
  if (state.modalOpen && state.modalRect) return true;
  const r = state.dragging && state.dragRect;
  return !!r && Math.abs(r.x2 - r.x1) >= 4 && Math.abs(r.y2 - r.y1) >= 4;
}

// ---- X (delete) button on the canvas ----
// The X of a box shows only when the mouse is in that box's top-right corner zone (20% of the box, at least
// ~28 px), not anywhere inside it — otherwise a smaller box overlapping the corner steals it. The selected box
// (click) keeps its X too. Not where boxes cannot be deleted (RAW browse is read-only, Background has no boxes).
function evtToCanvasPx(evt) {
  const dpr = window.devicePixelRatio || 1;
  const b = state.canvas.getBoundingClientRect();
  return {x: (evt.clientX - b.left) * dpr, y: (evt.clientY - b.top) * dpr};
}

function deleteRectFor(a) {
  const s = Math.round(18 * (window.devicePixelRatio || 1));
  const c1 = imageToCanvas(a.x1, a.y1), c2 = imageToCanvas(a.x2, a.y2);
  return {x: c2.x - s, y: c1.y, s, ann: a};
}

function annAtCornerZone(cp) {
  const minZone = 28 * (window.devicePixelRatio || 1);
  let best = null;
  for (const a of state.frameAnnotations || []) {
    const c1 = imageToCanvas(a.x1, a.y1), c2 = imageToCanvas(a.x2, a.y2);
    const w = c2.x - c1.x, h = c2.y - c1.y;
    const zw = Math.min(w, Math.max(0.2 * w, minZone)), zh = Math.min(h, Math.max(0.2 * h, minZone));
    if (cp.x < c2.x - zw || cp.x > c2.x || cp.y < c1.y || cp.y > c1.y + zh) continue;
    if (!best || annArea(a) < annArea(best)) best = a;
  }
  return best;
}

// Hovered (corner-zone) box first, then the selected box.
function visibleDeleteRects() {
  if (state.dragging || state.peek || !canChangeClass()) return [];
  const anns = state.frameAnnotations || [];
  const out = [];
  const hov = anns.find(a => a.id === state.canvasHoverAnnId);
  if (hov) out.push({...deleteRectFor(hov), hover: true});
  const sel = anns.find(a => a.id === state.selectedAnnId);
  if (sel && sel !== hov) out.push(deleteRectFor(sel));
  return out;
}

function hitDeleteRect(evt) {
  const cp = evtToCanvasPx(evt);
  const r = visibleDeleteRects().find(r => cp.x >= r.x && cp.x <= r.x + r.s && cp.y >= r.y && cp.y <= r.y + r.s);
  return r ? r.ann : null;
}

async function deleteAnn(a) {
  if (state.mode === "dataset") {
    await api.deleteDatasetAnnotation(a.id);
  } else {
    await api.deleteAnnotation(a.id);
    state.dirty = true;
  }
  if (state.selectedAnnId === a.id) state.selectedAnnId = null;
  if (state.hoverAnnId === a.id) state.hoverAnnId = null;
  if (state.canvasHoverAnnId === a.id) state.canvasHoverAnnId = null;
  await refreshLists();
  if (a.proposal) focusNextProposal(true);
  draw();
}

// MDQ-17c — model proposals in a relabel batch. The first undecided proposal of an image is selected, so
// A (OK) / C (class) / Del walk through them; N / Shift+N = next / previous image with undecided proposals.
async function confirmProposal(a) {
  await api.confirmDatasetProposal(a.id);
  await refreshLists();
  focusNextProposal(true);
}

function focusNextProposal(force) {
  if (!force && state.selectedAnnId) return;
  const p = (state.frameAnnotations || []).find(x => x.proposal);
  if (p) selectAnn(p.id, true);
  else if (force) selectAnn(null);
  else draw();
}

async function gotoPendingImage(direction) {
  const r = await api.nextPendingImage(state.datasetImageIdx, direction);
  if (r.index == null) { setStatus("No image with undecided proposals left in this batch."); return; }
  await renderDatasetImage(r.index);
}

// Shared by the dataset and video rows: number, hover/click focus, "Class" button.
function wireAnnRow(li, title, btns, a) {
  const n = (state.frameAnnotations || []).indexOf(a) + 1;
  title.textContent = `#${n}  ${title.textContent}`;
  li.dataset.annId = a.id;
  if (a.id === state.selectedAnnId) li.classList.add("annSelected");
  li.addEventListener("mouseenter", () => setHoverAnn(a.id));
  li.addEventListener("mouseleave", () => setHoverAnn(null));
  li.addEventListener("click", (e) => {
    if (e.target.closest("button, input, select, label")) return;
    selectAnn(state.selectedAnnId === a.id ? null : a.id, false);
  });
  if (canChangeClass()) {
    const cb = document.createElement("button");
    cb.className = "btn";
    cb.textContent = "Class";
    cb.title = "Change class of this box (C)";
    cb.onclick = (e) => { e.stopPropagation(); openModalForEdit(a); };
    btns.insertBefore(cb, btns.firstChild);
  }
}

// A new image/frame (or a deleted box) drops a focus that no longer points at a box on screen.
function _pruneAnnFocus() {
  const ids = new Set((state.frameAnnotations || []).map(a => a.id));
  if (!ids.has(state.selectedAnnId)) state.selectedAnnId = null;
  state.canvasHoverAnnId = null;
  state.hoverAnnId = null;   // rows are rebuilt; the next mouseenter sets it again
}

async function refreshLists() {
  if (state.mode === "dataset") {
    if (!state.datasetLoaded && !state.rawLoaded) return;
    const data = state.rawLoaded
      ? await api.getRawAnnotations(state.datasetImageIdx)
      : await api.getDatasetAnnotations(state.datasetImageIdx);
    state.frameAnnotations = data.annotations || [];
    _pruneAnnFocus();
    state.allAnnotations = [];
    if (state.rawLoaded) {
      state.rawImageKey = data.image_key || null;
      state.rawFlag = data.flag || null;
      state.rawStatus = data.raw_status || null;
      updateFlagBadge();
    } else {
      state.relabelNote = data.relabel_note || null;   // MDQ-15c-2: owner's relabel comment in a relabel batch
      state.pendingHere = data.pending_here || 0;        // MDQ-17c: undecided model proposals
      state.pendingTotal = data.pending_total || 0;
      updateFlagBadge();
    }
    let tagsData = {frame_tags: [], bbox_tags: {}, bbox_variations: {}};
    if (state.testMode) {
      tagsData = await api.getDatasetTags(state.datasetImageIdx);
      state.imageTags = tagsData.frame_tags || [];
    }
    const isBackground = data.is_background || false;
    const isDeleted = data.is_deleted || false;
    const relabelMode = !state.rawLoaded && !!data.relabel_batch;   // relabel batch: Delete = archive on apply

    // current image list
    const ul = $("currentList");
    ul.innerHTML = "";

    // Tag panel (test mode only) — frame-level tags only
    if (state.testMode) {
      const liTags = document.createElement("li");
      liTags.className = "item";
      liTags.style.backgroundColor = "rgba(124,58,237,0.12)";
      liTags.style.borderLeft = "3px solid #7c3aed";
      liTags.style.padding = "8px 10px";
      liTags.style.flexWrap = "wrap";
      liTags.style.gap = "4px";

      const tagHeader = document.createElement("div");
      tagHeader.style.cssText = "font-weight:600; color:#c4b5fd; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px; width:100%;";
      tagHeader.textContent = "🧪 Frame Tags";
      liTags.appendChild(tagHeader);

      const FRAME_TAGS = ["low_light", "busy", "force_day", "force_night"];
      const OVERRIDE_TAGS = ["force_day", "force_night"];
      const currentFrameTags = [...(tagsData.frame_tags || [])];

      const tagGrid = document.createElement("div");
      tagGrid.style.cssText = "display:flex; flex-wrap:wrap; gap:6px; align-items:center;";

      for (const tag of FRAME_TAGS) {
        const isOverride = OVERRIDE_TAGS.includes(tag);
        const lbl = document.createElement("label");
        lbl.style.cssText = `display:flex; align-items:center; gap:3px; font-size:12px; cursor:pointer; padding:2px 6px; border-radius:4px; background:${isOverride ? "#fef3c7" : "#ede9fe"}; border:1px solid ${isOverride ? "#f59e0b" : "#a78bfa"}; color:${isOverride ? "#713f12" : "#3b0764"};`;
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.dataset.tag = tag;
        cb.checked = currentFrameTags.includes(tag);
        cb.addEventListener("change", async () => {
          let tags = [...currentFrameTags];
          if (cb.checked) {
            // Mutual exclusion for force_day/force_night
            if (tag === "force_day") tags = tags.filter(t => t !== "force_night");
            if (tag === "force_night") tags = tags.filter(t => t !== "force_day");
            if (!tags.includes(tag)) tags.push(tag);
          } else {
            tags = tags.filter(t => t !== tag);
          }
          currentFrameTags.length = 0;
          tags.forEach(t => currentFrameTags.push(t));
          state.imageTags = tags;
          await api.setDatasetTags(state.datasetImageIdx, tags, tagsData.bbox_tags || {}, tagsData.bbox_variations || {});
          await refreshLists();
        });
        const span = document.createElement("span");
        span.textContent = tag;
        lbl.appendChild(cb);
        lbl.appendChild(span);
        tagGrid.appendChild(lbl);
      }

      liTags.appendChild(tagGrid);
      ul.appendChild(liTags);
    }

    // Deletion marker entry (always shown if marked for deletion)
    if (isDeleted) {
      const liDel = document.createElement("li");
      liDel.className = "item";
      liDel.style.backgroundColor = "#fee";
      liDel.style.borderLeft = "3px solid #c00";
      const mainDel = document.createElement("div");
      mainDel.className = "itemMain";
      const titleDel = document.createElement("div");
      titleDel.className = "itemTitle";
      titleDel.textContent = "🗑️ MARKED FOR DELETION";
      titleDel.style.color = "#c00";
      titleDel.style.fontWeight = "bold";
      const subDel = document.createElement("div");
      subDel.className = "itemSub";
      subDel.textContent = relabelMode
        ? "On apply every RAW copy of this image goes to the archive (nothing is erased)."
        : "Image and label will be deleted on save (overwrite)";
      mainDel.appendChild(titleDel); mainDel.appendChild(subDel);
      const btnsDel = document.createElement("div");
      btnsDel.className = "itemBtns";
      const unsetDel = document.createElement("button");
      unsetDel.className = "btn";
      unsetDel.textContent = "Unmark";
      unsetDel.onclick = async (e) => {
        e.stopPropagation();
        await api.unmarkDatasetDelete(state.datasetImageIdx);
        await refreshLists();
      };
      btnsDel.appendChild(unsetDel);
      liDel.appendChild(mainDel);
      liDel.appendChild(btnsDel);
      ul.appendChild(liDel);
    }

    // Background marker entry (dataset) - only if no annotations and not deleted
    if (state.frameAnnotations.length === 0 && !isDeleted) {
      const liBg = document.createElement("li");
      liBg.className = "item";
      if (isBackground) {
        liBg.style.backgroundColor = "#efe";
        liBg.style.borderLeft = "3px solid #0a0";
      }
      const mainBg = document.createElement("div");
      mainBg.className = "itemMain";
      const titleBg = document.createElement("div");
      titleBg.className = "itemTitle";
      titleBg.textContent = isBackground ? `✅ BACKGROUND (${state.datasetModel || ""})`
        : relabelMode ? "⚠️ NO BOXES, NO CHOICE → DELETE" : `BACKGROUND (${state.datasetModel || ""})`;
      const subBg = document.createElement("div");
      subBg.className = "itemSub";
      subBg.textContent = isBackground ? "Empty label file will be saved"
        : relabelMode ? "If nothing is chosen, apply archives this image (Delete). Mark = keep it as background."
        : "Click Mark to set as background";
      if (relabelMode && !isBackground) {
        liBg.style.backgroundColor = "#fff4e0";
        liBg.style.borderLeft = "3px solid #e08a00";
      }
      mainBg.appendChild(titleBg); mainBg.appendChild(subBg);
      const btnsBg = document.createElement("div");
      btnsBg.className = "itemBtns";
      if (!isBackground) {
        const setBg = document.createElement("button");
        setBg.className = "btn";
        setBg.textContent = "Mark";
        setBg.onclick = async (e) => {
          e.stopPropagation();
          await api.markDatasetBackground(state.datasetImageIdx);
          await refreshLists();
        };
        btnsBg.appendChild(setBg);
      } else {
        const unsetBg = document.createElement("button");
        unsetBg.className = "btn";
        unsetBg.textContent = "Unmark";
        unsetBg.onclick = async (e) => {
          e.stopPropagation();
          await api.unmarkDatasetBackground(state.datasetImageIdx);
          await refreshLists();
        };
        btnsBg.appendChild(unsetBg);
      }
      // Delete button (only if no annotations and not background)
      if (!isBackground) {
        const delBtn = document.createElement("button");
        delBtn.className = "btn";
        delBtn.style.backgroundColor = "#c00";
        delBtn.style.color = "#fff";
        delBtn.textContent = "Delete";
        delBtn.onclick = async (e) => {
          e.stopPropagation();
          // Relabel batch: no confirm dialog (a blocked dialog silently swallowed the click); Unmark undoes it.
          if (relabelMode || window.confirm("Mark this image for deletion? It will be removed from the dataset when you save (overwrite).")) {
            await api.markDatasetDelete(state.datasetImageIdx);
            await refreshLists();
          }
        };
        btnsBg.appendChild(delBtn);
      }
      liBg.appendChild(mainBg);
      liBg.appendChild(btnsBg);
      ul.appendChild(liBg);
    }

    for (const a of state.frameAnnotations) {
      const li = document.createElement("li");
      li.className = "item";
      const main = document.createElement("div");
      main.className = "itemMain";
      const title = document.createElement("div");
      title.className = "itemTitle";
      title.textContent = a.proposal ? `P · ${a.class_name}` : `${a.class_name}`;
      const sub = document.createElement("div");
      sub.className = "itemSub";
      sub.textContent = a.proposal
        ? `model proposal${a.proposal_conf != null ? " · " + Number(a.proposal_conf).toFixed(2) : ""}${a.proposal_agreement === "unsure" ? " · unsure" : ""} — A = OK, C = class, Del = delete`
        : `[${a.x1},${a.y1}] → [${a.x2},${a.y2}]`;
      main.appendChild(title); main.appendChild(sub);
      if (a.proposal) li.classList.add("annProposal");

      const btns = document.createElement("div");
      btns.className = "itemBtns";
      if (a.proposal) {
        const ok = document.createElement("button");
        ok.className = "btn primary";
        ok.textContent = "OK";
        ok.title = "Confirm this proposal as it is (A or Enter)";
        ok.onclick = async (e) => { e.stopPropagation(); await confirmProposal(a); };
        btns.appendChild(ok);
      }
      const del = document.createElement("button");
      del.className = "btn danger";
      del.textContent = "Delete";
      del.onclick = async (e) => {
        e.stopPropagation();
        await deleteAnn(a);
      };
      btns.appendChild(del);
      wireAnnRow(li, title, btns, a);
      if (a.proposal) btns.insertBefore(btns.querySelector(".btn.primary"), btns.firstChild);   // OK first
      li.appendChild(main);
      li.appendChild(btns);

      // BBox-level tags + variation (test mode only)
      if (state.testMode) {
        const BBOX_TAGS = ["occlusion", "partial", "blurry"];
        const bboxTagRow = document.createElement("div");
        bboxTagRow.style.cssText = "display:flex; gap:4px; flex-wrap:wrap; margin-top:4px; padding-top:4px; border-top:1px solid #e0c9ff; align-items:center;";
        const currentBboxTags = [...((tagsData.bbox_tags && tagsData.bbox_tags[a.id]) || [])];

        for (const tag of BBOX_TAGS) {
          const lbl = document.createElement("label");
          lbl.style.cssText = "display:flex; align-items:center; gap:2px; font-size:11px; cursor:pointer; padding:1px 5px; border-radius:3px; background:#dbeafe; border:1px solid #93c5fd; color:#1e3a5f;";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.checked = currentBboxTags.includes(tag);
          cb.addEventListener("change", async () => {
            let tags = [...currentBboxTags];
            if (cb.checked) { if (!tags.includes(tag)) tags.push(tag); }
            else { tags = tags.filter(t => t !== tag); }
            currentBboxTags.length = 0;
            tags.forEach(t => currentBboxTags.push(t));
            const updatedBboxTags = {...(tagsData.bbox_tags || {})};
            updatedBboxTags[a.id] = tags;
            tagsData.bbox_tags = updatedBboxTags;
            await api.setDatasetTags(state.datasetImageIdx, tagsData.frame_tags || [], updatedBboxTags, tagsData.bbox_variations || {});
          });
          const span = document.createElement("span");
          span.textContent = tag;
          lbl.appendChild(cb); lbl.appendChild(span);
          bboxTagRow.appendChild(lbl);
        }

        // Variation dropdown — only for classes with known subclasses
        // In dataset mode a.model is absent; fall back to state.datasetModel
        const _dsModel = (a.model || state.datasetModel || '').toLowerCase();
        const modelVars = state.classVariations[_dsModel] || {};
        const variations = modelVars[a.class_name] || [];
        if (variations.length > 0) {
          const sel = document.createElement("select");
          sel.style.cssText = "font-size:11px; padding:1px 4px; border-radius:3px; border:1px solid #a78bfa; background:#f5f3ff; color:#3b0764; cursor:pointer; max-width:160px;";
          sel.title = "Variation (subclass)";
          const blank = document.createElement("option");
          blank.value = ""; blank.textContent = "— variation —";
          sel.appendChild(blank);
          for (const v of variations) {
            const opt = document.createElement("option");
            opt.value = v; opt.textContent = v;
            sel.appendChild(opt);
          }
          sel.value = (tagsData.bbox_variations && tagsData.bbox_variations[a.id]) || "";
          sel.addEventListener("change", async () => {
            const updatedVariations = {...(tagsData.bbox_variations || {})};
            if (sel.value) updatedVariations[a.id] = sel.value;
            else delete updatedVariations[a.id];
            tagsData.bbox_variations = updatedVariations;
            await api.setDatasetTags(state.datasetImageIdx, tagsData.frame_tags || [], tagsData.bbox_tags || {}, updatedVariations);
          });
          bboxTagRow.appendChild(sel);
        }

        li.appendChild(bboxTagRow);
      }

      ul.appendChild(li);
    }

    $("globalList").innerHTML = "";
    return;
  }

  // video mode
  if (!state.videoLoaded) return;
  const frameData = await api.getFrameAnnotations(state.frameIdx);
  state.frameAnnotations = frameData.annotations || [];
  _pruneAnnFocus();
  const backgroundModels = frameData.background_models || [];
  const allData = await api.getAllAnnotations();
  state.allAnnotations = allData.annotations || [];

  if (state.testMode && state.videoLoaded) {
    const tagsData = await api.getFrameTags(state.frameIdx);
    state.videoFrameTags[state.frameIdx] = {frame_tags: tagsData.frame_tags || [], bbox_tags: tagsData.bbox_tags || {}, bbox_variations: tagsData.bbox_variations || {}};
    renderFrameTagsPanel(state.frameIdx, state.videoFrameTags[state.frameIdx]);
  } else {
    renderFrameTagsPanel(state.frameIdx, null);
  }

  // current frame
  const ul = $("currentList");
  ul.innerHTML = "";

  // Background marker entries (video)
  for (const m of backgroundModels) {
    const liBg = document.createElement("li");
    liBg.className = "item";
    const mainBg = document.createElement("div");
    mainBg.className = "itemMain";
    const titleBg = document.createElement("div");
    titleBg.className = "itemTitle";
    titleBg.textContent = `BACKGROUND (${m})`;
    const subBg = document.createElement("div");
    subBg.className = "itemSub";
    subBg.textContent = "Empty label file will be exported";
    mainBg.appendChild(titleBg); mainBg.appendChild(subBg);
    const btnsBg = document.createElement("div");
    btnsBg.className = "itemBtns";
    const delBg = document.createElement("button");
    delBg.className = "btn danger";
    delBg.textContent = "Delete";
    delBg.onclick = async (e) => {
      e.stopPropagation();
      await api.unmarkBackground(state.frameIdx, m);
      await refreshLists();
    };
    btnsBg.appendChild(delBg);
    liBg.appendChild(mainBg);
    liBg.appendChild(btnsBg);
    ul.appendChild(liBg);
  }

  for (const a of state.frameAnnotations) {
    const li = document.createElement("li");
    li.className = "item";
    const main = document.createElement("div");
    main.className = "itemMain";
    const title = document.createElement("div");
    title.className = "itemTitle";
    title.textContent = `${a.model}/${a.class_name}`;
    const sub = document.createElement("div");
    sub.className = "itemSub";
    sub.textContent = `[${a.x1},${a.y1}] → [${a.x2},${a.y2}]`;
    main.appendChild(title); main.appendChild(sub);

    const btns = document.createElement("div");
    btns.className = "itemBtns";
    const del = document.createElement("button");
    del.className = "btn danger";
    del.textContent = "Delete";
    del.onclick = async (e) => {
      e.stopPropagation();
      await deleteAnn(a);
    };
    btns.appendChild(del);
    wireAnnRow(li, title, btns, a);
    li.appendChild(main);
    li.appendChild(btns);

    // BBox-level tags + variation (test mode only)
    if (state.testMode) {
      const BBOX_TAGS = ["occlusion", "partial", "blurry"];
      const bboxTagRow = document.createElement("div");
      bboxTagRow.style.cssText = "display:flex; gap:4px; flex-wrap:wrap; margin-top:4px; padding-top:4px; border-top:1px solid #e0c9ff; align-items:center;";
      const currentBboxTags = (state.videoFrameTags[state.frameIdx] && state.videoFrameTags[state.frameIdx].bbox_tags)
        ? [...(state.videoFrameTags[state.frameIdx].bbox_tags[a.id] || [])]
        : [];

      for (const tag of BBOX_TAGS) {
        const lbl = document.createElement("label");
        lbl.style.cssText = "display:flex; align-items:center; gap:2px; font-size:11px; cursor:pointer; padding:1px 5px; border-radius:3px; background:#dbeafe; border:1px solid #93c5fd; color:#1e3a5f;";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = currentBboxTags.includes(tag);
        cb.addEventListener("change", async () => {
          let tags = [...currentBboxTags];
          if (cb.checked) { if (!tags.includes(tag)) tags.push(tag); }
          else { tags = tags.filter(t => t !== tag); }
          currentBboxTags.length = 0;
          tags.forEach(t => currentBboxTags.push(t));
          const frameEntry = state.videoFrameTags[state.frameIdx] || {frame_tags: [], bbox_tags: {}, bbox_variations: {}};
          frameEntry.bbox_tags = {...(frameEntry.bbox_tags || {})};
          frameEntry.bbox_tags[a.id] = tags;
          state.videoFrameTags[state.frameIdx] = frameEntry;
          await api.setFrameTags(state.frameIdx, frameEntry.frame_tags || [], frameEntry.bbox_tags, frameEntry.bbox_variations || {});
        });
        const span = document.createElement("span");
        span.textContent = tag;
        lbl.appendChild(cb); lbl.appendChild(span);
        bboxTagRow.appendChild(lbl);
      }

      // Variation dropdown — only for classes with known subclasses
      const modelVars = state.classVariations[(a.model || '').toLowerCase()] || {};
      const variations = modelVars[a.class_name] || [];
      if (variations.length > 0) {
        const frameEntry = state.videoFrameTags[state.frameIdx] || {};
        const currentVariation = (frameEntry.bbox_variations && frameEntry.bbox_variations[a.id]) || "";
        const sel = document.createElement("select");
        sel.style.cssText = "font-size:11px; padding:1px 4px; border-radius:3px; border:1px solid #a78bfa; background:#f5f3ff; color:#3b0764; cursor:pointer; max-width:160px;";
        sel.title = "Variation (subclass)";
        const blank = document.createElement("option");
        blank.value = ""; blank.textContent = "— variation —";
        sel.appendChild(blank);
        for (const v of variations) {
          const opt = document.createElement("option");
          opt.value = v; opt.textContent = v;
          sel.appendChild(opt);
        }
        sel.value = currentVariation;
        sel.addEventListener("change", async () => {
          const fe = state.videoFrameTags[state.frameIdx] || {frame_tags: [], bbox_tags: {}, bbox_variations: {}};
          fe.bbox_variations = {...(fe.bbox_variations || {})};
          if (sel.value) fe.bbox_variations[a.id] = sel.value;
          else delete fe.bbox_variations[a.id];
          state.videoFrameTags[state.frameIdx] = fe;
          await api.setFrameTags(state.frameIdx, fe.frame_tags || [], fe.bbox_tags || {}, fe.bbox_variations);
        });
        bboxTagRow.appendChild(sel);
      }

      li.appendChild(bboxTagRow);
    }

    ul.appendChild(li);
  }

  // global list
  const ul2 = $("globalList");
  ul2.innerHTML = "";
  for (const a of state.allAnnotations) {
    const li = document.createElement("li");
    li.className = "item";
    li.onclick = async () => {
      await gotoFrame(a.frame_idx);
    };
    const main = document.createElement("div");
    main.className = "itemMain";
    const title = document.createElement("div");
    title.className = "itemTitle";
    if (a.kind === "background" || a.class_name === "BACKGROUND") {
      title.textContent = `f${String(a.frame_idx).padStart(6, "0")}  BACKGROUND (${a.model})`;
    } else {
      title.textContent = `f${String(a.frame_idx).padStart(6, "0")}  ${a.model}/${a.class_name}`;
    }
    const sub = document.createElement("div");
    sub.className = "itemSub";
    sub.textContent = (a.kind === "background" || a.class_name === "BACKGROUND")
      ? "empty label file"
      : `[${a.x1},${a.y1}] → [${a.x2},${a.y2}]`;
    main.appendChild(title); main.appendChild(sub);

    const btns = document.createElement("div");
    btns.className = "itemBtns";
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `f${a.frame_idx + 1}`;
    const del = document.createElement("button");
    del.className = "btn danger";
    del.textContent = "Delete";
    del.onclick = async (e) => {
      e.stopPropagation();
      if (a.kind === "background" || a.class_name === "BACKGROUND") {
        await api.unmarkBackground(a.frame_idx, a.model);
      } else {
        await api.deleteAnnotation(a.id);
      }
      state.dirty = true;
      await refreshLists();
      draw();
    };
    btns.appendChild(chip);
    btns.appendChild(del);

    li.appendChild(main);
    li.appendChild(btns);
    ul2.appendChild(li);
  }
}

function _fmtClock(sec) {
  sec = Math.max(0, Math.floor(sec));
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

// Progress bar under the transport buttons: position = frame index, label = clip time / total.
function updateSeekBar() {
  const sl = document.getElementById("seekSlider");
  if (!sl) return;
  const fps = state.fps || 25;
  const total = Math.max(0, (state.totalFrames || 0) - 1);
  sl.max = String(total);
  sl.value = String(Math.min(state.frameIdx || 0, total));
  document.getElementById("seekCur").textContent = _fmtClock((state.frameIdx || 0) / fps);
  document.getElementById("seekTot").textContent = _fmtClock(total / fps);
  updateSeekFocus();
}

// UV clips: colour the moment when the UV happens (from the hints sidecar) on the progress bar.
function updateSeekFocus() {
  const el = document.getElementById("seekFocus");
  const tx = document.getElementById("seekFocusText");
  if (!el || !tx) return;
  const h = state.hintData;
  const fps = state.fps || 25;
  const totalSec = Math.max(1, ((state.totalFrames || 1) - 1) / fps);
  if (h && h.focus_start_sec != null && h.focus_end_sec != null) {
    const a = Math.max(0, h.focus_start_sec), b = Math.min(totalSec, h.focus_end_sec);
    el.style.left = `${(a / totalSec) * 100}%`;
    el.style.width = `${Math.max(0.5, ((b - a) / totalSec) * 100)}%`;
    el.style.display = "block";
    tx.textContent = `UV: ${_fmtClock(a)}–${_fmtClock(b)}`;
  } else {
    el.style.display = "none";
    tx.textContent = "";
  }
}


async function renderFrame(idx) {
  // Invalidate any in-flight render; only the newest navigation may update the UI.
  const mySeq = ++state.navSeq;

  const {blob, frameIdx, endReached, requestedIdx} = await api.getFrame(idx);
  if (mySeq !== state.navSeq) return;

  // Use the real index the server returned (esp. near end-of-video).
  state.frameIdx = frameIdx;
  state.playCursor = state.frameIdx;
  updateSeekBar();
  const url = URL.createObjectURL(blob);
  await new Promise((resolve, reject) => {
    state.img.onload = () => resolve();
    state.img.onerror = reject;
    state.img.src = url;
  });
  URL.revokeObjectURL(url);
  if (mySeq !== state.navSeq) return;

  await refreshLists();
  if (mySeq !== state.navSeq) return;
  draw();

  const mm = state.fps > 0 ? Math.floor((state.frameIdx / state.fps) / 60) : 0;
  const ss = state.fps > 0 ? Math.floor((state.frameIdx / state.fps) % 60) : 0;
  setStatus(`${state.videoName} | Frame ${state.frameIdx + 1} | ${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")} | speed ${speedMap[state.speed].label}`);

  // Stop playback at end, or if the server couldn't reach the requested frame.
  if (endReached || (Number.isFinite(requestedIdx) && frameIdx < requestedIdx)) {
    stopPlayback();
  }
}

async function renderDatasetImage(idx) {
  if (!state.datasetLoaded) return;
  const mySeq = ++state.navSeq;
  const clamped = clamp(idx, 0, Math.max(0, state.datasetImageCount - 1));

  const {blob, imageIdx, imageName} = await api.getDatasetImage(clamped);
  if (mySeq !== state.navSeq) return;

  state.datasetImageIdx = imageIdx;
  state.datasetImageName = imageName;
  state.zoneName = "";                  // crop zone hidden until the new image is drawn

  const url = URL.createObjectURL(blob);
  await new Promise((resolve, reject) => {
    state.img.onload = () => resolve();
    state.img.onerror = reject;
    state.img.src = url;
  });
  URL.revokeObjectURL(url);
  if (mySeq !== state.navSeq) return;

  state.imgW = state.img.naturalWidth || state.imgW;
  state.imgH = state.img.naturalHeight || state.imgH;

  await refreshLists();
  if (mySeq !== state.navSeq) return;
  state.zoneName = imageName;
  focusNextProposal(false);
  draw();

  setStatus(`Dataset ${state.datasetName} | ${state.datasetImageIdx + 1}/${state.datasetImageCount} | ${state.datasetImageName}`);
  updateJumpImg();
}

async function renderRawImage(idx) {
  if (!state.rawLoaded) return;
  const mySeq = ++state.navSeq;
  const clamped = clamp(idx, 0, Math.max(0, state.datasetImageCount - 1));

  const {blob, imageIdx, imageName} = await api.getRawImage(clamped);
  if (mySeq !== state.navSeq) return;

  state.datasetImageIdx = imageIdx;
  state.datasetImageName = imageName;
  state.zoneName = "";                  // crop zone hidden until the new image is drawn

  const url = URL.createObjectURL(blob);
  await new Promise((resolve, reject) => {
    state.img.onload = () => resolve();
    state.img.onerror = reject;
    state.img.src = url;
  });
  URL.revokeObjectURL(url);
  if (mySeq !== state.navSeq) return;

  state.imgW = state.img.naturalWidth || state.imgW;
  state.imgH = state.img.naturalHeight || state.imgH;

  await refreshLists();
  if (mySeq !== state.navSeq) return;
  state.zoneName = imageName;
  draw();

  setStatus(`Raw ${state.datasetName} | ${state.datasetImageIdx + 1}/${state.datasetImageCount} | ${state.datasetImageName}`);
  updateJumpImg();
}


async function gotoFrame(idx) {
  if (!state.videoLoaded) return;
  if (!Number.isFinite(state.totalFrames) || state.totalFrames <= 0) {
    setStatus("No video loaded (invalid frame count). Click Load.");
    return;
  }
  if (!Number.isFinite(idx)) return;
  const clamped = clamp(idx, 0, Math.max(0, state.totalFrames - 1));
  try {
    await renderFrame(clamped);
  } catch (e) {
    stopPlayback();
    setStatus(`Server disconnected or crashed. Restart server, then refresh page. (${e?.message || e})`);
  }
}

function stopPlayback() {
  state.playing = false;
  if (state.playTimer) window.clearTimeout(state.playTimer);
  state.playTimer = null;
  state.navSeq++; // cancel any in-flight render that would overwrite a jump
  $("playBtn").textContent = "Play [P]";
}

function startPlayback() {
  if (!state.videoLoaded) return;
  state.playing = true;
  $("playBtn").textContent = "Pause [P]";
  state.playCursor = state.frameIdx;

  const loop = async () => {
    if (!state.playing) return;
    const {step, delay} = speedMap[state.speed];
    try {
      const mySeq = ++state.navSeq;
      const {blob, frameIdx, endReached} = await api.getNextFrame(step);
      if (mySeq !== state.navSeq) return;

      // update image
      state.frameIdx = frameIdx;
      state.playCursor = frameIdx;
      updateSeekBar();
      const url = URL.createObjectURL(blob);
      await new Promise((resolve, reject) => {
        state.img.onload = () => resolve();
        state.img.onerror = reject;
        state.img.src = url;
      });
      URL.revokeObjectURL(url);
      if (mySeq !== state.navSeq) return;

      await refreshLists();
      if (mySeq !== state.navSeq) return;
      draw();

      const mm = state.fps > 0 ? Math.floor((state.frameIdx / state.fps) / 60) : 0;
      const ss = state.fps > 0 ? Math.floor((state.frameIdx / state.fps) % 60) : 0;
      setStatus(`${state.videoName} | Frame ${state.frameIdx + 1} | ${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")} | speed ${speedMap[state.speed].label}`);

      if (endReached) {
        stopPlayback();
        return;
      }
    } catch (e) {
      stopPlayback();
      return;
    }
    state.playTimer = window.setTimeout(loop, delay);
  };

  state.playTimer = window.setTimeout(loop, speedMap[state.speed].delay);
}

function togglePlay() {
  if (!state.videoLoaded) return;
  if (state.playing) stopPlayback();
  else startPlayback();
}

function openModalForRect(rect) {
  state.modalOpen = true;
  state.modalRect = rect;
  state.modalSelectedClass = (state.mode === "video" && state.preselectClass) ? state.preselectClass : null;
  $("modalError").textContent = "";
  $("classFilter").value = "";
  $("backgroundCheck").checked = false;
  $("modal").classList.remove("hidden");
  $("classFilter").focus();

  // In dataset mode we fix the model to the dataset model (one-model-at-a-time).
  if (state.mode === "dataset") {
    $("modalModelSelect").value = state.datasetModel || $("modalModelSelect").value;
    $("modalModelSelect").disabled = true;
  } else {
    $("modalModelSelect").disabled = false;
  }
  refreshModalClasses();
}

// Change class of an existing box: same picker, model fixed to the box's model, no background option.
function openModalForEdit(a) {
  if (!canChangeClass()) return;
  const n = (state.frameAnnotations || []).indexOf(a) + 1;
  state.modalOpen = true;
  state.modalRect = null;
  state.modalEditAnn = a;
  state.modalSelectedClass = a.class_name;
  selectAnn(a.id, true);
  $("modalTitle").textContent = `Change class — #${n} ${a.class_name}`;
  $("backgroundRow").classList.add("hidden");
  $("modalError").textContent = "";
  $("classFilter").value = "";
  $("backgroundCheck").checked = false;
  $("modalModelSelect").value = (state.mode === "dataset" ? state.datasetModel : a.model) || $("modalModelSelect").value;
  $("modalModelSelect").disabled = true;
  $("modal").classList.remove("hidden");
  $("classFilter").focus();
  refreshModalClasses();
}

function closeModal() {
  state.modalOpen = false;
  state.modalRect = null;
  state.modalSelectedClass = null;
  state.modalEditAnn = null;
  $("modalTitle").textContent = "Assign label";
  $("backgroundRow").classList.remove("hidden");
  $("modal").classList.add("hidden");
  draw();
}

async function refreshModalClasses() {
  const model = $("modalModelSelect").value;
  state.modalModel = model;
  try {
    // LR-3/LR-4: picker list = documented-excluded classes left out + short description. Falls back
    // to the full model list if the picker endpoint is unavailable (e.g. older server still running).
    let picked;
    try {
      picked = (await api.getPickerClasses(model)).classes || [];
    } catch (e) {
      picked = ((await api.getClasses(model)).classes || []).map(n => ({name: n, description: ""}));
    }
    state.modalClasses = picked.map(c => c.name);
    state.modalClassDescs = {};
    for (const c of picked) state.modalClassDescs[c.name] = c.description || "";
    renderClassList();
  } catch (e) {
    state.modalClasses = [];
    state.modalClassDescs = {};
    renderClassList();
  }
}

function renderClassList() {
  const ul = $("classList");
  ul.innerHTML = "";
  const filter = normalizeText($("classFilter").value);
  let items = state.modalClasses;
  if (filter) items = state.modalClasses.filter(c => normalizeText(c).includes(filter));

  // Always keep a valid selection in the current filtered list.
  if (items.length > 0 && (!state.modalSelectedClass || !items.includes(state.modalSelectedClass))) {
    state.modalSelectedClass = items[0];
  }
  if (items.length === 0) {
    const li = document.createElement("li");
    li.className = "classItem";
    li.textContent = "(no matches)";
    ul.appendChild(li);
    return;
  }

  for (const cls of items) {
    const li = document.createElement("li");
    li.className = "classItem" + (state.modalSelectedClass === cls ? " selected" : "");
    li.textContent = cls;
    li.dataset.cls = cls;
    const desc = (state.modalClassDescs || {})[cls];
    if (desc) {
      const sp = document.createElement("span");
      sp.className = "classDesc";
      sp.textContent = " — " + desc;
      li.appendChild(sp);
    }
    li.onclick = () => {
      state.modalSelectedClass = cls;
      renderClassList();
      $("classFilter").focus();
    };
    li.ondblclick = () => {
      state.modalSelectedClass = cls;
      onModalSave();
    };
    ul.appendChild(li);
  }
}

async function onModalSave() {
  const model = $("modalModelSelect").value;
  const cls = state.modalSelectedClass;
  const asBackground = $("backgroundCheck").checked;
  if (!model) {
    $("modalError").textContent = "Pick a model.";
    return;
  }
  if (!asBackground && !cls) {
    $("modalError").textContent = "Pick a class.";
    return;
  }
  const r = state.modalRect;
  const edit = state.modalEditAnn;
  if (edit) {
    if (!cls) { $("modalError").textContent = "Pick a class."; return; }
    try {
      if (cls !== edit.class_name) {
        if (state.mode === "dataset") {
          await api.updateDatasetAnnotation(edit.id, {class_name: cls});
        } else {
          await api.updateAnnotation(edit.id, {class_name: cls});
          state.dirty = true;
        }
      }
      closeModal();
      await refreshLists();
      draw();
    } catch (e) {
      $("modalError").textContent = e.message || String(e);
    }
    return;
  }
  try {
    if (state.mode === "dataset") {
      if (asBackground) {
        if ((state.frameAnnotations || []).length > 0) {
          $("modalError").textContent = "Please remove all annotations from current image to select it as background.";
          return;
        }
        await api.markDatasetBackground(state.datasetImageIdx);
      } else {
        await api.addDatasetAnnotation({
          image_idx: state.datasetImageIdx,
          class_name: cls,
          x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2
        });
      }
    } else {
      if (asBackground) {
        if ((state.frameAnnotations || []).length > 0) {
          $("modalError").textContent = "Please remove all annotations from current frame to select it as background.";
          return;
        }
        await api.markBackground(state.frameIdx, model);
        state.dirty = true;
      } else {
        await api.addAnnotation({
          frame_idx: state.frameIdx,
          model,
          class_name: cls,
          x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2
        });
        state.dirty = true;
      }
    }
    closeModal();
    await refreshLists();
    draw();
  } catch (e) {
    $("modalError").textContent = e.message || String(e);
    // If server cleared the workspace (e.g., after export) but UI still had an old frame,
    // reset UI so user can't keep drawing on a stale image.
    if ((e.message || "").toLowerCase().includes("no video loaded")) {
      resetWorkspaceUI("No video loaded. Load a video to continue.");
    }
  }
}

function installCanvasHandlers() {
  state.canvas.addEventListener("mousedown", (evt) => {
    if (state.mode === "video") {
      if (!state.videoLoaded) return;
      if (state.playing) stopPlayback();
    } else {
      if (!state.datasetLoaded && !state.rawLoaded) return;   // RAW browse: click-to-select only, no drawing
    }
    const xAnn = hitDeleteRect(evt);
    if (xAnn) { evt.preventDefault(); deleteAnn(xAnn); return; }
    state.dragging = true;
    const p = canvasToImage(evt.clientX, evt.clientY);
    state.dragStart = p;
    state.dragRect = {x1: p.x, y1: p.y, x2: p.x, y2: p.y};
    draw();
  });

  // Z zooms in where the mouse is; the wheel only acts while zoomed (otherwise the page scrolls as before).
  state.canvas.addEventListener("mousemove", (evt) => {
    state.mouseClient = {x: evt.clientX, y: evt.clientY};
    if (state.dragging) return;
    // Mouse in a box's top-right corner zone → that box gets an X (delete without going to the sidebar list).
    const hit = canChangeClass() ? annAtCornerZone(evtToCanvasPx(evt)) : null;
    const id = hit ? hit.id : null;
    if (id !== state.canvasHoverAnnId) { state.canvasHoverAnnId = id; draw(); }
    state.canvas.style.cursor = hitDeleteRect(evt) ? "pointer" : "";
  });
  state.canvas.addEventListener("mouseleave", () => {
    state.mouseClient = null;
    state.canvas.style.cursor = "";
    if (state.canvasHoverAnnId && !state.dragging) { state.canvasHoverAnnId = null; draw(); }
  });
  state.canvas.addEventListener("wheel", (evt) => { if (state.mouseClient) wheelZoom(evt); }, {passive: false});

  state.canvas.addEventListener("mousemove", (evt) => {
    if (!state.dragging) return;
    const p = canvasToImage(evt.clientX, evt.clientY);
    state.dragRect.x2 = p.x;
    state.dragRect.y2 = p.y;
    draw();
  });

  window.addEventListener("mouseup", (evt) => {
    if (!state.dragging) return;
    state.dragging = false;
    const p = canvasToImage(evt.clientX, evt.clientY);
    let x1 = state.dragStart.x, y1 = state.dragStart.y;
    let x2 = p.x, y2 = p.y;
    if (x2 < x1) [x1, x2] = [x2, x1];
    if (y2 < y1) [y1, y2] = [y2, y1];
    state.dragRect = null;
    if ((x2 - x1) < 4 || (y2 - y1) < 4) {
      // A click (no drag) inside a box selects it (smallest first, clicking again cycles through the overlapping
      // boxes under the cursor); on empty space it clears.
      const hit = annForClick(p);
      selectAnn(hit ? hit.id : null, true);
      return;
    }
    if (state.mode === "dataset" && !state.datasetLoaded) { draw(); return; }   // RAW browse is read-only
    openModalForRect({x1, y1, x2, y2});
  });

  window.addEventListener("resize", () => draw());
}

// ── Flag panel (MDQ-3) ─────────────────────────────────────────────────────
const FLAG_POOLS = ["glasses", "bottles", "cups", "pitchers", "shots"];
// MDQ-16c: what the RAW-browse badge says for /api/raw/annotations' raw_status.state.
const RAW_BADGE = {
  in_batch: {cls: "inBatch", text: s => `🔒 IN BATCH ${s.batch_id} — locked until the batch is applied`},
  delete:   {cls: "del",     text: () => "D · delete (archived on the next archive run) — D again = undo"},
  relabel:  {cls: "relabel", text: s => `R · relabel — ${s.comment || "(no comment)"} — R again = undo`},
  flag:     {cls: "flagged", text: s => `? · flagged for the review queue${s.comment ? " — " + s.comment : ""}`},
  model:    {cls: "model",   text: s => `MODEL · ${s.reason || "automatic flag"} — D / R / X overrides it`},
  decided:  {cls: "flagged", text: (s, f) => `decided in the review queue: ${(f && f.owner_decision) || "?"}`},
};

// Image number box next to Prev/Next shows the current position (1-based) and the total.
function updateJumpImg() {
  const inp = $("jumpImgInput");
  if (!inp) return;
  const n = state.datasetImageCount || 0;
  inp.max = String(Math.max(1, n));
  if (document.activeElement !== inp) inp.value = n ? String(state.datasetImageIdx + 1) : "";
  $("jumpImgTotal").textContent = `/ ${n}`;
}

function isTypingTarget(t) {
  if (!t || !t.tagName) return false;
  const tag = t.tagName.toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!t.isContentEditable;
}

function updateFlagBadge() {
  const el = document.getElementById("flagBadge");
  if (!el) return;
  el.className = "flagBadge";
  const raw = state.mode === "dataset" && state.rawLoaded;
  const rn = (state.mode === "dataset" && !state.rawLoaded && state.datasetLoaded) ? state.relabelNote : null;
  const pend = (state.mode === "dataset" && !state.rawLoaded && state.datasetLoaded && state.pendingTotal)
    ? `  ·  P: ${state.pendingHere || 0} here, ${state.pendingTotal} in batch (N = next image)` : "";
  if (rn) {
    el.textContent = `⚑ RELABEL — ${rn.comment || "(no comment)"}  [${rn.image_key}]${pend}`;
    el.style.display = "block";
    return;
  }
  const st = raw ? state.rawStatus : null;
  const b = st && RAW_BADGE[st.state];
  const f = raw ? state.rawFlag : null;
  const ap = st && st.applied;
  const apText = ap ? `✔ applied to RAW in ${ap.batch_id}${ap.at ? " (" + ap.at.slice(0, 10) + ")" : ""}` : "";
  if (b) {
    el.classList.add(b.cls);
    el.textContent = b.text(st, f) + (apText ? "  ·  " + apText : "");
  } else if (apText) {      // a clean image that came in through an applied relabel batch: info only
    el.classList.add("applied");
    el.textContent = apText;
  } else if (!st && f) {    // no status from the server (unreadable batch manifest): plain flag text
    el.textContent = `⚑ FLAGGED — ${f.category || (f.signal ? `${f.signal.metric}: ${f.signal.value}` : "flagged")}`
      + `${f.owner_decision ? " · owner: " + f.owner_decision : ""}${f.comment ? " — " + f.comment : ""}`;
  } else {
    el.style.display = "none";
    el.textContent = "";
    return;
  }
  el.style.display = "block";
}

// Video-frame flags: Goca may write over her own undecided flag AND over an undecided automated one.
// Anything the owner already decided on stays locked.
function flagCanSave(entry) {
  return !entry || (!entry.owner_decision && ["manual_goca", "analyzer_auto", "data4_audit"].includes(entry.source));
}

function flagIsMutable(entry) {
  return !entry || (entry.source === "manual_goca" && !entry.owner_decision);
}

// An entry the owner wrote from RAW browse (MDQ-16a): his direct D/R, or his own still-pending flag.
// Only these are undone by pressing the same key again.
function isOwnerRawAction(entry) {
  if (!entry) return false;
  if (entry.source === "manual_owner") return true;
  return entry.source === "manual_goca" && entry.flagged_by === "owner" && !entry.owner_decision;
}

function showFlagError(msg) {
  $("flagError").textContent = msg || "";
}

function renderFlagPanel() {
  const t = state.flagTarget;
  if (!t) return;
  const relabel = state.flagMode === "relabel";
  $("flagTitle").textContent = relabel ? "Relabel (R) — comment for labelers" : "Flag for the review queue (X)";
  $("flagTarget").textContent = `${t.pool} · ${t.label}`;
  $("flagPoolRow").style.display = t.kind === "frame" ? "" : "none";
  $("flagCommentLabel").textContent = relabel
    ? "Comment for labelers (optional) — Enter saves, Shift+Enter = new line"
    : "Comment (optional) — Enter saves; X with an empty comment = flag without a comment";
  $("flagHint").style.display = relabel ? "none" : "";
  const ex = state.flagExisting;
  const box = $("flagExisting");
  let editable = true;
  if (ex && t.kind === "raw") {
    const what = flagReasonText(ex);
    box.textContent = ex.source === "manual_owner" ? `Your decision: ${ex.owner_decision}${ex.comment ? " — " + ex.comment : ""}. Saving replaces it.`
      : `Already flagged by ${ex.flagged_by || ex.source}${ex.owner_decision ? ", queue decision: " + ex.owner_decision : ""} (${what}). `
        + "Saving replaces it; the earlier flag is kept and comes back if you undo (same key again).";
    box.style.display = "";
  } else if (ex) {
    const what = flagReasonText(ex);
    editable = flagCanSave(ex);
    if (flagIsMutable(ex)) {
      box.textContent = `Already flagged by you (${what}). Save to change the comment, or Unflag.`;
    } else if (editable) {
      box.textContent = `Automatically flagged by ${ex.source} (${what}). Save to replace it with your manual flag (the automatic one comes back if you Unflag).`;
    } else {
      box.textContent = `Already flagged by ${ex.source}${ex.owner_decision ? ", owner decided: " + ex.owner_decision : ""} (${what}). It can no longer be changed here.`;
    }
    box.style.display = "";
  } else {
    box.style.display = "none";
  }
  // R with an empty comment keeps the model / earlier flag comment for Goca (flag_store.set_raw_action).
  $("flagComment").placeholder = relabel
    ? (ex && ex.comment && ex.source !== "manual_owner" ? `empty = keep: ${ex.comment}` : "e.g. oznaci sve case, boks bez tanjirica")
    : "Why is this image doubtful?";
  $("flagSaveBtn").disabled = !editable;
  $("flagSaveBtn").textContent = relabel ? "Relabel (Enter)" : "Flag (Enter)";
  $("flagRemoveBtn").style.display = (t.kind === "frame" && ex && flagIsMutable(ex)) ? "" : "none";
}

function flagReasonText(ex) {
  return ex.category ? ex.category : (ex.signal ? `${ex.signal.metric}: ${ex.signal.value}` : "flagged");
}

async function loadFlagExisting() {
  const t = state.flagTarget;
  state.flagExisting = null;
  showFlagError("");
  try {
    if (t.kind === "frame") {
      const res = await api.frameFlagGet(t.pool, t.frameIdx);
      state.flagExisting = res.entry || null;
      if (state.flagExisting && flagIsMutable(state.flagExisting)) $("flagComment").value = state.flagExisting.comment || "";
    } else {
      state.flagExisting = state.rawFlag || null;
    }
  } catch (e) {
    showFlagError(e.message || String(e));
  }
  renderFlagPanel();
}

// mode: "flag" (X, RAW or video frame) | "relabel" (R, RAW only)
async function openFlagPanel(mode) {
  if (state.flagPanelOpen || state.modalOpen) return;
  if (!state.config || !state.config.flagging_available) {
    setStatus("Flagging is not available on this machine (it needs the server's raw_review folder).");
    return;
  }
  let target = null;
  if (state.mode === "dataset" && state.rawLoaded) {
    if (!state.rawImageKey) { setStatus("Nothing to flag: no RAW image is loaded."); return; }
    target = {kind: "raw", pool: String(state.datasetModel || "").toLowerCase(),
              imageKey: state.rawImageKey, label: state.rawImageKey};
  } else if (state.mode === "video" && state.videoLoaded) {
    stopPlayback();
    mode = "flag";
    const fa = state.frameAnnotations || [];
    const fromAnn = fa.length ? String(fa[fa.length - 1].model || "").toLowerCase() : "";
    const fromSel = String($("modelSelect").value || "").toLowerCase();
    const pool = [fromAnn, state.lastFlagPool, fromSel].find(p => FLAG_POOLS.includes(p)) || FLAG_POOLS[0];
    target = {kind: "frame", pool, frameIdx: state.frameIdx,
              label: `${state.videoName} · frame ${state.frameIdx + 1}`};
  } else {
    setStatus("Flagging works on RAW images (Dataset Fixer → Load raw) and on a loaded video frame.");
    return;
  }
  state.flagMode = mode === "relabel" ? "relabel" : "flag";
  state.flagTarget = target;
  state.flagExisting = null;
  $("flagComment").value = "";
  $("flagPoolSelect").value = target.pool;
  showFlagError("");
  state.flagPanelOpen = true;
  $("flagPanel").classList.remove("hidden");
  renderFlagPanel();
  await loadFlagExisting();
  if (state.flagPanelOpen) $("flagComment").focus();
}

function closeFlagPanel() {
  state.flagPanelOpen = false;
  state.flagTarget = null;
  state.flagExisting = null;
  const panel = document.getElementById("flagPanel");
  if (panel) panel.classList.add("hidden");
}

// MDQ-16c: one owner action on the current RAW image through /api/raw/action. Updates the badge only
// if the user is still on the same image.
async function rawAction(action, comment) {
  const key = state.rawImageKey;
  const pool = String(state.datasetModel || "").toLowerCase();
  const res = await api.rawAction(key, pool, action, comment || "");
  if (state.rawImageKey === key) {
    state.rawFlag = res.entry || null;
    state.rawStatus = res.raw_status || null;
    updateFlagBadge();
  }
  return res;
}

// D / R / X in RAW browse. kind: "approve_delete" | "relabel" | "flag".
// The same key on the owner's own action undoes it (stays on the image); otherwise D saves at once and
// R / X open the comment panel. Every save moves on to the next image.
async function ownerRawKey(kind) {
  if (!state.config || !state.config.flagging_available) {
    setStatus("Flagging is not available on this machine (it needs the server's raw_review folder).");
    return;
  }
  const key = state.rawImageKey;
  if (!key) { setStatus("No RAW image is loaded."); return; }
  const st = state.rawStatus;
  if (st && st.locked) {
    setStatus(`Locked: ${key} is in open relabel batch ${st.batch_id} — change it there or after apply.`);
    return;
  }
  const f = state.rawFlag;
  const current = isOwnerRawAction(f) ? (f.owner_decision || "flag") : null;
  if (current === kind) {
    try {
      const res = await rawAction(null);
      setStatus(`Undone: ${key}` + (res.entry ? ` (the earlier ${res.entry.flagged_by || res.entry.source} flag is back)` : ""));
    } catch (e) {
      setStatus(`Undo failed: ${e.message || e}`);
    }
    return;
  }
  if (kind === "approve_delete") {
    try {
      await rawAction("approve_delete");
    } catch (e) {
      setStatus(`D failed: ${e.message || e}`);
      return;
    }
    await renderRawImage(state.datasetImageIdx + 1);
    setStatus(`D (delete): ${key}`);
    return;
  }
  await openFlagPanel(kind === "relabel" ? "relabel" : "flag");
}

// `opts.comment` overrides the comment field (X X = flag without a comment).
async function saveFlag(opts) {
  const t = state.flagTarget;
  if (!t) return;
  const comment = (opts && opts.comment !== undefined) ? opts.comment : $("flagComment").value;
  try {
    if (t.kind === "raw") {
      const action = state.flagMode === "relabel" ? "relabel" : "flag";
      await rawAction(action, comment);
      closeFlagPanel();
      await renderRawImage(state.datasetImageIdx + 1);
      setStatus(`${action === "relabel" ? "R (relabel)" : "Flagged"}: ${t.label}`);
    } else {
      if (!flagCanSave(state.flagExisting)) return;
      await api.frameFlagSet(t.pool, t.frameIdx, "flag", comment);
      state.lastFlagPool = t.pool;
      closeFlagPanel();
      setStatus(`Flagged: ${t.label}`);
    }
  } catch (e) {
    showFlagError(e.message || String(e));
  }
}

// Video-frame flags only; a RAW action is undone with the same key.
async function removeFlag() {
  const t = state.flagTarget;
  if (!t || t.kind !== "frame" || !state.flagExisting || !flagIsMutable(state.flagExisting)) return;
  try {
    await api.frameFlagRemove(t.pool, t.frameIdx);
    closeFlagPanel();
    setStatus(`Unflagged: ${t.label}`);
  } catch (e) {
    showFlagError(e.message || String(e));
  }
}

function installFlagPanel() {
  const ps = $("flagPoolSelect");
  ps.innerHTML = "";
  for (const p of FLAG_POOLS) {
    const o = document.createElement("option");
    o.value = p;
    o.textContent = p;
    ps.appendChild(o);
  }
  ps.onchange = async () => {
    if (!state.flagTarget || state.flagTarget.kind !== "frame") return;
    state.flagTarget.pool = ps.value;
    $("flagComment").value = "";
    await loadFlagExisting();
  };
  $("flagSaveBtn").onclick = () => saveFlag();
  $("flagRemoveBtn").onclick = removeFlag;
  $("flagCancelBtn").onclick = closeFlagPanel;
}

// ---------------- Owner review queue (MDQ-6) — viewer layout ----------------
// Every flagged image from every pool's sidecar (manual_goca / analyzer_auto / data4_audit) in
// one list. A verdict only writes owner_decision into the same sidecar entry; nothing under RAW
// is touched here (moving approved images out of RAW is the separate archive script).
//
// Layout (Dataset-Fixer style): narrow virtualized list on the left (orientation only), ONE big
// image with its bboxes in the middle, comment / reason / decision buttons under it. Decisions are
// made on the big image: arrows = prev/next, K = keep, D = approve delete, R = relabel.
//
// Invariants worth not breaking:
//  * `review.view` (the filtered+sorted array) is rebuilt ONLY on open / Refresh / filter change,
//    so an item that just got a decision stays put in the list instead of jumping away.
//  * A decision touches ONE list row (updateReviewRow), never the whole list.
//  * Bboxes are cleared the instant the current item changes and drawn only from the onload of
//    the NEW image, guarded by review.token, so a late onload of a previous image can't leave a ghost.

const review = {
  open: false, items: [], pools: {}, view: [], idx: -1, token: 0,
  busy: new Set(), metrics: new Map(), fullRes: false,
  rows: new Map(),   // view index -> row element (only the virtualized window)
  ro: null,
  showRoi: true,             // camera crop zone overlay (O)
  roiReq: new Map(),         // image_key -> in-flight/finished /api/cameras/roi promise
  roiData: new Map(),        // image_key -> resolved /api/cameras/roi response
};
// A relabel batch is only ever saved in place (apply_relabel.py reads that folder); hide the duplicate save.
function updateSaveButtons() {
  const b = document.getElementById("saveFixedBtn");
  if (b) b.style.display = state.datasetRelabel ? "none" : "";
}

const REVIEW_DECISION_LABELS = {approve_delete: "Approved delete", keep: "Keep", relabel: "Relabel"};
const REVIEW_ROW_H = 64;          // px, fixed so the list can be windowed by arithmetic
const REVIEW_WINDOW_PAD = 40;     // extra rows rendered above/below the visible ones
const REVIEW_MAIN_W = 1600;       // px, big-image width requested from /api/review/image
const REVIEW_THUMB_W = 160;       // px, side-list thumbnail width
// MDQ-7: per-image comparison metrics. Fetched on request (button click), one image at a
// time, cached per image for the life of the panel — never fetched for the whole queue at once.
const METRIC_BADGE_LABEL = {normal: "normal", moderate: "moderate", large: "large deviation"};

function reviewKey(it) { return `${it.pool}::${it.image_key}`; }

function reviewImgUrl(it, w, full) {
  const base = `/api/review/image?pool=${encodeURIComponent(it.pool)}&image_key=${encodeURIComponent(it.image_key)}`;
  return full ? `${base}&thumb=0` : `${base}&w=${w}`;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

async function openReviewPanel() {
  if (!state.config || !state.config.flagging_available) {
    setStatus("The review queue is not available on this machine (it needs the server's raw_review folder).");
    return;
  }
  review.open = true;
  $("reviewPanel").classList.remove("hidden");
  await loadReviewQueue();
}

function closeReviewPanel() {
  review.open = false;
  setPeek(false);
  $("reviewPanel").classList.add("hidden");
  review.token++;                       // orphan any in-flight image load
  clearReviewBoxes();
  clearReviewRoi();
  const img = $("reviewMainImg");
  img.onload = img.onerror = null;
  img.removeAttribute("src");
  syncFixerZone();                      // the Fixer zone bar follows the shared preference
}

async function loadReviewQueue() {
  review.roiReq.clear();                // Refresh also re-reads cameras.yaml
  review.roiData.clear();
  $("reviewErrors").textContent = "";
  $("reviewList").innerHTML = "";
  review.rows.clear();
  $("reviewCounter").textContent = "Loading…";
  let data;
  try {
    const r = await fetch("/api/review/queue");
    data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  } catch (e) {
    $("reviewErrors").textContent = `Could not load the review queue: ${e.message}`;
    $("reviewCounter").textContent = "";
    return;
  }
  review.items = data.items || [];
  review.pools = data.pools || {};
  const errs = Object.entries(review.pools).filter(([, v]) => v.error).map(([p, v]) => `${p}: ${v.error}`);
  $("reviewErrors").textContent = errs.length ? `Unreadable sidecar (not shown, not modified) — ${errs.join(" | ")}` : "";
  fillReviewFilter("reviewSourceFilter", data.sources || [], "All sources");
  fillReviewFilter("reviewPoolFilter", Object.keys(review.pools).filter(p => review.pools[p].count > 0), "All pools");
  rebuildReviewView(null);
}

function fillReviewFilter(id, values, allLabel) {
  const sel = $(id);
  const prev = sel.value;
  sel.innerHTML = "";
  const all = document.createElement("option");
  all.value = ""; all.textContent = allLabel;
  sel.appendChild(all);
  for (const v of values) {
    const o = document.createElement("option");
    o.value = v; o.textContent = v || "(no source)";
    sel.appendChild(o);
  }
  if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
}

function filteredReviewItems() {
  const src = $("reviewSourceFilter").value;
  const pool = $("reviewPoolFilter").value;
  const dec = $("reviewDecisionFilter").value;
  const sort = $("reviewSort").value;
  const items = review.items.filter(it => {
    const d = it.entry.owner_decision || null;
    if (src && (it.entry.source || "") !== src) return false;
    if (pool && it.pool !== pool) return false;
    if (dec === "pending" && d !== null) return false;
    if ((dec === "approve_delete" || dec === "keep" || dec === "relabel") && d !== dec) return false;
    return true;
  });
  const at = it => it.entry.flagged_at || "";
  const cmp = {
    newest: (a, b) => at(b).localeCompare(at(a)),
    oldest: (a, b) => at(a).localeCompare(at(b)),
    source: (a, b) => (a.entry.source || "").localeCompare(b.entry.source || "") || at(b).localeCompare(at(a)),
    class:  (a, b) => a.pool.localeCompare(b.pool) || a.image_key.localeCompare(b.image_key),
  }[sort] || (() => 0);
  return items.sort(cmp);
}

// Recompute the filtered list and (re)build the side list. Called on open / Refresh / filter
// change ONLY. `keepKey` = try to stay on that item if it is still in the new view.
function rebuildReviewView(keepKey) {
  const cur = review.view[review.idx];
  if (keepKey === undefined) keepKey = cur ? reviewKey(cur) : null;
  review.view = filteredReviewItems();
  let idx = keepKey ? review.view.findIndex(it => reviewKey(it) === keepKey) : -1;
  if (idx < 0) idx = review.view.length ? 0 : -1;
  const list = $("reviewList");
  list.innerHTML = "";
  review.rows.clear();
  const spacer = el("div", "reviewListSpacer");
  spacer.style.height = `${review.view.length * REVIEW_ROW_H}px`;
  list.appendChild(spacer);
  list.scrollTop = 0;
  if (!review.view.length) {
    const e = el("div", "reviewEmpty", review.items.length ? "Nothing matches these filters." : "No flagged images yet.");
    list.appendChild(e);
  }
  review.idx = -2;                      // force showReviewItem to treat it as a change
  showReviewItem(idx, {scrollList: true});
  renderReviewWindow();
}

function updateReviewCounter() {
  const n = review.view.length;
  const pending = review.items.filter(it => !it.entry.owner_decision).length;
  $("reviewCounter").textContent = n ? `${review.idx + 1} / ${n}` : "0 / 0";
  $("reviewCounts").textContent = `${pending} pending · ${review.items.length} flagged total`;
}

// ---- side list: fixed-height rows, only a window of them exists in the DOM ----
function renderReviewWindow() {
  const list = $("reviewList");
  const n = review.view.length;
  if (!n) return;
  const first = Math.max(0, Math.floor(list.scrollTop / REVIEW_ROW_H) - REVIEW_WINDOW_PAD);
  const last = Math.min(n - 1, Math.ceil((list.scrollTop + list.clientHeight) / REVIEW_ROW_H) + REVIEW_WINDOW_PAD);
  for (const [i, row] of review.rows) {
    if (i < first || i > last) { row.remove(); review.rows.delete(i); }
  }
  for (let i = first; i <= last; i++) {
    if (review.rows.has(i)) continue;
    const row = renderReviewRow(review.view[i], i);
    list.appendChild(row);
    review.rows.set(i, row);
  }
}

function reviewRowClass(it, i) {
  const d = it.entry.owner_decision || "pending";
  return `reviewRow dec-${d}` + (i === review.idx ? " current" : "");
}

function renderReviewRow(it, i) {
  const row = el("div", reviewRowClass(it, i));
  row.style.top = `${i * REVIEW_ROW_H}px`;
  row.style.height = `${REVIEW_ROW_H}px`;
  const th = el("div", "reviewRowThumb");
  if (it.raw_exists) {
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = "";
    img.src = reviewImgUrl(it, REVIEW_THUMB_W, false);
    th.appendChild(img);
  } else {
    th.textContent = "—";
  }
  row.appendChild(th);
  const txt = el("div", "reviewRowText");
  txt.appendChild(el("div", "reviewRowClass", it.class_name || "(forward frame)"));
  const sub = el("div", "reviewRowSub");
  sub.appendChild(el("span", `reviewSource src-${it.entry.source || "none"}`, it.entry.source || "no source"));
  sub.appendChild(document.createTextNode(it.pool));
  txt.appendChild(sub);
  row.appendChild(txt);
  row.onclick = () => showReviewItem(i, {scrollList: false});
  return row;
}

// Touch ONE row after a decision (class colour + nothing else). No list rebuild.
function updateReviewRow(it) {
  const i = review.view.indexOf(it);
  const row = review.rows.get(i);
  if (row) row.className = reviewRowClass(it, i);
}

function scrollReviewListTo(i) {
  const list = $("reviewList");
  const top = i * REVIEW_ROW_H, bottom = top + REVIEW_ROW_H;
  if (top < list.scrollTop) list.scrollTop = top;
  else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
}

// ---- big image + bboxes ----
function clearReviewBoxes() {
  $("reviewStage").querySelectorAll(".reviewBox").forEach(n => n.remove());
}

// Successor of renderBoxesOverImage for the viewer: scales by the image's own naturalWidth /
// naturalHeight inside the object-fit:contain letterbox of the stage. Always clears first.
// Where the image actually sits inside the stage (object-fit: contain letterbox), or null.
function reviewLetterbox() {
  const stage = $("reviewStage"), img = $("reviewMainImg");
  if (!img.naturalWidth || !img.naturalHeight) return null;
  const W = stage.clientWidth, H = stage.clientHeight;
  const s = Math.min(W / img.naturalWidth, H / img.naturalHeight);
  const dw = img.naturalWidth * s, dh = img.naturalHeight * s;
  return {ox: (W - dw) / 2, oy: (H - dh) / 2, dw, dh};
}

function drawReviewBoxes(it) {
  const stage = $("reviewStage");
  clearReviewBoxes();
  const lb = reviewLetterbox();
  if (!lb) return;
  const {ox, oy, dw, dh} = lb;
  for (const b of it.boxes || []) {
    const bx = el("div", "reviewBox");
    bx.style.left = `${ox + (b.xc - b.w / 2) * dw}px`;
    bx.style.top = `${oy + (b.yc - b.h / 2) * dh}px`;
    bx.style.width = `${b.w * dw}px`;
    bx.style.height = `${b.h * dh}px`;
    bx.appendChild(el("span", null, b.class_name));
    stage.appendChild(bx);
  }
}

// ---- camera crop zone overlay ----
// GET /api/cameras/roi gives, for the camera in the file name, the normalized crop rectangle that
// training crops every image to (production: same +20 px) and the bar/pickup polygons. Drawn like
// the bboxes: cleared the instant the item changes, drawn only once the NEW image has loaded AND
// the zone for that same item has arrived (review.token guards both), redrawn on stage resize.
function fetchReviewRoi(it) {
  const k = it.image_key;
  let p = review.roiReq.get(k);
  if (!p) {
    p = fetch(`/api/cameras/roi?image_key=${encodeURIComponent(k)}`)
      .then(async r => {
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        return d;
      })
      .catch(e => {
        review.roiReq.delete(k);        // a failed request is retried next time, not cached
        return {status: "unknown", camera: "unknown", reason: `could not load the zone: ${e.message}`, failed: true};
      })
      .then(d => { review.roiData.set(k, d); return d; });   // a failure is shown now and refetched next time
    review.roiReq.set(k, p);
  }
  return p;
}

function clearReviewRoi() {
  const svg = $("reviewRoiSvg");
  svg.innerHTML = "";
  svg.style.display = "none";
  $("reviewRoiBadge").classList.add("hidden");
}

function reviewImageReady() {
  const img = $("reviewMainImg");
  return img.complete && img.naturalWidth > 0 && !$("reviewStage").classList.contains("loading");
}

function svgEl(tag, attrs) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

function drawReviewRoi(it) {
  clearReviewRoi();
  if (!review.showRoi || !it || !it.raw_exists) return;
  const d = review.roiData.get(it.image_key);
  if (!d) return;                       // zone not here yet: its fetch callback draws it
  if (d.status !== "ok") {
    const b = $("reviewRoiBadge");
    b.textContent = `Camera unknown — crop zone not shown (${d.reason || "no data"})`;
    b.classList.remove("hidden");
    return;
  }
  const lb = reviewLetterbox();
  if (!lb) return;
  const {ox, oy, dw, dh} = lb;
  const svg = $("reviewRoiSvg");
  Object.assign(svg.style, {display: "block", left: `${ox}px`, top: `${oy}px`, width: `${dw}px`, height: `${dh}px`});
  roiShapes(svg, d, dw, dh);
}

// The zone shapes (dimmed outside, bar/pickup polygons, dashed crop rectangle) in a dw x dh box.
// Shared by the review viewer and the Dataset Fixer zone layer.
function roiShapes(svg, d, dw, dh) {
  svg.setAttribute("viewBox", `0 0 ${dw} ${dh}`);
  const c = d.crop_rect;
  const x0 = c.x0 * dw, y0 = c.y0 * dh, x1 = c.x1 * dw, y1 = c.y1 * dh;
  // everything outside the crop rectangle, dimmed (even-odd: outer frame minus the rectangle)
  svg.appendChild(svgEl("path", {
    d: `M0 0H${dw}V${dh}H0Z M${x0} ${y0}H${x1}V${y1}H${x0}Z`,
    "fill-rule": "evenodd", fill: "rgba(0,0,0,0.45)",
  }));
  const poly = (pts, color) => {
    if (!pts || !pts.length) return;
    svg.appendChild(svgEl("polygon", {
      points: pts.map(p => `${p[0] * dw},${p[1] * dh}`).join(" "),
      fill: "none", stroke: color, "stroke-width": 1.5, "stroke-opacity": 0.9,
    }));
  };
  poly(d.bar_roi, "#4ade80");
  poly(d.pickup_roi, "#fb923c");
  svg.appendChild(svgEl("rect", {
    x: x0, y: y0, width: x1 - x0, height: y1 - y0,
    fill: "none", stroke: "#f8fafc", "stroke-width": 2, "stroke-dasharray": "10 6",
  }));
}

function renderReviewRoiLegend(it) {
  const lg = $("reviewRoiLegend");
  lg.innerHTML = "";
  $("reviewRoiBtn").textContent = review.showRoi ? "Zones: on (O)" : "Zones: off (O)";
  if (!it || !it.raw_exists) return;
  fillRoiLegend(lg, review.roiData.get(it.image_key));
}

// Legend body for a zone datum (also used by the Dataset Fixer zone bar).
function fillRoiLegend(lg, d) {
  if (!review.showRoi) { lg.appendChild(el("span", null, "Crop zone hidden")); return; }
  if (!d) { lg.appendChild(el("span", null, "Camera: …")); return; }
  if (d.status !== "ok") {
    const w = el("span", "warn", `Camera unknown — crop zone cannot be shown`);
    w.title = d.reason || "";
    lg.appendChild(w);
    if (d.reason) lg.appendChild(el("span", null, d.reason));
    return;
  }
  lg.appendChild(el("span", "cam", `Camera: ${d.camera}`));
  const item = (cls, text) => { const s = el("span"); s.appendChild(el("span", `roiSwatch ${cls}`)); s.appendChild(document.createTextNode(text)); return s; };
  lg.appendChild(item("crop", "crop rectangle (training; production +20 px)"));
  lg.appendChild(item("dim", "outside"));
  lg.appendChild(item("bar", "bar_roi"));
  lg.appendChild(item("pickup", "pickup_roi"));
  lg.appendChild(el("span", "note", "Van isečenog pravougaonika objekti ne ulaze u trening ni u produkciju"));
}

function toggleReviewRoi() {
  review.showRoi = !review.showRoi;
  const it = review.view[review.idx];
  renderReviewRoiLegend(it);
  if (it && reviewImageReady()) drawReviewRoi(it); else clearReviewRoi();
}

function preloadReviewImage(i) {
  const it = review.view[i];
  if (it && it.raw_exists) new Image().src = reviewImgUrl(it, REVIEW_MAIN_W, review.fullRes);
}

function showReviewItem(i, opts) {
  const n = review.view.length;
  if (n && i >= 0) i = Math.min(i, n - 1);
  const prevIdx = review.idx;
  review.idx = n ? i : -1;
  const token = ++review.token;         // any onload from an earlier item is now stale
  const stage = $("reviewStage"), img = $("reviewMainImg");
  clearReviewBoxes();                   // no ghost, even for the frames before the new image is ready
  clearReviewRoi();
  img.onload = img.onerror = null;

  // side-list highlight (only the two touched rows) + keep the current row on screen
  if (prevIdx >= 0) { const r = review.rows.get(prevIdx); if (r) r.classList.remove("current"); }
  if (opts && opts.scrollList && review.idx >= 0) scrollReviewListTo(review.idx);
  if (review.idx >= 0) {
    if (!(opts && opts.scrollList)) { /* click in the list: row is already visible */ }
    else renderReviewWindow();
    const r = review.rows.get(review.idx); if (r) r.classList.add("current");
  }
  updateReviewCounter();

  const it = review.view[review.idx];
  $("reviewNote").textContent = "";
  if (!it) {
    img.removeAttribute("src");
    stage.classList.remove("loading");
    renderReviewInfo(null);
    renderReviewRoiLegend(null);
    return;
  }
  renderReviewInfo(it);
  renderReviewRoiLegend(it);
  if (!it.raw_exists) {
    img.removeAttribute("src");
    stage.classList.remove("loading");
    $("reviewNote").textContent = it.is_forward
      ? `Video frame flagged while labeling — not in RAW yet.\n${it.entry.video || "?"} · frame ${it.entry.frame_idx != null ? it.entry.frame_idx + 1 : "?"}`
      : "RAW image not found (moved or already archived).";
    return;
  }
  stage.classList.add("loading");
  const key = reviewKey(it);
  img.onload = () => {
    if (token !== review.token || key !== reviewKey(review.view[review.idx] || {pool: "", image_key: ""})) return;
    stage.classList.remove("loading");
    drawReviewBoxes(it);
    drawReviewRoi(it);
  };
  img.onerror = () => {
    if (token !== review.token) return;
    stage.classList.remove("loading");
    $("reviewNote").textContent = "Could not load this image.";
  };
  fetchReviewRoi(it).then(() => {
    if (token !== review.token) return;   // item changed meanwhile: the new item draws its own zone
    renderReviewRoiLegend(it);
    if (reviewImageReady()) drawReviewRoi(it);
  });
  img.src = reviewImgUrl(it, REVIEW_MAIN_W, review.fullRes);
  if (img.complete && img.naturalWidth) img.onload();   // already-cached image: don't depend on a load event that may not fire
  preloadReviewImage(review.idx + 1);
  preloadReviewImage(review.idx - 1);
}

function stepReview(delta) {
  if (!review.view.length) return;
  const j = review.idx + delta;
  if (j < 0 || j >= review.view.length) return;
  showReviewItem(j, {scrollList: true});
}

// ---- info panel: class/pool, source, FULL comment, short reason, buttons, metrics ----
function reviewReasonParts(it) {
  // describe_reason() appends the comment as ` — “comment”`; the comment gets its own big block,
  // so strip it here and shorten what is left (full text stays in the tooltip).
  let r = it.reason || "";
  const c = (it.entry.comment || "").trim();
  const tail = c ? `“${c}”` : "";
  if (tail && r.endsWith(tail)) r = r.slice(0, r.length - tail.length).replace(/\s*—\s*$/, "");
  const short = r.split(" (")[0];
  return {short: short.length > 110 ? short.slice(0, 107) + "…" : short, full: it.reason || ""};
}

function renderReviewInfo(it) {
  const info = $("reviewInfo");
  info.innerHTML = "";
  if (!it) return;
  const entry = it.entry;
  const decision = entry.owner_decision || null;

  const left = el("div", "reviewInfoLeft");
  const where = el("div", "reviewWhere");
  where.appendChild(el("span", `reviewSource src-${entry.source || "none"}`, entry.source || "no source"));
  where.appendChild(document.createTextNode(`${it.pool} · ${it.class_name || "(forward frame)"}`));
  left.appendChild(where);
  left.appendChild(el("div", "reviewFile", it.filename));
  const cm = (entry.comment || "").trim();
  left.appendChild(cm ? el("div", "reviewComment", cm) : el("div", "reviewComment empty", "(no comment)"));
  if (it.reason_missing) {
    left.appendChild(el("div", "reviewReason missing", "No reason recorded — invalid flag entry (neither category nor signal)"));
  } else {
    const rp = reviewReasonParts(it);
    const r = el("div", "reviewReason", rp.short);
    r.title = rp.full;
    left.appendChild(r);
  }
  if (it.is_forward && (entry.annotation_classes || []).length) {
    left.appendChild(el("div", "reviewMeta", `Labeled as: ${entry.annotation_classes.join(", ")}`));
  }
  if (entry.replaced_auto) {
    const ra = entry.replaced_auto;
    const m = el("div", "reviewMeta", `Replaced an automatic ${ra.source} flag${ra.signal ? ` (${ra.signal.metric}: ${ra.signal.value})` : ""}`);
    m.title = JSON.stringify(ra);
    left.appendChild(m);
  }
  left.appendChild(el("div", "reviewMeta", `Flagged ${entry.flagged_at || "?"} by ${entry.flagged_by || "?"}`));
  left.appendChild(el("div", "reviewDecision",
    decision ? `Decision: ${REVIEW_DECISION_LABELS[decision] || decision} (${entry.owner_decision_at || ""})` : "Decision: pending"));
  if (decision === "relabel" && entry.relabel_snapshot) {
    const rs = entry.relabel_snapshot;
    const m = el("div", "reviewMeta", `Original recorded: image ${String(rs.image_sha256 || "").slice(0, 10)}…, label ${rs.label_sha256 ? rs.label_sha256.slice(0, 10) + "…" : "(none)"}`);
    m.title = JSON.stringify(rs);
    left.appendChild(m);
  }
  info.appendChild(left);

  const right = el("div", "reviewInfoRight");
  const actions = el("div", "reviewActions");
  const busy = review.busy.has(reviewKey(it));
  const mk = (label, value, activeCls, hint) => {
    const b = el("button", "btn" + (decision === value && activeCls ? ` ${activeCls}` : ""), label);
    b.disabled = busy || decision === value;
    b.title = hint || "";
    b.onclick = () => { b.blur(); setReviewDecision(it, value); };
    return b;
  };
  actions.appendChild(mk("Approve delete (D)", "approve_delete", "active-delete", "Approve deleting this image from RAW (D)"));
  actions.appendChild(mk("Keep (K)", "keep", "active-keep", "Keep this image (K)"));
  actions.appendChild(mk("Relabel (R)", "relabel", "active-relabel", "Keep the image, but its RAW label must be corrected (R). The flag comment says what to fix."));
  if (decision) actions.appendChild(mk("Undo", null, null, "Clear the decision"));
  right.appendChild(actions);
  const fr = el("button", "btn reviewFullResBtn", review.fullRes ? "Full res: on" : "Full res: off");
  fr.title = "Load the original-resolution image instead of the 1600 px one";
  fr.onclick = () => { fr.blur(); review.fullRes = !review.fullRes; showReviewItem(review.idx, {scrollList: false}); };
  right.appendChild(fr);
  right.appendChild(renderMetricsSection(it));
  info.appendChild(right);
}

// One decision: POST as before, patch ONE row, then move on to the next item. The list is NOT
// rebuilt and the decided item stays in it (marked) until a filter change / Refresh.
async function setReviewDecision(it, decision) {
  const k = reviewKey(it);
  if (review.busy.has(k)) return;
  if (decision !== null && it.entry.owner_decision === decision) {   // already decided this way: no re-write, just move on
    if (review.view[review.idx] === it) stepReview(1);
    return;
  }
  review.busy.add(k);
  if (review.view[review.idx] === it) renderReviewInfo(it);   // disable buttons while in flight
  let ok = false;
  try {
    const r = await fetch("/api/review/decision", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({pool: it.pool, image_key: it.image_key, decision}),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    it.entry = data.entry;
    ok = true;
    $("reviewErrors").textContent = "";
  } catch (e) {
    $("reviewErrors").textContent = `Could not save the decision for ${it.pool}/${it.image_key}: ${e.message}`;
  } finally {
    review.busy.delete(k);
  }
  updateReviewRow(it);
  updateReviewCounter();
  const stillHere = review.view[review.idx] === it;
  if (ok && stillHere && decision !== null && review.idx < review.view.length - 1) {
    stepReview(1);                      // auto-advance (not after Undo, not past the last item)
  } else if (stillHere) {
    renderReviewInfo(it);
  }
}

// MDQ-7: review queue per-image comparison metrics — bbox area/aspect ratio, hue/saturation,
// embedding distance from the class centroid, each as a badge (normal/moderate/large deviation)
// PLUS the raw number next to it (never a bare badge). Fetched on click, one image at a time,
// never for the whole queue — mutates just this image's own metrics container.

function renderMetricsSection(it) {
  const wrap = el("div", "reviewMetrics");
  const cached = review.metrics.get(reviewKey(it));
  if (cached === undefined) {
    const btn = el("button", "btn reviewMetricsBtn", "Show metrics");
    btn.onclick = () => { btn.blur(); loadMetricsForCard(it, wrap); };
    wrap.appendChild(btn);
  } else if (cached === "loading") {
    wrap.appendChild(el("div", "reviewMetricsNote", "Loading metrics…"));
  } else {
    fillMetricsGrid(wrap, cached);
  }
  return wrap;
}

async function loadMetricsForCard(it, wrap) {
  const k = reviewKey(it);
  review.metrics.set(k, "loading");
  wrap.innerHTML = "";
  wrap.appendChild(el("div", "reviewMetricsNote", "Loading metrics…"));
  let data;
  try {
    const r = await fetch(`/api/review/metrics?pool=${encodeURIComponent(it.pool)}&image_key=${encodeURIComponent(it.image_key)}`);
    data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
  } catch (e) {
    review.metrics.delete(k);
    wrap.innerHTML = "";
    wrap.appendChild(el("div", "reviewMetricsNote", `Could not load metrics: ${e.message}`));
    return;
  }
  review.metrics.set(k, data);
  wrap.innerHTML = "";
  fillMetricsGrid(wrap, data);
}

function metricRow(label, m, fmt) {
  const row = el("div", "reviewMetricRow");
  row.appendChild(el("span", "reviewMetricLabel", label));
  if (!m) {
    row.appendChild(el("span", "reviewMetricValue", "n/a"));
    return row;
  }
  row.appendChild(el("span", "reviewMetricValue", fmt(m.value)));
  row.appendChild(el("span", `metricBadge ${m.badge}`, METRIC_BADGE_LABEL[m.badge] || m.badge));
  return row;
}

function fillMetricsGrid(wrap, data) {
  if (!data.available) {
    wrap.appendChild(el("div", "reviewMetricsNote", data.reason || "Metrics not available for this image."));
    return;
  }
  wrap.appendChild(metricRow("Box area ratio", data.bbox_area_ratio, v => v.toFixed(4)));
  wrap.appendChild(metricRow("Box aspect ratio", data.bbox_aspect_ratio, v => v.toFixed(3)));
  wrap.appendChild(metricRow("Hue", data.hue, v => `${v.toFixed(1)}°`));
  wrap.appendChild(metricRow("Saturation", data.saturation, v => v.toFixed(1)));
  if (data.embedding_distance) {
    wrap.appendChild(metricRow("Embedding distance", data.embedding_distance, v => v.toFixed(4)));
  } else {
    const row = el("div", "reviewMetricRow");
    row.appendChild(el("span", "reviewMetricLabel", "Embedding distance"));
    row.appendChild(el("span", "reviewMetricValue", data.embedding_error || "n/a"));
    wrap.appendChild(row);
  }
}

function installReviewPanel() {
  $("reviewQueueBtn").onclick = openReviewPanel;
  $("reviewCloseBtn").onclick = closeReviewPanel;
  $("reviewRefreshBtn").onclick = loadReviewQueue;
  for (const id of ["reviewSourceFilter", "reviewPoolFilter", "reviewDecisionFilter", "reviewSort"]) {
    $(id).onchange = () => { $(id).blur(); rebuildReviewView(); };   // blur: arrows must page, not change the select
  }
  $("reviewList").addEventListener("scroll", renderReviewWindow, {passive: true});
  $("reviewPrevBtn").onclick = () => stepReview(-1);
  $("reviewNextBtn").onclick = () => stepReview(1);
  $("reviewRoiBtn").onclick = () => { $("reviewRoiBtn").blur(); toggleReviewRoi(); };
  // Recompute bbox placement whenever the stage changes size (window resize, layout shifts).
  review.ro = new ResizeObserver(() => {
    const it = review.view[review.idx];
    const img = $("reviewMainImg");
    if (review.open && it && img.complete && img.naturalWidth) { drawReviewBoxes(it); drawReviewRoi(it); }
  });
  review.ro.observe($("reviewStage"));
}

// ---------------- B = peek (hold to hide the bbox overlays) ----------------
// While B is held the boxes are hidden (review viewer: CSS on the stage, the boxes stay in the DOM so
// image changes need no extra bookkeeping; canvas: draw() skips the annotations and the hint box) and
// nothing is editable with the mouse (capture-phase guard, see installPeek): no draw/click/delete/class change on the canvas or in the box
// lists, so a hidden box can't be moved or removed by accident. The zone layers are not touched.
// Released on keyup, on window blur / tab hidden, and on mode change. Not active in Background mode,
// where B already means "background".
const PEEK_LOCKED = "#canvas, #currentList, #globalList";

function setPeek(on) {
  on = !!on;
  if (on === !!state.peek) return;
  state.peek = on;
  document.body.classList.toggle("peeking", on);
  $("reviewStage").classList.toggle("peek", on);
  $("reviewPeekBadge").classList.toggle("hidden", !(on && review.open));
  $("peekBadge").classList.toggle("hidden", !(on && !review.open));
  if (on && state.dragging) { state.dragging = false; state.dragRect = null; }   // a half-drawn box is dropped, not saved
  if (!review.open) draw();
}

function installPeek() {
  window.addEventListener("keyup", (e) => { if (e.key === "b" || e.key === "B") setPeek(false); });
  window.addEventListener("blur", () => setPeek(false));
  document.addEventListener("visibilitychange", () => { if (document.hidden) setPeek(false); });
  for (const t of ["pointerdown", "mousedown", "mouseup", "click", "dblclick", "contextmenu", "change", "input"]) {
    document.addEventListener(t, (ev) => {
      if (!state.peek || review.open) return;
      if (ev.target && ev.target.closest && ev.target.closest(PEEK_LOCKED)) { ev.preventDefault(); ev.stopImmediatePropagation(); }
    }, true);
  }
}

// ---------------- Dataset Fixer: camera crop zone layer (O) ----------------
// A separate SVG (pointer-events: none) over the shared canvas, positioned from the canvas' own image
// transform; draw() is untouched apart from being wrapped (draw = drawCanvas + syncFixerZone). Same data as
// the review viewer (GET /api/cameras/roi, same preference flag review.showRoi). It follows state.zoneName,
// which is only set once the new image is on the canvas, so a navigation can't leave the previous zone
// (or the wrong camera's) on screen. Not shown in Video mode.
let _fixerZoneSig = null;

function syncFixerZone() {
  const bar = $("fixerZoneBar"), svg = $("fixerZoneSvg"), badge = $("fixerZoneBadge");
  const active = ((state.mode === "dataset" && (state.datasetLoaded || state.rawLoaded)) || (state.mode === "video" && state.videoLoaded)) && state.imgW > 0;
  bar.classList.toggle("hidden", !active);
  const name = active ? (state.mode === "video" ? (state.videoName || "") : (state.zoneName || "")) : "";
  const d = name ? review.roiData.get(name) : null;
  const dpr = window.devicePixelRatio || 1;
  const sig = [active, name, !!d, d && d.status, review.showRoi, state.canvas.width, state.canvas.height,
               state.offsetX, state.offsetY, state.scale, state.imgW, state.imgH, dpr].join("|");
  if (sig === _fixerZoneSig) return;
  _fixerZoneSig = sig;
  svg.innerHTML = "";
  svg.style.display = "none";
  badge.classList.add("hidden");
  if (!active) return;
  $("fixerZoneBtn").textContent = review.showRoi ? "Zones: on (O)" : "Zones: off (O)";
  const lg = $("fixerZoneLegend");
  lg.innerHTML = "";
  if (!name) { lg.appendChild(el("span", null, "Zone not available: no image loaded yet")); return; }
  if (!d) {
    fetchReviewRoi({image_key: name}).then(() => { if (state.zoneName === name) { _fixerZoneSig = null; syncFixerZone(); } });
    lg.appendChild(review.showRoi ? el("span", null, "Camera: …") : el("span", null, "Crop zone hidden"));
    return;
  }
  fillRoiLegend(lg, d);
  if (!review.showRoi) return;
  if (d.status !== "ok") {
    badge.textContent = `Camera unknown — crop zone not shown (${d.reason || "no data"})`;
    badge.classList.remove("hidden");
    return;
  }
  const dw = Math.floor(state.imgW * state.scale) / dpr, dh = Math.floor(state.imgH * state.scale) / dpr;
  Object.assign(svg.style, {display: "block", left: `${state.offsetX / dpr}px`, top: `${state.offsetY / dpr}px`,
                            width: `${dw}px`, height: `${dh}px`});
  roiShapes(svg, d, dw, dh);
}

function toggleFixerZone() {
  review.showRoi = !review.showRoi;
  syncFixerZone();
}

function installFixerZone() {
  $("fixerZoneBtn").onclick = () => { $("fixerZoneBtn").blur(); toggleFixerZone(); };
  // The zone follows the canvas box, not only window resizes (the zone bar appearing shifts the canvas).
  let raf = 0;   // deferred: the zone bar toggling inside the callback would resize the observed box again (RO loop warning)
  new ResizeObserver(() => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); }).observe($("canvas").parentElement);
}

function installHotkeys() {
  window.addEventListener("keydown", async (e) => {
    // The review queue covers the whole screen: no labeling/browsing hotkey may act behind it.
    // Its own keys: Left/Right = prev/next, K = keep, D = approve delete, R = relabel, O = crop zone on/off, Esc = close (writes nothing).
    // Ignored while typing/in a <select>, with modifiers held, and (for K/D) on key auto-repeat so a
    // held key can't stamp a decision on a run of images.
    if (review.open) {
      if (e.key === "Escape") { e.preventDefault(); closeReviewPanel(); return; }
      if (isTypingTarget(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); stepReview(-1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); stepReview(1); }
      else if ((e.key === "o" || e.key === "O") && !e.repeat) { e.preventDefault(); toggleReviewRoi(); }
      else if (e.key === "b" || e.key === "B") { e.preventDefault(); if (!e.repeat) setPeek(true); }
      else if ((e.key === "k" || e.key === "K" || e.key === "d" || e.key === "D" || e.key === "r" || e.key === "R") && !e.repeat) {
        e.preventDefault();
        const it = review.view[review.idx];
        const k = e.key.toLowerCase();
        if (it) setReviewDecision(it, k === "k" ? "keep" : k === "r" ? "relabel" : "approve_delete");
      }
      return;
    }
    if (state.modalOpen) {
      if (e.key === "Escape") { e.preventDefault(); closeModal(); }
      if (e.key === "Enter") { e.preventDefault(); onModalSave(); }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        // move selection in class list
        const ul = $("classList");
        const items = Array.from(ul.querySelectorAll(".classItem")).filter(li => li.textContent !== "(no matches)");
        if (items.length === 0) return;
        let idx = items.findIndex(li => li.classList.contains("selected"));
        if (idx < 0) idx = 0;
        idx = e.key === "ArrowDown" ? Math.min(items.length - 1, idx + 1) : Math.max(0, idx - 1);
        items.forEach(li => li.classList.remove("selected"));
        items[idx].classList.add("selected");
        state.modalSelectedClass = items[idx].dataset.cls || items[idx].textContent;
        items[idx].scrollIntoView({block: "nearest"});
        e.preventDefault();
      }
      return;
    }

    if (state.flagPanelOpen) {
      const typing = isTypingTarget(e.target);
      if (e.key === "Escape") { e.preventDefault(); closeFlagPanel(); }
      else if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); await saveFlag(); }   // Shift+Enter = new line
      // X X = instant flag without a comment: X in the flag panel while the comment is still empty
      // (the field has focus, so a non-empty comment keeps X as a plain character).
      else if ((e.key === "x" || e.key === "X") && state.flagMode === "flag" && (!typing || !$("flagComment").value)
               && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        await saveFlag({comment: ""});
      }
      return;
    }

    // MDQ-16c — RAW browse (Dataset Fixer → Load raw): D = delete, R = relabel, X = flag for the review
    // queue; the same key again undoes. Not in a relabel batch / normal dataset (handled below: X only says so).
    if (state.mode === "dataset" && state.rawLoaded && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat
        && !isTypingTarget(e.target) && ["d", "r", "x"].includes(e.key.toLowerCase())) {
      e.preventDefault();
      const k = e.key.toLowerCase();
      await ownerRawKey(k === "d" ? "approve_delete" : k === "r" ? "relabel" : "flag");
      return;
    }

    // X = flag the current video frame for review (Video Labeler).
    if ((e.key === "x" || e.key === "X") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat
        && !isTypingTarget(e.target) && (state.mode === "video" || state.mode === "dataset")) {
      e.preventDefault();
      await openFlagPanel("flag");
      return;
    }

    // Z = zoom in at the mouse / back to the whole frame (canvas only; every mode with an image on the canvas).
    if ((e.key === "z" || e.key === "Z") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !isTypingTarget(e.target)) {
      e.preventDefault();
      toggleZoom();
      return;
    }

    // B (hold) = hide the bboxes, Dataset Fixer + Video Labeler (Background mode keeps B = background).
    if ((e.key === "b" || e.key === "B") && !e.ctrlKey && !e.metaKey && !e.altKey
        && !isTypingTarget(e.target) && (state.mode === "video" || state.mode === "dataset")) {
      e.preventDefault();
      if (!e.repeat) setPeek(true);
      return;
    }

    // Selected box (click a row or the box): Esc = clear, Delete/Backspace = delete it, C = change class.
    if ((state.mode === "video" || state.mode === "dataset") && !state.peek && !isTypingTarget(e.target)
        && !e.ctrlKey && !e.metaKey && !e.altKey) {
      const sel = selectedAnn();
      if (e.key === "Escape" && state.selectedAnnId) { e.preventDefault(); selectAnn(null); return; }
      if (sel && (e.key === "Delete" || e.key === "Backspace") && !e.repeat) { e.preventDefault(); await deleteAnn(sel); return; }
      if (sel && (e.key === "c" || e.key === "C") && !e.repeat && canChangeClass()) { e.preventDefault(); openModalForEdit(sel); return; }
      // MDQ-17c: A / Enter = confirm the selected proposal as it is.
      if (sel && sel.proposal && state.mode === "dataset" && (e.key === "a" || e.key === "A" || e.key === "Enter") && !e.repeat) {
        e.preventDefault(); await confirmProposal(sel); return;
      }
    }
    // MDQ-17c: N / Shift+N = next / previous image that still has undecided proposals (relabel batch).
    if (state.mode === "dataset" && state.datasetLoaded && !state.rawLoaded && (e.key === "n" || e.key === "N")
        && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !isTypingTarget(e.target)) {
      e.preventDefault(); await gotoPendingImage(e.shiftKey ? -1 : 1); return;
    }

    if (state.mode === "video" && (e.key === "o" || e.key === "O") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !isTypingTarget(e.target)) {
      e.preventDefault(); toggleFixerZone(); return;   // O = camera crop zone on/off (also in the Video Labeler)
    }

    if (state.mode === "dataset") {
      // O = camera crop zone on/off (Dataset Fixer only)
      if ((e.key === "o" || e.key === "O") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !isTypingTarget(e.target)) {
        e.preventDefault(); toggleFixerZone(); return;
      }
      // RAW browsing has its own renderer (renderDatasetImage is a no-op for a RAW session) — same routing as Prev/Next.
      const render = state.rawLoaded ? renderRawImage : renderDatasetImage;
      if (e.target && e.target.id === "jumpImgInput") return;   // arrows edit the number, not the image
      if (e.key === "ArrowLeft") { e.preventDefault(); await render(state.datasetImageIdx - 1); }
      if (e.key === "ArrowRight") { e.preventDefault(); await render(state.datasetImageIdx + 1); }
      return;
    }

    if (state.mode === "bg") {
      if (e.key === "b" || e.key === "B") { e.preventDefault(); await window.__bgBackground?.(); }
      if (e.key === "s" || e.key === "S") { e.preventDefault(); await window.__bgSkip?.(); }
      if (e.key === "ArrowLeft") { e.preventDefault(); await window.__bgPrev?.(); }
      if (e.key === "ArrowRight") { e.preventDefault(); await window.__bgNext?.(); }
      return;
    }

    if (e.key === "p" || e.key === "P") { e.preventDefault(); togglePlay(); }
    if (e.key === "Home") { e.preventDefault(); await gotoFrame(0); }
    if (e.key === "End") { e.preventDefault(); await gotoFrame(state.totalFrames - 1); }
    if (e.shiftKey && e.key === "ArrowLeft") { e.preventDefault(); await gotoFrame(state.frameIdx - Math.round((state.fps || 25) * 10)); }
    if (e.shiftKey && e.key === "ArrowRight") { e.preventDefault(); await gotoFrame(state.frameIdx + Math.round((state.fps || 25) * 10)); }
  });
}

async function init() {
  state.canvas = $("canvas");
  state.ctx = state.canvas.getContext("2d");

  setStatus("Loading config…");
  const [cfg, classVars, analyzerCfg] = await Promise.all([
    api.getConfig(),
    api.getClassVariations(),
    fetch("/api/analyzer/config").then(r => r.json()).catch(() => ({available: false, models: []})),
  ]);
  state.config = cfg;

  // Disable Analyzer tab on machines without GPU models (labelers' Windows PCs)
  if (!analyzerCfg.available) {
    const tabBtn = $("tabAnalyzer");
    tabBtn.disabled = true;
    tabBtn.title = "Analyzer requires GPU server — not available on this machine";
    tabBtn.style.opacity = "0.35";
    tabBtn.style.cursor = "not-allowed";
    tabBtn.onclick = (e) => e.preventDefault();
  }
  // Normalize model keys to lowercase so they match regardless of YAML filename casing
  const _rawVars = classVars || {};
  state.classVariations = Object.fromEntries(
    Object.entries(_rawVars).map(([m, classes]) => [m.toLowerCase(), classes])
  );
  if (cfg.app_version) {
    setStatus(`Loaded (v${cfg.app_version}). Ready.`);
  }

  function populateVideos(videos) {
    const vs = $("videoSelect");
    const prev = vs.value;
    vs.innerHTML = "";
    for (const v of videos) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      vs.appendChild(opt);
    }
    if (prev && videos.includes(prev)) vs.value = prev;
  }

  // MDQ-4b: batches are handoff_<session_id> subfolders (send_to_labeling in
  // intellicup_deep_sort's api/serve.py). "" (the default option) means flat
  // mode — the pre-MDQ-4b behavior, videos directly in the videos folder.
  function populateBatches(batches) {
    const bs = $("batchSelect");
    const prev = bs.value;
    bs.innerHTML = "";
    const flatOpt = document.createElement("option");
    flatOpt.value = "";
    flatOpt.textContent = "— Flat / all videos —";
    bs.appendChild(flatOpt);
    for (const b of (batches || [])) {
      const opt = document.createElement("option");
      opt.value = b.name;
      const status = b.closed_at ? "closed" : "open";
      opt.textContent = `${b.session_id}  (${b.clip_count} clip${b.clip_count === 1 ? "" : "s"}, ${status})`;
      bs.appendChild(opt);
    }
    const names = (batches || []).map((b) => b.name);
    if (prev && (prev === "" || names.includes(prev))) bs.value = prev;
    state.currentBatch = bs.value || null;
  }

  async function refreshVideosForCurrentBatch() {
    const videos = await api.listVideos(state.currentBatch);
    populateVideos(videos);
  }

  async function refreshConfigAndVideos() {
    const cfg2 = await api.getConfig();
    state.config = cfg2;
    populateBatches(cfg2.video_batches);
    await refreshVideosForCurrentBatch();
    return cfg2;
  }

  $("batchSelect").onchange = async () => {
    state.currentBatch = $("batchSelect").value || null;
    try {
      await refreshVideosForCurrentBatch();
    } catch (e) {
      setStatus(`Error listing batch videos: ${e.message || e}`);
    }
  };

  async function doLoadVideo(videoName, loadExistingExports=false) {
    // Clear any previous UI state before loading a new video.
    resetWorkspaceUI("Loading video…");
    setStatus("Loading video…");
    const batch = state.currentBatch || null;
    const res = await api.loadVideo(videoName, !!loadExistingExports, batch);
    state.videoLoaded = true;
    state.videoName = res.video_name;
    state.totalFrames = res.total_frames;
    state.fps = res.fps;
    state.imgW = res.width;
    state.imgH = res.height;
    state.frameIdx = 0;
    state.dirty = false;
    stopPlayback();
    updateSeekBar();
    // Rebuild speed map for this video's actual FPS, then refresh label.
    speedMap = buildSpeedMap();
    $("speedText").textContent = speedMap[state.speed].label;
    if ((res.loaded_existing || 0) > 0) {
      const lastFrame = (res.last_annotated_frame != null) ? res.last_annotated_frame : 0;
      await gotoFrame(lastFrame);
      setStatus(`Loaded ${res.loaded_existing} existing labels — jumped to last annotated frame (${lastFrame + 1})`);
    } else {
      await renderFrame(0);
    }
    if ((res.models_loaded || 0) === 0) {
      setStatus(`Video loaded. Now add model *.yaml in: ${state.config?.models_dir || ""}`);
      window.alert(`Video loaded.\n\nNo models found yet.\n\nPut YOLO *.yaml into:\n${state.config?.models_dir || ""}\n\n(You can still play/jump frames, but labeling needs models.)`);
    }
    // Load hint/info sidecars (UV ghost bbox + instruction banner)
    const [hintsRes, infoRes] = await Promise.all([
      api.getVideoHints(videoName, batch),
      api.getVideoCaseInfo(videoName, batch),
    ]);
    state.hintData = (hintsRes && hintsRes.detected_class) ? hintsRes : null;
    state.caseInfo = (infoRes && infoRes.instruction) ? infoRes : null;
    state.bannerCollapsed = false;   // every new clip starts with the instruction open
    applyCatalogPreselect(state.hintData);
    renderCaseInfoBanner();
    updateSeekBar();
  }

  // populate selects
  populateBatches(cfg.video_batches);
  populateVideos(cfg.videos);   // initial paint uses the flat list already in `cfg`; batchSelect defaults to "" (flat) so this matches

  const ms = $("modelSelect");
  const mms = $("modalModelSelect");
  ms.innerHTML = "";
  mms.innerHTML = "";
  for (const m of cfg.models) {
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = `${m.name} (${m.class_count})`;
    ms.appendChild(opt);
    mms.appendChild(opt.cloneNode(true));
  }

  // default modal model tracks top model
  mms.value = ms.value;

  // ---- Tabs ----
  function disableTestMode() {
    if (!state.testMode) return;
    state.testMode = false;
    state.videoFrameTags = {};
    api.setTestMode(false).catch(() => {});
    const label = "🧪 Test Mode: OFF";
    const styleOff = (btn) => { btn.textContent = label; btn.style.backgroundColor = ""; btn.style.color = ""; };
    if ($("videoTestModeBtn")) styleOff($("videoTestModeBtn"));
    if ($("testModeBtn"))      styleOff($("testModeBtn"));
    if ($("frameTagsPanel"))   $("frameTagsPanel").classList.add("hidden");
  }

  setMode("video");
  $("tabVideo").onclick = () => {
    disableTestMode();
    if (state.mode !== "video") resetWorkspaceUI(`Video Labeler. Videos: ${state.config?.videos_dir || ""}`);
    setMode("video");
    setStatus(`Video Labeler. Videos: ${state.config?.videos_dir || ""}`);
  };
  $("tabDataset").onclick = async () => {
    disableTestMode();
    if (state.dirty) {
      const ok = window.confirm("You have un-exported video annotations. Switch to Dataset Fixer and lose them?");
      if (!ok) return;
    }
    resetWorkspaceUI("Dataset Fixer");
    setMode("dataset");
    try {
      const ds = await api.listDatasets();
      const sel = $("datasetSelect");
      sel.innerHTML = "";
      for (const name of (ds.datasets || [])) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        sel.appendChild(opt);
      }
      sel.onchange = () => {
        const name = sel.value || "";
        const matches = detectModelsFromDatasetName(name);
        if (matches.length === 1) {
          setStatus(`Dataset Fixer. Detected model: ${matches[0]}`);
        } else if (matches.length > 1) {
          setStatus(`Dataset Fixer. Multiple model matches: ${matches.join(", ")}`);
        } else if (name) {
          setStatus(`Dataset Fixer. No model detected from dataset name.`);
        }
      };
      if ((ds.datasets || []).length === 0) {
        setStatus(`No datasets found in: ${ds.datasets_dir}`);
      } else {
        setStatus(`Dataset Fixer. Datasets: ${ds.datasets_dir}`);
      }
    } catch (e) {
      setStatus(`Dataset list failed: ${e.message || e}`);
    }
    // Populate raw controls — disable entirely if raw_base_path not configured
    const rawConfigured = state.config?.raw_configured === true;
    const rawSection = [$("rawModelSelect"), $("rawClassSelect"), $("rawCameraSelect"), $("loadRawBtn")];
    rawSection.forEach(el => { if (el) el.disabled = !rawConfigured; });
    if (rawConfigured) {
      try {
        // Camera options from config
        const cameraSel = $("rawCameraSelect");
        cameraSel.innerHTML = "";
        const allOpt = document.createElement("option");
        allOpt.value = "ALL"; allOpt.textContent = "All cameras";
        cameraSel.appendChild(allOpt);
        for (const cam of (state.config.bar_counter_options || [])) {
          const opt = document.createElement("option");
          opt.value = cam; opt.textContent = cam;
          cameraSel.appendChild(opt);
        }
        // Model options
        const raw = await api.rawListModels();
        const modelSel = $("rawModelSelect");
        modelSel.innerHTML = "";
        for (const m of (raw.models || [])) {
          const opt = document.createElement("option");
          opt.value = m; opt.textContent = m;
          modelSel.appendChild(opt);
        }
        if ((raw.models || []).length > 0) {
          await _rawPopulateClasses(modelSel.value);
        }
      } catch (e) {
        rawSection.forEach(el => { if (el) el.disabled = true; });
      }
    }
  };

  async function _rawPopulateClasses(model) {
    const classSel = $("rawClassSelect");
    classSel.innerHTML = "";
    try {
      const res = await api.rawListClasses(model);
      for (const c of (res.classes || [])) {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        classSel.appendChild(opt);
      }
    } catch (e) {
      setStatus(`Raw classes failed: ${e.message || e}`);
    }
  }

  $("rawModelSelect").onchange = () => _rawPopulateClasses($("rawModelSelect").value);

  $("loadRawBtn").onclick = async () => {
    const model = $("rawModelSelect").value;
    const className = $("rawClassSelect").value;
    const camera = $("rawCameraSelect").value || "ALL";
    if (!model || !className) {
      window.alert("Select a model and class first.");
      return;
    }
    try {
      resetWorkspaceUI(`Loading raw: ${model} / ${className}…`);
      setMode("dataset");
      const res = await api.rawLoad(model, className, camera);
      state.rawLoaded = true;
      state.datasetLoaded = false;
      state.datasetName = `${model}/${className}`;
      state.datasetModel = model;
      state.datasetImageCount = res.image_count || 0;
      state.datasetImageIdx = 0;
      const camLabel = (camera && camera !== "ALL") ? ` [${camera}]` : "";
      setStatus(`Raw loaded: ${model} / ${className}${camLabel} — ${state.datasetImageCount} images`);
      await renderRawImage(0);
    } catch (e) {
      setStatus(`Load raw failed: ${e.message || e}`);
      window.alert(`Load raw failed: ${e.message || e}`);
    }
  };

  // ---- Background Labeler ----
  $("tabBg").onclick = async () => {
    disableTestMode();
    if (state.dirty) {
      const ok = window.confirm("You have un-exported video annotations. Switch and lose them?");
      if (!ok) return;
    }
    resetWorkspaceUI("Background Labeler");
    setMode("bg");
    try {
      const cfgBg = await api.getBgConfig();
      // Populate folder select (Mode 1)
      const folderSel = $("bgFolderSelect");
      folderSel.innerHTML = "";
      const optAll = document.createElement("option");
      optAll.value = "";
      optAll.textContent = "-- Select folder --";
      folderSel.appendChild(optAll);
      for (const name of (cfgBg.datasets || [])) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        folderSel.appendChild(opt);
      }
      // Populate model select
      const mSel = $("bgModelSelect");
      mSel.innerHTML = "";
      for (const name of (cfgBg.models || [])) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        mSel.appendChild(opt);
      }
      // Populate camera filter
      const cSel = $("bgCameraSelect");
      cSel.innerHTML = "";
      for (const name of (cfgBg.camera_filters || ["ALL"])) {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        cSel.appendChild(opt);
      }
      // Show existing dir path label (Mode 2) - display path from config
      const existingLabel = $("bgExistingDirLabel");
      existingLabel.textContent = cfgBg.existing_path || `${cfgBg.datasets_dir}/existing`;
      // Mode selector change handler
      $("bgModeSelect").onchange = () => {
        const mode = $("bgModeSelect").value;
        $("bgModeFolder").classList.toggle("hidden", mode !== "folder");
        $("bgModeExisting").classList.toggle("hidden", mode !== "existing");
      };
      $("bgModeSelect").onchange(); // initial toggle
      setStatus(`Background Labeler. Datasets: ${cfgBg.datasets_dir}`);
    } catch (e) {
      setStatus(`BG config failed: ${e.message || e}`);
    }
  };

  async function bgRenderCurrent() {
    const mySeq = ++state.navSeq;
    const {blob, idx, name, decision} = await api.bgGetImage();
    if (mySeq !== state.navSeq) return;
    state.bgIdx = idx;
    state.bgLoaded = true;

    const url = URL.createObjectURL(blob);
    await new Promise((resolve, reject) => {
      state.img.onload = () => resolve();
      state.img.onerror = reject;
      state.img.src = url;
    });
    URL.revokeObjectURL(url);
    if (mySeq !== state.navSeq) return;

    state.imgW = state.img.naturalWidth || state.imgW;
    state.imgH = state.img.naturalHeight || state.imgH;
    state.frameAnnotations = [];
    $("currentList").innerHTML = "";
    // UI: highlight current decision (default skip)
    $("bgBtn").classList.toggle("active", decision === "background");
    $("skipBtn").classList.toggle("active", decision !== "background");
    draw();
    setStatus(`BG ${state.bgDataset} | ${state.bgIdx + 1}/${state.bgTotal} | selected=${state.bgSelected} skipped=${state.bgSkipped} | ${name}`);
  }

  async function bgDecide(action) {
    if (!state.bgLoaded) return;
    const res = await api.bgDecide(action);
    state.bgSelected = res.selected || state.bgSelected;
    state.bgSkipped = res.skipped || state.bgSkipped;
    if (res.done) {
      setStatus(`Done. Output: ${state.bgOutRoot}`);
      return;
    }
    await bgRenderCurrent();
  }

  window.__bgBackground = async () => {
    try { await bgDecide("background"); } catch (e) { setStatus(`BG error: ${e.message || e}`); }
  };
  window.__bgSkip = async () => {
    try { await bgDecide("skip"); } catch (e) { setStatus(`BG error: ${e.message || e}`); }
  };

  $("bgStartBtn").onclick = async () => {
    const mode = $("bgModeSelect").value;
    const model = $("bgModelSelect").value;
    const cam = $("bgCameraSelect").value || "ALL";
    const shuffled = $("bgShuffleSelect").value === "1";
    if (!model) {
      window.alert("Pick target model.");
      return;
    }
    let req = {mode, target_model: model, camera_filter: cam, shuffled};
    if (mode === "folder") {
      const folder = $("bgFolderSelect").value;
      if (!folder) {
        window.alert("Pick source folder.");
        return;
      }
      req.folder_path = folder;
    } else if (mode === "existing") {
      // Backend uses configured existing_datasets_dir from config, no need to send it
    }
    try {
      resetWorkspaceUI("Starting background session…");
      setMode("bg");
      const res = await api.bgStart(req);
      state.bgLoaded = true;
      state.bgDataset = res.dataset_name || "";
      state.bgModel = model;
      state.bgTotal = res.total || 0;
      state.bgSelected = 0;
      state.bgSkipped = 0;
      state.bgOutRoot = res.out_root || "";
      await bgRenderCurrent();
    } catch (e) {
      setStatus(`BG start failed: ${e.message || e}`);
      window.alert(`BG start failed: ${e.message || e}`);
    }
  };
  $("bgBtn").onclick = async () => { await window.__bgBackground(); };
  $("skipBtn").onclick = async () => { await window.__bgSkip(); };
  $("bgPrevBtn").onclick = async () => {
    if (!state.bgLoaded) return;
    await api.bgSetIndex(Math.max(0, state.bgIdx - 1));
    await bgRenderCurrent();
  };
  $("bgNextBtn").onclick = async () => {
    if (!state.bgLoaded) return;
    await api.bgSetIndex(Math.min(state.bgTotal - 1, state.bgIdx + 1));
    await bgRenderCurrent();
  };

  window.__bgPrev = async () => { await $("bgPrevBtn").onclick(); };
  window.__bgNext = async () => { await $("bgNextBtn").onclick(); };
  $("bgFinishBtn").onclick = async () => {
    try {
      const res = await api.bgFinish();
      resetWorkspaceUI("Background session finished.");
      setMode("bg");
      if (res.zip_path) window.alert(`Background session finished.\n\nZip ready to send:\n${res.zip_path}`);
    } catch (e) {
      window.alert(`Finish failed: ${e.message || e}`);
    }
  };

  $("loadDatasetBtn").onclick = async () => {
    const dsName = $("datasetSelect").value;
    if (!dsName) {
      window.alert(`No datasets found.\n\nPut datasets into:\n${state.config?.datasets_dir || ""}\n\nEach dataset must have images/ and labels/.`);
      return;
    }
    const matches = detectModelsFromDatasetName(dsName);
    let model = null;
    if (matches.length === 1) {
      model = matches[0];
    } else if (matches.length > 1) {
      const chosen = window.prompt(
        `Multiple models match this dataset name.\n\nDataset: ${dsName}\nMatches: ${matches.join(", ")}\n\nType the correct model name:`,
        matches[0]
      );
      if (!chosen) return;
      model = String(chosen).trim();
    } else {
      const allModels = (state.config?.models || []).map(m => m.name).filter(Boolean);
      const chosen = window.prompt(
        `WARNING: Could not detect model from dataset name.\n\nDataset: ${dsName}\n\nType model name to use:\n${allModels.join(", ")}`,
        allModels[0] || ""
      );
      if (!chosen) return;
      model = String(chosen).trim();
    }
    if (!model) {
      window.alert("Model is empty. Cannot load dataset.");
      return;
    }
    try {
      resetWorkspaceUI("Loading dataset…");
      setMode("dataset");
      const res = await api.loadDataset(dsName, model);
      state.datasetLoaded = true;
      state.datasetRelabel = !!res.relabel_batch;
      updateSaveButtons();
      state.datasetName = dsName;
      state.datasetModel = model;
      state.datasetImageCount = res.image_count || 0;
      state.datasetImageIdx = 0;
      if (matches.length === 0) {
        setStatus(`Dataset loaded: ${dsName} (${state.datasetImageCount} images) | Model: ${model} (manual)`);
      } else {
        setStatus(`Dataset loaded: ${dsName} (${state.datasetImageCount} images) | Model: ${model}`);
      }
      await renderDatasetImage(0);
    } catch (e) {
      setStatus(`Load dataset failed: ${e.message || e}`);
      window.alert(`Load dataset failed: ${e.message || e}`);
    }
  };

  // Jump to image N (1-based) in the loaded dataset / relabel batch / RAW browse: type a number, press Enter.
  $("jumpImgInput").addEventListener("keydown", async (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const n = parseInt($("jumpImgInput").value, 10);
    if (!Number.isFinite(n)) { updateJumpImg(); return; }
    $("jumpImgInput").blur();             // arrows/hotkeys work on the image again
    if (state.rawLoaded) { await renderRawImage(n - 1); return; }
    if (!state.datasetLoaded) return;
    await renderDatasetImage(n - 1);
  });
  $("prevImgBtn").onclick = async () => {
    if (state.rawLoaded) { await renderRawImage(state.datasetImageIdx - 1); return; }
    if (!state.datasetLoaded) return;
    await renderDatasetImage(state.datasetImageIdx - 1);
  };
  $("nextImgBtn").onclick = async () => {
    if (state.rawLoaded) { await renderRawImage(state.datasetImageIdx + 1); return; }
    if (!state.datasetLoaded) return;
    await renderDatasetImage(state.datasetImageIdx + 1);
  };
  $("testModeBtn").addEventListener("click", async () => {
    const newMode = !state.testMode;
    await api.setTestMode(newMode);
    state.testMode = newMode;
    const label = `🧪 Test Mode: ${newMode ? "ON" : "OFF"}`;
    $("testModeBtn").textContent = label;
    $("testModeBtn").style.backgroundColor = newMode ? "#7c3aed" : "";
    $("testModeBtn").style.color = newMode ? "#fff" : "";
    if ($("videoTestModeBtn")) {
      $("videoTestModeBtn").textContent = label;
      $("videoTestModeBtn").style.backgroundColor = newMode ? "#7c3aed" : "";
      $("videoTestModeBtn").style.color = newMode ? "#fff" : "";
    }
    await refreshLists();
  });

  $("videoTestModeBtn").addEventListener("click", async () => {
    const newMode = !state.testMode;
    await api.setTestMode(newMode);
    state.testMode = newMode;
    const label = `🧪 Test Mode: ${newMode ? "ON" : "OFF"}`;
    $("videoTestModeBtn").textContent = label;
    $("videoTestModeBtn").style.backgroundColor = newMode ? "#7c3aed" : "";
    $("videoTestModeBtn").style.color = newMode ? "#fff" : "";
    if ($("testModeBtn")) {
      $("testModeBtn").textContent = label;
      $("testModeBtn").style.backgroundColor = newMode ? "#7c3aed" : "";
      $("testModeBtn").style.color = newMode ? "#fff" : "";
    }
    await refreshLists();
  });
  $("saveOverwriteBtn").onclick = async () => {
    if (!state.datasetLoaded) return;
    try {
      if (state.datasetRelabel) {
        const r = await api.saveDataset("overwrite");
        window.alert(`Relabel batch saved (overwrite).\n\nBackground: ${r.background_count}\nDelete (marked): ${r.delete_count}\n` +
          `Delete (no boxes, nothing chosen): ${r.default_delete_count}\n` +
          (r.pending_proposals ? `\nUndecided model proposals: ${r.pending_proposals} on ${r.pending_images} image(s) — those images are NOT applied until every proposal is OK'd, re-classed or deleted.\n` : "") +
          `\nNothing is changed in RAW until apply_relabel.py --apply.`);
        resetWorkspaceUI("Relabel batch saved. Dataset unloaded.");
        setMode("dataset");
        return;
      }
      // Check for deletions
      const status = await api.getDatasetStatus();
      if (status.deleted_count > 0) {
        const confirmMsg = `WARNING: ${status.deleted_count} image(s) marked for deletion.\n\nThese will be permanently removed from the dataset.\n\nContinue?`;
        if (!window.confirm(confirmMsg)) return;
      }
      const res = await api.saveDataset("overwrite");
      let msg = `Saved (overwrite).\n\nZip ready to send:\n${res.zip_path}`;
      if (res.deleted_count > 0) {
        msg += `\n\n${res.deleted_count} image(s) deleted.`;
      }
      window.alert(msg);
      if (res.cleared) {
        resetWorkspaceUI("Dataset saved. Dataset unloaded.");
        setMode("dataset");
      }
    } catch (e) {
      window.alert(`Save failed: ${e.message || e}`);
    }
  };
  $("saveFixedBtn").onclick = async () => {
    if (!state.datasetLoaded || state.datasetRelabel) return;
    try {
      const res = await api.saveDataset("create_new");
      let msg = `Saved as _fixed.\n\nZip ready to send:\n${res.zip_path}`;
      if (res.deleted_count > 0) {
        msg += `\n\nNote: ${res.deleted_count} deleted image(s) were excluded from _fixed dataset.`;
      }
      window.alert(msg);
      if (res.cleared) {
        resetWorkspaceUI("Dataset saved. Dataset unloaded.");
        setMode("dataset");
      }
    } catch (e) {
      window.alert(`Save failed: ${e.message || e}`);
    }
  };

  $("loadVideoBtn").onclick = async () => {
    const v = $("videoSelect").value;
    if (!v) {
      setStatus(`No video found in: ${state.config?.videos_dir || "(unknown)"}`);
      window.alert(`No videos found.\n\nPut videos into:\n${state.config?.videos_dir || ""}`);
      return;
    }
    try {
      if (state.videoLoaded && state.videoName && v !== state.videoName && state.dirty) {
        const ok = window.confirm("You have un-exported annotations. Switch video and lose them?");
        if (!ok) return;
      }

      // Warn if this video already has exported files on disk.
      let loadExisting = false;
      try {
        const info = await api.getVideoInfo(v);
        if (info.has_exports) {
          const ok2 = window.confirm(
            `This video already has exports on disk:\n\n${info.output_root}\n\nImages: ${info.image_files}   Labels: ${info.label_files}\n\nLoad existing annotations and continue from where you left off?`
          );
          if (!ok2) return;
          loadExisting = true; // user said "yes" => load exported labels back into workspace
        }
      } catch (e) {
        // Don't silently ignore; this is important UX.
        setStatus(`Warning check failed: ${e.message || e}`);
      }

      await doLoadVideo(v, loadExisting);
    } catch (e) {
      setStatus(`Error: ${e.message || e}`);
      window.alert(`Load failed: ${e.message || e}`);
    }
  };

  // Upload is disabled for now; keep UI simple/reliable: copy videos into videos_dir.
  $("uploadVideoBtn").onclick = () => {
    window.alert(`Upload is disabled for now.\n\nCopy videos into:\n${state.config?.videos_dir || ""}`);
  };

  $("exportBtn").onclick = async () => {
    if (!state.videoLoaded) return;
    if ($("exportBtn").disabled) return; // prevent double-click
    $("exportBtn").disabled = true;
    $("exportBtn").textContent = "Exporting…";
    stopPlayback();
    try {
      setStatus("Exporting… (this may take a bit)");
      let res;
      try {
        res = await api.exportAll();
      } catch (e) {
        if (e && (e.code === "BAR_COUNTER_MISSING" || e.code === "BAR_COUNTER_INVALID")) {
          const opts = (e.options || []).join(", ");
          const chosen = window.prompt(
            `BAR COUNTER is missing/invalid for this video.\n\nType one of: ${opts}\n\nExample: SANK_LEVO`,
            (e.options && e.options[0]) ? e.options[0] : "SANK_LEVO"
          );
          if (!chosen) throw e;
          res = await api.exportAllWithBarCounter(String(chosen).trim().toUpperCase());
        } else {
          throw e;
        }
      }
      state.dirty = false;
      const zipList = (res.zip_paths || []).join("\n");
      setStatus(`Export complete: ${(res.zip_paths || []).length} zip(s) ready`);
      window.alert(`Export complete.\n\nZip(s) ready to send:\n${zipList}\n\nFrames: ${res.frames_labeled}\nLabel files: ${res.written_label_files}`);

      // After export, backend clears workspace; mirror that in the UI.
      if (res.cleared) {
        resetWorkspaceUI("Export complete. Video closed. Load a new video to continue.");
      }
    } catch (e) {
      setStatus(`Export error: ${e.message || e}`);
      window.alert(`Export failed: ${e.message || e}`);
    } finally {
      $("exportBtn").disabled = false;
      $("exportBtn").textContent = "Export ALL";
    }
  };

  $("playBtn").onclick = () => togglePlay();
  $("seekSlider").oninput = (e) => {
    stopPlayback();
    const v = parseInt(e.target.value, 10);
    document.getElementById("seekCur").textContent = _fmtClock(v / (state.fps || 25));
    gotoFrame(v);
  };
  $("startBtn").onclick = async () => { stopPlayback(); await gotoFrame(0); };
  $("endBtn").onclick = async () => { stopPlayback(); await gotoFrame(state.totalFrames - 1); };
  function skip10s(dir) {
    const frames = Math.round((state.fps || 25) * 10);
    stopPlayback();
    return gotoFrame(state.frameIdx + dir * frames);
  }
  $("backBtn").onclick = () => skip10s(-1);
  $("fwdBtn").onclick = () => skip10s(+1);

  $("speedSlider").oninput = (e) => {
    state.speed = parseInt(e.target.value, 10);
    $("speedText").textContent = speedMap[state.speed].label;
    if (state.playing) {
      stopPlayback();
      startPlayback();
    }
  };
  $("speedText").textContent = speedMap[state.speed].label;

  ms.onchange = () => {
    mms.value = ms.value;
  };
  mms.onchange = () => refreshModalClasses();
  $("classFilter").oninput = () => renderClassList();

  $("modalSaveBtn").onclick = () => onModalSave();
  $("modalCancelBtn").onclick = () => closeModal();
  $("modal").addEventListener("mousedown", (e) => {
    if (e.target === $("modal")) closeModal();
  });

  installCanvasHandlers();
  installHotkeys();
  installFlagPanel();
  installReviewPanel();
  installPeek();
  installFixerZone();

  if (cfg.videos.length === 0) {
    setStatus(`Put videos into: ${cfg.videos_dir}`);
  } else if (cfg.models.length === 0) {
    setStatus(`Put model *.yaml into: ${cfg.models_dir}`);
  } else {
    setStatus(`Ready. Select a video and click Load. (Videos: ${cfg.videos_dir})`);
  }

  window.addEventListener("beforeunload", (e) => {
    if (!state.dirty) return;
    e.preventDefault();
    e.returnValue = "";
  });

  // ── Analyzer Tab ──────────────────────────────────────────────────────────

  window.analyzerState = {};
  const analyzerState = window.analyzerState;
  Object.assign(analyzerState, {
    subMode: "inspector",    // "inspector" | "overlap"
    imageLoaded: false,
    imageW: 0,
    imageH: 0,
    bbox: null,              // {x1, y1, x2, y2} in image coords
    drawing: false,
    drawStart: null,
    overlapJobId: null,
    overlapPollTimer: null,
    analyzerModels: [],
  });

  function setAnalyzerSubMode(mode) {
    window.__setAnalyzerSubMode = setAnalyzerSubMode;
    analyzerState.subMode = mode;
    const isInspector = mode === "inspector";
    $("analyzerModeInspector").classList.toggle("primary", isInspector);
    $("analyzerModeOverlap").classList.toggle("primary", !isInspector);
    $("analyzerInspectorBar").style.display = isInspector ? "flex" : "none";
    $("analyzerOverlapBar").style.display = isInspector ? "none" : "flex";
    $("analyzerInspectorPanel").style.display = isInspector ? "flex" : "none";
    $("analyzerOverlapPanel").classList.toggle("hidden", isInspector);
  }

  $("analyzerModeInspector").onclick = () => setAnalyzerSubMode("inspector");
  $("analyzerModeOverlap").onclick = () => setAnalyzerSubMode("overlap");

  $("tabAnalyzer").onclick = async () => {
    disableTestMode();
    if (state.dirty) {
      const ok = window.confirm("You have un-exported video annotations. Switch and lose them?");
      if (!ok) return;
    }
    resetWorkspaceUI("Analyzer");
    setMode("analyzer");
    setStatus("Analyzer — Inspector: upload an image and draw a bbox to identify objects");
    try {
      const cfg = await fetch("/api/analyzer/config").then(r => r.json());
      analyzerState.analyzerModels = cfg.models || [];
      const sel = $("analyzerModelSelect");
      sel.innerHTML = "";
      for (const m of cfg.models) {
        const opt = document.createElement("option");
        opt.value = m; opt.textContent = m;
        sel.appendChild(opt);
      }
    } catch (e) {
      setStatus(`Analyzer config failed: ${e.message || e}`);
    }
  };

  // ── Inspector canvas ───────────────────────────────────────────────────────

  const aCanvas = $("analyzerCanvas");
  const aCtx = aCanvas.getContext("2d");
  let _analyzerImg = null;

  function analyzerCanvasToImg(cx, cy) {
    const rect = aCanvas.getBoundingClientRect();
    const scaleX = analyzerState.imageW / aCanvas.width;
    const scaleY = analyzerState.imageH / aCanvas.height;
    return {
      x: Math.round((cx - rect.left) * (aCanvas.width / rect.width) * scaleX),
      y: Math.round((cy - rect.top)  * (aCanvas.height / rect.height) * scaleY),
    };
  }

  function analyzerRedraw() {
    if (!_analyzerImg) return;
    aCanvas.width = _analyzerImg.naturalWidth;
    aCanvas.height = _analyzerImg.naturalHeight;
    aCtx.drawImage(_analyzerImg, 0, 0);
    if (analyzerState.bbox) {
      const {x1, y1, x2, y2} = analyzerState.bbox;
      aCtx.strokeStyle = "#2dd4bf";
      aCtx.lineWidth = 3;
      aCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      aCtx.fillStyle = "rgba(45,212,191,0.12)";
      aCtx.fillRect(x1, y1, x2 - x1, y2 - y1);
    }
  }

  aCanvas.addEventListener("mousedown", (e) => {
    if (!analyzerState.imageLoaded) return;
    const p = analyzerCanvasToImg(e.clientX, e.clientY);
    analyzerState.drawing = true;
    analyzerState.drawStart = p;
    analyzerState.bbox = null;
    analyzerRedraw();
  });

  aCanvas.addEventListener("mousemove", (e) => {
    if (!analyzerState.drawing) return;
    const p = analyzerCanvasToImg(e.clientX, e.clientY);
    analyzerState.bbox = {
      x1: Math.min(analyzerState.drawStart.x, p.x),
      y1: Math.min(analyzerState.drawStart.y, p.y),
      x2: Math.max(analyzerState.drawStart.x, p.x),
      y2: Math.max(analyzerState.drawStart.y, p.y),
    };
    analyzerRedraw();
  });

  aCanvas.addEventListener("mouseup", () => {
    analyzerState.drawing = false;
    if (analyzerState.bbox) {
      const b = analyzerState.bbox;
      if ((b.x2 - b.x1) < 10 || (b.y2 - b.y1) < 10) {
        analyzerState.bbox = null;
      }
    }
    $("analyzerAnalyzeBtn").disabled = !analyzerState.bbox;
    analyzerRedraw();
  });

  $("analyzerUploadBtn").onclick = () => $("analyzerFileInput").click();

  $("analyzerFileInput").onchange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      _analyzerImg = img;
      analyzerState.imageLoaded = true;
      analyzerState.imageW = img.naturalWidth;
      analyzerState.imageH = img.naturalHeight;
      analyzerState.bbox = null;
      $("analyzerCanvas").style.display = "block";
      $("analyzerCanvasPlaceholder").style.display = "none";
      $("analyzerClearBtn").style.display = "";
      $("analyzerAnalyzeBtn").disabled = true;
      $("analyzerInspectorHint").textContent = "Draw a bounding box around the object to identify";
      analyzerRedraw();
      $("analyzerResults").classList.add("hidden");
      $("analyzerResultsPlaceholder").style.display = "";
    };
    img.src = url;
    analyzerState._fileRef = file;
    e.target.value = "";
  };

  $("analyzerClearBtn").onclick = () => {
    _analyzerImg = null;
    analyzerState.imageLoaded = false;
    analyzerState.bbox = null;
    aCanvas.style.display = "none";
    $("analyzerCanvasPlaceholder").style.display = "";
    $("analyzerClearBtn").style.display = "none";
    $("analyzerAnalyzeBtn").disabled = true;
    $("analyzerInspectorHint").textContent = "Upload an image, then draw a bounding box around the object";
    $("analyzerResults").classList.add("hidden");
    $("analyzerResultsPlaceholder").style.display = "";
  };

  $("analyzerAnalyzeBtn").onclick = async () => {
    if (!analyzerState.imageLoaded || !analyzerState.bbox || !analyzerState._fileRef) return;
    const model = $("analyzerModelSelect").value;
    if (!model) { window.alert("Select a model first."); return; }

    $("analyzerAnalyzeBtn").disabled = true;
    $("analyzerAnalyzeBtn").textContent = "Analyzing…";
    setStatus("Running inference…");

    try {
      // Convert file to base64
      const b64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(analyzerState._fileRef);
      });

      const res = await fetch("/api/analyzer/classify", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          model,
          image_b64: b64,
          bbox: analyzerState.bbox,
        }),
      }).then(async r => {
        if (!r.ok) throw new Error((await r.json()).detail || "Classify failed");
        return r.json();
      });

      renderAnalyzerScores(res.scores || [], model);
      setStatus("Analysis complete");
    } catch (e) {
      setStatus(`Analysis failed: ${e.message || e}`);
      window.alert(`Analysis failed: ${e.message || e}`);
    } finally {
      $("analyzerAnalyzeBtn").disabled = false;
      $("analyzerAnalyzeBtn").textContent = "Analyze";
    }
  };

  function renderAnalyzerScores(scores, model) {
    $("analyzerResultsPlaceholder").style.display = "none";
    $("analyzerResults").classList.remove("hidden");

    const list = $("analyzerScoreList");
    list.innerHTML = "";

    if (!scores.length) {
      list.innerHTML = "<div style='color:var(--muted);font-size:12px;'>No detections in the selected region.</div>";
      $("analyzerExamplesSection").style.display = "none";
      return;
    }

    const maxConf = scores[0].confidence;
    scores.slice(0, 10).forEach((s, i) => {
      const row = document.createElement("div");
      row.className = "analyzerScoreRow" + (i === 0 ? " top" : "");
      const pct = maxConf > 0 ? Math.round((s.confidence / maxConf) * 100) : 0;
      const color = i === 0 ? "var(--accent)" : i < 3 ? "var(--accent2)" : "var(--muted)";
      row.innerHTML = `
        <div class="analyzerScoreLabel" title="${s.class}">${s.class}</div>
        <div class="analyzerScoreBar"><div class="analyzerScoreBarFill" style="width:${pct}%;background:${color}"></div></div>
        <div class="analyzerScoreVal">${(s.confidence * 100).toFixed(0)}%</div>
      `;
      row.onclick = () => loadAnalyzerExamples(model, s.class);
      list.appendChild(row);
    });

    // Auto-load examples for top match
    if (scores.length > 0) {
      loadAnalyzerExamples(model, scores[0].class);
    }
  }

  async function loadAnalyzerExamples(model, className) {
    $("analyzerTopClass").textContent = className;
    $("analyzerExamplesSection").style.display = "";
    const grid = $("analyzerExampleGrid");
    grid.innerHTML = "<span style='color:var(--muted);font-size:11px;'>Loading…</span>";
    try {
      const res = await fetch(`/api/analyzer/examples?model=${encodeURIComponent(model)}&class_name=${encodeURIComponent(className)}&n=4`).then(r => r.json());
      grid.innerHTML = "";
      if (!res.examples || !res.examples.length) {
        grid.innerHTML = "<span style='color:var(--muted);font-size:11px;'>No examples found</span>";
        return;
      }
      for (const src of res.examples) {
        const img = document.createElement("img");
        img.className = "analyzerExampleImg";
        img.src = src;
        img.title = className;
        grid.appendChild(img);
      }
    } catch (e) {
      grid.innerHTML = `<span style='color:var(--danger);font-size:11px;'>${e.message || e}</span>`;
    }
  }

  // ── Overlap Report ─────────────────────────────────────────────────────────

  $("analyzerRunReportBtn").onclick = async () => {
    const model = $("analyzerModelSelect").value;
    if (!model) { window.alert("Select a model first."); return; }
    const samples = parseInt($("analyzerSamplesInput").value) || 20;

    $("analyzerRunReportBtn").disabled = true;
    $("analyzerOverlapProgress").classList.remove("hidden");
    $("analyzerProgressFill").style.width = "0%";
    $("analyzerProgressText").textContent = "Starting…";
    $("analyzerOverlapResults").classList.add("hidden");
    $("analyzerOverlapPlaceholder").style.display = "none";
    setStatus(`Running overlap report for ${model}…`);

    try {
      const res = await fetch("/api/analyzer/overlap_report", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model, samples}),
      }).then(async r => {
        if (!r.ok) throw new Error((await r.json()).detail || "Failed to start report");
        return r.json();
      });
      analyzerState.overlapJobId = res.job_id;
      if (analyzerState.overlapPollTimer) clearInterval(analyzerState.overlapPollTimer);
      analyzerState.overlapPollTimer = setInterval(pollOverlapJob, 1500);
    } catch (e) {
      setStatus(`Overlap report failed: ${e.message || e}`);
      $("analyzerRunReportBtn").disabled = false;
      $("analyzerOverlapProgress").classList.add("hidden");
    }
  };

  async function pollOverlapJob() {
    if (!analyzerState.overlapJobId) return;
    try {
      const status = await fetch(`/api/analyzer/overlap_status?job_id=${analyzerState.overlapJobId}`).then(r => r.json());
      const prog = status.progress || {};
      const done = prog.done || 0;
      const total = prog.total || 0;
      const pct = total > 0 ? Math.round((done / total) * 100) : 0;
      $("analyzerProgressFill").style.width = pct + "%";
      $("analyzerProgressText").textContent = total > 0
        ? `${done}/${total} images${prog.current_class ? " — " + prog.current_class : ""}`
        : "Loading model…";

      if (status.status === "done") {
        clearInterval(analyzerState.overlapPollTimer);
        analyzerState.overlapPollTimer = null;
        $("analyzerProgressFill").style.width = "100%";
        $("analyzerProgressText").textContent = "Done";
        $("analyzerRunReportBtn").disabled = false;
        renderOverlapResults(status.result);
        setStatus(`Overlap report complete — ${(status.result?.flagged_pairs || []).length} flagged pairs`);
      } else if (status.status === "error") {
        clearInterval(analyzerState.overlapPollTimer);
        analyzerState.overlapPollTimer = null;
        $("analyzerRunReportBtn").disabled = false;
        $("analyzerProgressText").textContent = "Error";
        setStatus(`Overlap report error: ${status.error || "unknown"}`);
        window.alert(`Overlap report failed:\n${status.error || "unknown error"}`);
      }
    } catch (e) {
      // transient network error — keep polling
    }
  }

  function renderOverlapResults(result) {
    if (!result) return;
    $("analyzerOverlapResults").classList.remove("hidden");

    // Flagged pairs
    const flaggedList = $("analyzerFlaggedList");
    flaggedList.innerHTML = "";
    const flagged = result.flagged_pairs || [];
    if (!flagged.length) {
      flaggedList.innerHTML = "<div style='color:var(--muted);font-size:12px;'>No flagged pairs above 15% confusion rate. Dataset looks clean.</div>";
    } else {
      for (const fp of flagged) {
        const row = document.createElement("div");
        row.className = "analyzerFlaggedRow";
        row.innerHTML = `
          <span style="font-weight:700;color:var(--text)">${fp.class_a}</span>
          <span style="color:var(--muted)">confused as</span>
          <span style="font-weight:700;color:var(--danger)">${fp.class_b}</span>
          <span style="color:var(--muted);font-size:11px;">(${fp.count} images)</span>
          <div class="analyzerFlaggedRate">${Math.round(fp.rate * 100)}%</div>
        `;
        flaggedList.appendChild(row);
      }
    }

    // Per-class accuracy
    const accList = $("analyzerClassAccList");
    accList.innerHTML = "";
    const perClass = result.per_class || {};
    const sorted = Object.entries(perClass).sort((a, b) => a[1].accuracy - b[1].accuracy);
    for (const [cls, info] of sorted) {
      const pct = Math.round(info.accuracy * 100);
      const color = pct >= 85 ? "var(--accent)" : pct >= 60 ? "#f59e0b" : "var(--danger)";
      const row = document.createElement("div");
      row.className = "analyzerAccRow";
      const confused = Object.entries(info.confused_as || {})
        .filter(([k]) => !k.startsWith("__"))
        .slice(0, 2)
        .map(([k, v]) => `${k}(${v})`)
        .join(", ");
      row.innerHTML = `
        <div style="min-width:160px;font-size:11px;font-weight:600;">${cls}</div>
        <div class="analyzerAccBar"><div class="analyzerAccFill" style="width:${pct}%;background:${color}"></div></div>
        <div style="width:36px;text-align:right;font-size:11px;color:${color}">${pct}%</div>
        ${confused ? `<div style="font-size:10px;color:var(--muted);margin-left:6px;">→ ${confused}</div>` : ""}
      `;
      accList.appendChild(row);
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  init().catch((e) => setStatus(`Init error: ${e.message || e}`));
});


