/**
 * KoMask Browser-Side ONNX Runtime Web Application
 * Runs 100% inside the visitor's browser (zero server upload).
 */

import {
  WordPieceTokenizer,
  buildSlidingWindows,
  decodeBioEntities,
  formatSegmentsAndMask,
  mergeWindowLogits,
  postprocessDFine,
} from "./komask_core.js";

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const USE_LOCAL = new URLSearchParams(window.location.search).get("local") === "1";

const NER_BASE = USE_LOCAL
  ? "/release/huggingface/korean-pii-koelectra-small-ner-komask"
  : "https://huggingface.co/chungryeung/korean-pii-koelectra-small-ner-komask/resolve/main";

const VIS_BASE = USE_LOCAL
  ? "/release/huggingface/korean-pii-dfine-n-vision-komask"
  : "https://huggingface.co/chungryeung/korean-pii-dfine-n-vision-komask/resolve/main";

const BOX_COLORS = {
  STAMP: "#dc3030",
  SIGNATURE: "#2563eb",
  ID_CARD: "#9333ea",
  LICENSE_PLATE: "#059669",
};

const ENTITY_STYLE = {
  PERSON: { bg: "#dbeafe", border: "#93c5fd", text: "#1e40af" },
  ADDRESS: { bg: "#dcfce7", border: "#86efac", text: "#166534" },
  ORG: { bg: "#f3e8ff", border: "#d8b4fe", text: "#6b21a8" },
  TITLE: { bg: "#fef3c7", border: "#fcd34d", text: "#92400e" },
  RRN: { bg: "#fee2e2", border: "#fca5a5", text: "#991b1b" },
  FGN: { bg: "#fee2e2", border: "#fca5a5", text: "#991b1b" },
  PASSPORT: { bg: "#ffe4e6", border: "#fda4af", text: "#9f1239" },
  DRIVER_LICENSE: { bg: "#ffedd5", border: "#fdba74", text: "#9a3412" },
  CREDIT_CARD: { bg: "#fee2e2", border: "#fca5a5", text: "#991b1b" },
  BANK_ACCOUNT: { bg: "#fce7f3", border: "#f9a8d4", text: "#9d174d" },
  PHONE: { bg: "#e0f2fe", border: "#7dd3fc", text: "#075985" },
  EMAIL: { bg: "#e0e7ff", border: "#a5b4fc", text: "#3730a3" },
  DOB: { bg: "#ecfccb", border: "#bef264", text: "#3f6212" },
  EMP_STU_ID: { bg: "#f1f5f9", border: "#cbd5e1", text: "#334155" },
};

const TEXT_EXAMPLES = [
  {
    title: "예시 1 · 이름·주소·기관·직함 (자유문장)",
    text: "어제 회의에서 박지훈이 서초동 래미안 102동 504호로 서류를 보냈고 한빛솔루션 김지은 과장이 확인했다.",
  },
  {
    title: "예시 2 · 주민번호·계좌번호·연락처",
    text: "계약 당사자 이민수(주민번호 900101-1234567)의 환불 계좌는 신한은행 110-123-456789이며 연락처는 010-2345-6789입니다.",
  },
  {
    title: "예시 3 · 의료 차트·생년월일·보호자",
    text: "환자 박하은(차트번호 PAT-88412, 생년월일 1995.03.15)은 보호자 최현우 동행 하에 퇴원 수속을 완료했다.",
  },
  {
    title: "예시 4 · 오탐 테스트 (PII 없음 — 김치찌개·김밥)",
    text: "오늘 구내식당 점심 메뉴는 김치찌개와 김밥이며 최종 검토 보고서를 서울 강남구 본사로 보냈다.",
  },
];

// Configure ONNX Runtime Web cleanly for Static Space iframe (no SharedArrayBuffer required)
function configureOrt() {
  if (typeof window.ort === "undefined") {
    throw new Error("ONNX Runtime Web 스크립트 로드에 실패했습니다. 네트워크 상태를 확인해 주세요.");
  }
  window.ort.env.wasm.wasmPaths = ORT_CDN;
  window.ort.env.wasm.numThreads = 1;
  window.ort.env.wasm.proxy = false;
  window.ort.env.wasm.simd = true;
}

async function fetchBytesWithProgress(url, onProgress) {
  const resp = await fetch(url, { mode: "cors", cache: "no-cache" });
  if (!resp.ok) {
    throw new Error(`모델 파일 다운로드 실패 (${resp.status}): ${url}`);
  }
  const contentLength = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !contentLength) {
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    return new Uint8Array(buf);
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, contentLength);
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

// Engine singletons
let nerState = null;
let nerLoadingPromise = null;
let visState = null;
let visLoadingPromise = null;
let currentImage = null;

function setStatus(prefix, message, variant = "", progressPct = null) {
  const box = document.getElementById(`${prefix}-status`);
  const txt = document.getElementById(`${prefix}-status-text`);
  const track = document.getElementById(`${prefix}-progress`);
  const fill = document.getElementById(`${prefix}-progress-fill`);

  box.className = `status-box${variant ? " " + variant : ""}`;
  txt.textContent = message;
  if (progressPct === null) {
    track.classList.remove("visible");
  } else {
    track.classList.add("visible");
    fill.style.width = `${Math.max(2, Math.min(100, Math.round(progressPct)))}%`;
  }
}

async function ensureNerEngine() {
  if (nerState) return nerState;
  if (nerLoadingPromise) return nerLoadingPromise;

  nerLoadingPromise = (async () => {
    configureOrt();
    setStatus("ner", "토크나이저 및 라벨맵 로드 중...", "", 5);

    const [vocabText, rawLabels] = await Promise.all([
      fetch(`${NER_BASE}/vocab.txt`, { mode: "cors" }).then((r) => {
        if (!r.ok) throw new Error(`vocab.txt 로드 실패 (${r.status})`);
        return r.text();
      }),
      fetch(`${NER_BASE}/label_map.json`, { mode: "cors" }).then((r) => {
        if (!r.ok) throw new Error(`label_map.json 로드 실패 (${r.status})`);
        return r.json();
      }),
    ]);

    const tokenizer = new WordPieceTokenizer(vocabText);
    const id2label = {};
    for (const [k, v] of Object.entries(rawLabels)) {
      id2label[Number(k)] = String(v);
    }
    const numLabels = Object.keys(id2label).length;

    let session = null;
    let variantUsed = "INT8 (14.6 MB)";

    try {
      const int8Bytes = await fetchBytesWithProgress(
        `${NER_BASE}/onnx/model_int8.onnx`,
        (loaded, total) => {
          const mb = (loaded / 1048576).toFixed(1);
          const totMb = (total / 1048576).toFixed(1);
          const pct = 10 + (loaded / Math.max(1, total)) * 80;
          setStatus(
            "ner",
            `KoELECTRA-small INT8 모델 다운로드 중... ${mb} / ${totMb} MB (최초 1회, 브라우저 캐시됨)`,
            "",
            pct
          );
        }
      );
      setStatus("ner", "WebAssembly ONNX 세션 초기화 중...", "", 95);
      session = await window.ort.InferenceSession.create(int8Bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    } catch (int8Err) {
      console.warn("INT8 WASM fallback to FP32:", int8Err);
      variantUsed = "FP32 Fallback";
      const fp32Bytes = await fetchBytesWithProgress(
        `${NER_BASE}/onnx/model_fp32.onnx`,
        (loaded, total) => {
          const mb = (loaded / 1048576).toFixed(1);
          const totMb = (total / 1048576).toFixed(1);
          const pct = 10 + (loaded / Math.max(1, total)) * 80;
          setStatus(
            "ner",
            `브라우저 호환 FP32 모델 다운로드 중... ${mb} / ${totMb} MB`,
            "",
            pct
          );
        }
      );
      setStatus("ner", "WebAssembly ONNX 세션 초기화 중...", "", 95);
      session = await window.ort.InferenceSession.create(fp32Bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    }

    const inputNames = new Set(session.inputNames);
    nerState = { session, tokenizer, id2label, numLabels, inputNames, variantUsed };
    return nerState;
  })().catch((err) => {
    nerLoadingPromise = null;
    throw err;
  });

  return nerLoadingPromise;
}

async function ensureVisionEngine() {
  if (visState) return visState;
  if (visLoadingPromise) return visLoadingPromise;

  visLoadingPromise = (async () => {
    configureOrt();
    setStatus("vis", "시각 PII 라벨맵 로드 중...", "", 5);

    const rawLabels = await fetch(`${VIS_BASE}/label_map.json`, { mode: "cors" }).then((r) => {
      if (!r.ok) throw new Error(`label_map.json 로드 실패 (${r.status})`);
      return r.json();
    });
    const id2label = {};
    for (const [k, v] of Object.entries(rawLabels)) {
      id2label[Number(k)] = String(v);
    }

    const onnxBytes = await fetchBytesWithProgress(
      `${VIS_BASE}/onnx/model.onnx`,
      (loaded, total) => {
        const mb = (loaded / 1048576).toFixed(1);
        const totMb = (total / 1048576).toFixed(1);
        const pct = 10 + (loaded / Math.max(1, total)) * 80;
        setStatus(
          "vis",
          `D-FINE-N 시각 PII 모델 다운로드 중... ${mb} / ${totMb} MB (최초 1회, 브라우저 캐시됨)`,
          "",
          pct
        );
      }
    );

    setStatus("vis", "WebAssembly ONNX 세션 초기화 중...", "", 95);
    const session = await window.ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    visState = {
      session,
      inputName: session.inputNames[0],
      id2label,
    };
    return visState;
  })().catch((err) => {
    visLoadingPromise = null;
    throw err;
  });

  return visLoadingPromise;
}

async function runNer() {
  const inputEl = document.getElementById("ner-input");
  const runBtn = document.getElementById("ner-run-btn");
  const text = inputEl.value;
  if (!text || !text.trim()) {
    setStatus("ner", "입력 텍스트를 넣어주세요.", "error");
    return;
  }

  runBtn.disabled = true;
  try {
    const engine = await ensureNerEngine();
    const minScore = Number(document.getElementById("ner-thr").value);
    const maskStyle = document.querySelector('input[name="mask-style"]:checked').value;

    const t0 = performance.now();
    const { ids: fullIds, offsets } = engine.tokenizer.encode(text);

    let entities = [];
    if (fullIds.length > 0) {
      const { starts, windows, contentMax } = buildSlidingWindows(fullIds, {
        maxLength: 256,
        stride: 224,
        clsId: engine.tokenizer.clsId,
        sepId: engine.tokenizer.sepId,
      });

      const windowLens = [];
      const windowLogitsList = [];

      for (const win of windows) {
        const seqLen = win.length;
        const idsArr = new BigInt64Array(seqLen);
        const maskArr = new BigInt64Array(seqLen);
        const typeArr = new BigInt64Array(seqLen);
        for (let i = 0; i < seqLen; i++) {
          idsArr[i] = BigInt(win[i]);
          maskArr[i] = 1n;
          typeArr[i] = 0n;
        }
        const feeds = {
          input_ids: new window.ort.Tensor("int64", idsArr, [1, seqLen]),
          attention_mask: new window.ort.Tensor("int64", maskArr, [1, seqLen]),
        };
        if (engine.inputNames.has("token_type_ids")) {
          feeds.token_type_ids = new window.ort.Tensor("int64", typeArr, [1, seqLen]);
        }
        const out = await engine.session.run(feeds);
        const logitsTensor = out.logits || out[engine.session.outputNames[0]];
        windowLens.push(seqLen);
        windowLogitsList.push(logitsTensor.data);
      }

      const merged = mergeWindowLogits(
        fullIds.length,
        engine.numLabels,
        starts,
        windowLens,
        windowLogitsList,
        contentMax
      );
      entities = decodeBioEntities(
        text,
        offsets,
        merged,
        engine.numLabels,
        engine.id2label,
        minScore
      );
    }

    const elapsedMs = performance.now() - t0;
    const { segments, maskedText } = formatSegmentsAndMask(text, entities, maskStyle);

    // Render highlighted segments safely via DOM (no innerHTML XSS)
    const hlBox = document.getElementById("ner-highlight");
    hlBox.textContent = "";
    for (const seg of segments) {
      if (!seg.entityType) {
        hlBox.appendChild(document.createTextNode(seg.text));
      } else {
        const st = ENTITY_STYLE[seg.entityType] || {
          bg: "#e2e8f0",
          border: "#94a3b8",
          text: "#1e293b",
        };
        const span = document.createElement("span");
        span.className = "ent-mark";
        span.style.backgroundColor = st.bg;
        span.style.borderColor = st.border;
        span.style.color = st.text;
        span.appendChild(document.createTextNode(seg.text));

        const tag = document.createElement("span");
        tag.className = "ent-tag";
        tag.textContent = seg.entityType;
        span.appendChild(tag);
        hlBox.appendChild(span);
      }
    }

    document.getElementById("ner-masked").value = maskedText;

    const tbody = document.getElementById("ner-table-body");
    tbody.textContent = "";
    if (entities.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "empty-cell";
      td.textContent = "탐지된 개인정보가 없습니다 (0건).";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      for (const ent of entities) {
        const tr = document.createElement("tr");
        const cells = [
          ent.entity_type,
          ent.text,
          `${ent.start}:${ent.end}`,
          ent.score.toFixed(4),
        ];
        for (const c of cells) {
          const td = document.createElement("td");
          td.textContent = c;
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
    }

    setStatus(
      "ner",
      `탐지 완료: ${entities.length}건 · 브라우저 로컬 추론 ${elapsedMs.toFixed(1)} ms (${engine.variantUsed})`,
      "ok"
    );
  } catch (err) {
    console.error(err);
    setStatus("ner", `오류 발생: ${err.message || err}`, "error");
  } finally {
    runBtn.disabled = false;
  }
}

function drawImageToTensor640(img) {
  const off = document.createElement("canvas");
  off.width = 640;
  off.height = 640;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, 640, 640);
  const rgba = ctx.getImageData(0, 0, 640, 640).data;

  const hw = 640 * 640;
  const chw = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    chw[i] = rgba[p] / 255.0;
    chw[hw + i] = rgba[p + 1] / 255.0;
    chw[2 * hw + i] = rgba[p + 2] / 255.0;
  }
  return new window.ort.Tensor("float32", chw, [1, 3, 640, 640]);
}

function renderVisionOutputs(img, dets, paddingPx) {
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;

  const prevCanvas = document.getElementById("vis-preview-canvas");
  prevCanvas.width = w;
  prevCanvas.height = h;
  const pCtx = prevCanvas.getContext("2d");
  pCtx.drawImage(img, 0, 0, w, h);

  const maskCanvas = document.getElementById("vis-masked-canvas");
  maskCanvas.width = w;
  maskCanvas.height = h;
  const mCtx = maskCanvas.getContext("2d");
  mCtx.drawImage(img, 0, 0, w, h);

  const lineW = Math.max(2, Math.round(Math.min(w, h) / 220));
  const fontSize = Math.max(13, Math.round(Math.min(w, h) / 38));
  pCtx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;

  for (const d of dets) {
    const x1 = Math.max(0, Math.round(d.x1));
    const y1 = Math.max(0, Math.round(d.y1));
    const x2 = Math.min(w, Math.round(d.x2));
    const y2 = Math.min(h, Math.round(d.y2));
    const col = BOX_COLORS[d.label] || "#ea580c";

    // Preview bounding box
    pCtx.strokeStyle = col;
    pCtx.lineWidth = lineW;
    pCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const tag = `${d.label} ${d.score.toFixed(2)}`;
    const tw = pCtx.measureText(tag).width + 10;
    const th = fontSize + 8;
    const ty = Math.max(th, y1);
    pCtx.fillStyle = col;
    pCtx.fillRect(x1, ty - th, Math.min(w - x1, tw), th);
    pCtx.fillStyle = "#ffffff";
    pCtx.fillText(tag, x1 + 5, ty - 5);

    // Solid black irreversible redaction
    const mx1 = Math.max(0, x1 - paddingPx);
    const my1 = Math.max(0, y1 - paddingPx);
    const mx2 = Math.min(w, x2 + paddingPx);
    const my2 = Math.min(h, y2 + paddingPx);
    mCtx.fillStyle = "#000000";
    mCtx.fillRect(mx1, my1, mx2 - mx1, my2 - my1);
  }
}

async function runVision() {
  if (!currentImage) {
    setStatus("vis", "먼저 이미지를 업로드하거나 가상 샘플을 클릭해 주세요.", "error");
    return;
  }

  const runBtn = document.getElementById("vis-run-btn");
  const dlBtn = document.getElementById("vis-download-btn");
  runBtn.disabled = true;

  try {
    const engine = await ensureVisionEngine();
    const thresholds = {
      STAMP: Number(document.getElementById("thr-stamp").value),
      SIGNATURE: Number(document.getElementById("thr-sig").value),
      ID_CARD: Number(document.getElementById("thr-id").value),
      LICENSE_PLATE: Number(document.getElementById("thr-plate").value),
    };
    const paddingPx = Number(document.getElementById("vis-pad").value);

    const t0 = performance.now();
    const inputTensor = drawImageToTensor640(currentImage);
    const out = await engine.session.run({ [engine.inputName]: inputTensor });
    const logitsT = out.logits || out[engine.session.outputNames[0]];
    const boxesT = out.pred_boxes || out[engine.session.outputNames[1]];

    const numQueries = logitsT.dims[1];
    const numClasses = logitsT.dims[2];
    const origW = currentImage.naturalWidth || currentImage.width;
    const origH = currentImage.naturalHeight || currentImage.height;

    const dets = postprocessDFine(
      logitsT.data,
      boxesT.data,
      numQueries,
      numClasses,
      origW,
      origH,
      engine.id2label,
      thresholds,
      0.55
    );
    const elapsedMs = performance.now() - t0;

    renderVisionOutputs(currentImage, dets, paddingPx);
    dlBtn.disabled = false;

    const tbody = document.getElementById("vis-table-body");
    tbody.textContent = "";
    if (dets.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 3;
      td.className = "empty-cell";
      td.textContent = "탐지된 시각 PII 영역이 없습니다 (0개).";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      for (const d of dets) {
        const tr = document.createElement("tr");
        const cells = [
          d.label,
          d.score.toFixed(4),
          `(${Math.round(d.x1)}, ${Math.round(d.y1)}) ~ (${Math.round(d.x2)}, ${Math.round(d.y2)})`,
        ];
        for (const c of cells) {
          const td = document.createElement("td");
          td.textContent = c;
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
    }

    setStatus(
      "vis",
      `탐지 완료: ${dets.length}개 영역 · 브라우저 로컬 추론 ${elapsedMs.toFixed(1)} ms (D-FINE-N FP32)`,
      "ok"
    );
  } catch (err) {
    console.error(err);
    setStatus("vis", `오류 발생: ${err.message || err}`, "error");
  } finally {
    runBtn.disabled = false;
  }
}

function loadImageFromSrc(src, autoRun = true) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    currentImage = img;
    renderVisionOutputs(img, [], 0);
    if (autoRun) {
      runVision();
    }
  };
  img.onerror = () => {
    setStatus("vis", "이미지를 불러오지 못했습니다.", "error");
  };
  img.src = src;
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus("vis", "이미지 파일(JPG/PNG/WebP)만 업로드할 수 있습니다.", "error");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => loadImageFromSrc(reader.result, true);
  reader.readAsDataURL(file);
}

function initUI() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `panel-${target}`);
      });
    });
  });

  // Render Text Examples
  const exWrap = document.getElementById("ner-examples");
  for (const ex of TEXT_EXAMPLES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "example-chip";
    const strong = document.createElement("strong");
    strong.textContent = ex.title;
    const body = document.createTextNode(ex.text);
    btn.appendChild(strong);
    btn.appendChild(body);
    btn.addEventListener("click", () => {
      document.getElementById("ner-input").value = ex.text;
      runNer();
    });
    exWrap.appendChild(btn);
  }

  // NER controls
  const nerThr = document.getElementById("ner-thr");
  nerThr.addEventListener("input", () => {
    document.getElementById("ner-thr-val").textContent = Number(nerThr.value).toFixed(2);
  });
  document.getElementById("ner-run-btn").addEventListener("click", runNer);
  document.getElementById("ner-clear-btn").addEventListener("click", () => {
    document.getElementById("ner-input").value = "";
    document.getElementById("ner-highlight").textContent = "탐지 결과가 여기에 색상별로 표시됩니다.";
    document.getElementById("ner-masked").value = "";
  });
  document.getElementById("ner-copy-btn").addEventListener("click", async () => {
    const val = document.getElementById("ner-masked").value;
    if (!val) return;
    try {
      await navigator.clipboard.writeText(val);
      const btn = document.getElementById("ner-copy-btn");
      btn.textContent = "복사됨!";
      setTimeout(() => (btn.textContent = "복사"), 1200);
    } catch {
      document.getElementById("ner-masked").select();
      document.execCommand("copy");
    }
  });

  // Vision sliders
  const bindSlider = (id, labelId, suffix = "") => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      const val = suffix ? `${el.value}${suffix}` : Number(el.value).toFixed(2);
      document.getElementById(labelId).textContent = val;
    });
  };
  bindSlider("thr-stamp", "thr-stamp-val");
  bindSlider("thr-sig", "thr-sig-val");
  bindSlider("thr-id", "thr-id-val");
  bindSlider("thr-plate", "thr-plate-val");
  bindSlider("vis-pad", "vis-pad-val", " px");

  // Dropzone & file input
  const dropzone = document.getElementById("vis-dropzone");
  const fileInput = document.getElementById("vis-file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) handleFile(e.dataTransfer.files[0]);
  });

  // Clipboard image paste support when Vision tab is active
  window.addEventListener("paste", (e) => {
    if (!document.getElementById("panel-vision").classList.contains("active")) return;
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        handleFile(item.getAsFile());
        break;
      }
    }
  });

  // Vision sample cards
  document.querySelectorAll(".sample-card").forEach((card) => {
    card.addEventListener("click", () => {
      loadImageFromSrc(card.dataset.sample, true);
    });
  });

  document.getElementById("vis-run-btn").addEventListener("click", runVision);
  document.getElementById("vis-download-btn").addEventListener("click", () => {
    const canvas = document.getElementById("vis-masked-canvas");
    const link = document.createElement("a");
    link.download = "komask_redacted.png";
    link.href = canvas.toDataURL("image/png");
    link.click();
  });
}

initUI();
