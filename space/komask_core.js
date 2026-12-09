/**
 * KoMask Pure-JS Core Inference Utilities (Browser + Node.js compatible)
 *
 * Mirrors the exact logic of:
 *   - korean-pii-koelectra-small-ner-komask/inference_onnx.py
 *   - korean-pii-dfine-n-vision-komask/inference_onnx.py
 */

export const LONG_JOSA_RE =
  /(?:한테서|한테는|한테도|한테|에게서|에게는|에게도|에게|께서|에서|으로|로부터|부터|까지|처럼|보다|이랑은|이랑도|이랑|랑은|랑도|하고|보고|더러|조차|마저|밖에|같이|만큼|입니다|이에요|예요|이야|이라서|이라고|이라는|이라며|이나|이든|이든지|이죠|이네|이구나|이군요|이네요|이잖아|이거든요)$/;
export const SHORT_JOSA_RE = /(?:은|는|이|가|을|를|의|와|과|도|만|로|랑|께|야|아|나|든|죠|네)$/;
export const COMPOUND_SURNAMES = [
  "남궁",
  "선우",
  "제갈",
  "황보",
  "사공",
  "독고",
  "서문",
];
export const PUNCT_STRIP = new Set(Array.from(" ,.;:{}<>\"'·•"));

export const DEFAULT_VISION_THRESHOLDS = {
  STAMP: 0.48,
  SIGNATURE: 0.48,
  ID_CARD: 0.50,
  LICENSE_PLATE: 0.45,
};

function isWhitespaceCodePoint(cp, ch) {
  if (cp === 0x20 || cp === 0x09 || cp === 0x0a || cp === 0x0d) return true;
  return /\p{Zs}/u.test(ch);
}

function isControlCodePoint(cp, ch) {
  if (cp === 0x09 || cp === 0x0a || cp === 0x0d) return false;
  if (cp === 0x00 || cp === 0xfffd) return true;
  return /[\p{Cc}\p{Cf}\p{Cn}\p{Co}]/u.test(ch);
}

function isChineseCodePoint(cp) {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isBertPunctuation(cp, ch) {
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return /\p{P}/u.test(ch);
}

/**
 * Exact JS implementation of KoELECTRA-v3 tokenizer:
 *   BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=False)
 * + BertPreTokenizer
 * + WordPiece(unk="[UNK]", prefix="##", max_input_chars_per_word=100)
 */
export class WordPieceTokenizer {
  constructor(vocabText, options = {}) {
    this.vocab = new Map();
    const lines = vocabText.replace(/\r\n/g, "\n").split("\n");
    for (let i = 0; i < lines.length; i++) {
      if (lines[i].length > 0) {
        this.vocab.set(lines[i], i);
      }
    }
    this.unkToken = options.unkToken ?? "[UNK]";
    this.clsToken = options.clsToken ?? "[CLS]";
    this.sepToken = options.sepToken ?? "[SEP]";
    this.padToken = options.padToken ?? "[PAD]";
    this.prefix = options.prefix ?? "##";
    this.maxInputCharsPerWord = options.maxInputCharsPerWord ?? 100;

    this.unkId = this.vocab.get(this.unkToken) ?? 1;
    this.clsId = this.vocab.get(this.clsToken) ?? 2;
    this.sepId = this.vocab.get(this.sepToken) ?? 3;
    this.padId = this.vocab.get(this.padToken) ?? 0;
  }

  _preTokenize(text) {
    const preTokens = [];
    let curChars = [];

    const flush = () => {
      if (curChars.length > 0) {
        preTokens.push({
          chars: curChars,
          start: curChars[0].start,
          end: curChars[curChars.length - 1].end,
        });
        curChars = [];
      }
    };

    let idx = 0;
    while (idx < text.length) {
      const cp = text.codePointAt(idx);
      const step = cp > 0xffff ? 2 : 1;
      const ch = text.slice(idx, idx + step);
      const nextIdx = idx + step;

      if (isControlCodePoint(cp, ch)) {
        // BertNormalizer clean_text removes control chars in-place
        idx = nextIdx;
        continue;
      }
      if (isWhitespaceCodePoint(cp, ch)) {
        flush();
        idx = nextIdx;
        continue;
      }
      if (isChineseCodePoint(cp) || isBertPunctuation(cp, ch)) {
        flush();
        preTokens.push({
          chars: [{ ch, start: idx, end: nextIdx }],
          start: idx,
          end: nextIdx,
        });
        idx = nextIdx;
        continue;
      }

      curChars.push({ ch, start: idx, end: nextIdx });
      idx = nextIdx;
    }
    flush();
    return preTokens;
  }

  encode(text) {
    const ids = [];
    const offsets = [];
    const preTokens = this._preTokenize(text);

    for (const pt of preTokens) {
      const chars = pt.chars;
      if (chars.length > this.maxInputCharsPerWord) {
        ids.push(this.unkId);
        offsets.push([pt.start, pt.end]);
        continue;
      }

      let isBad = false;
      let start = 0;
      const subTokens = [];

      while (start < chars.length) {
        let end = chars.length;
        let foundId = -1;
        while (start < end) {
          let substr = "";
          for (let k = start; k < end; k++) substr += chars[k].ch;
          if (start > 0) substr = this.prefix + substr;
          const vid = this.vocab.get(substr);
          if (vid !== undefined) {
            foundId = vid;
            break;
          }
          end -= 1;
        }
        if (foundId === -1) {
          isBad = true;
          break;
        }
        subTokens.push({
          id: foundId,
          start: chars[start].start,
          end: chars[end - 1].end,
        });
        start = end;
      }

      if (isBad) {
        ids.push(this.unkId);
        offsets.push([pt.start, pt.end]);
      } else {
        for (const st of subTokens) {
          ids.push(st.id);
          offsets.push([st.start, st.end]);
        }
      }
    }

    return { ids, offsets };
  }
}

export function buildSlidingWindows(
  fullIds,
  { maxLength = 256, stride = 224, clsId = 2, sepId = 3 } = {}
) {
  const nToks = fullIds.length;
  const contentMax = maxLength - 2;
  const contentStride = Math.min(stride, contentMax);
  const starts = [];
  const windows = [];
  let pos = 0;

  while (pos < nToks) {
    const end = Math.min(nToks, pos + contentMax);
    starts.push(pos);
    const win = new Array(end - pos + 2);
    win[0] = clsId;
    for (let i = pos; i < end; i++) {
      win[i - pos + 1] = fullIds[i];
    }
    win[win.length - 1] = sepId;
    windows.push(win);
    if (end === nToks) break;
    pos += contentStride;
  }

  return { starts, windows, contentMax };
}

/**
 * Merge overlapping sliding-window logits preferring tokens closer to window center.
 * windowLogitsList[w] is a Float32Array of shape [winLen * numLabels].
 */
export function mergeWindowLogits(
  nToks,
  numLabels,
  starts,
  windowLens,
  windowLogitsList,
  contentMax
) {
  const merged = new Float32Array(nToks * numLabels);
  const bestDist = new Int32Array(nToks).fill(-1);

  for (let w = 0; w < starts.length; w++) {
    const ws = starts[w];
    const winLen = windowLens[w];
    const wlen = winLen - 2; // strip [CLS] and [SEP]
    const wLogits = windowLogitsList[w];

    for (let li = 0; li < wlen; li++) {
      const gi = ws + li;
      let dist = Math.min(li, wlen - 1 - li);
      if (ws === 0 && li < Math.floor(contentMax / 2)) {
        dist = Math.max(dist, Math.floor(contentMax / 2));
      }
      if (ws + wlen === nToks && li > Math.floor(wlen / 2)) {
        dist = Math.max(dist, Math.floor(contentMax / 2));
      }
      if (dist > bestDist[gi]) {
        bestDist[gi] = dist;
        const srcOff = (li + 1) * numLabels;
        const dstOff = gi * numLabels;
        for (let c = 0; c < numLabels; c++) {
          merged[dstOff + c] = wLogits[srcOff + c];
        }
      }
    }
  }
  return merged;
}

export function decodeBioEntities(
  text,
  offsets,
  mergedLogits,
  numLabels,
  id2label,
  minScore = 0.55
) {
  const nToks = offsets.length;
  const predIds = new Int32Array(nToks);
  const predScores = new Float32Array(nToks);

  for (let i = 0; i < nToks; i++) {
    const base = i * numLabels;
    let maxVal = -Infinity;
    let bestC = 0;
    for (let c = 0; c < numLabels; c++) {
      const v = mergedLogits[base + c];
      if (v > maxVal) {
        maxVal = v;
        bestC = c;
      }
    }
    let sumExp = 0;
    for (let c = 0; c < numLabels; c++) {
      sumExp += Math.exp(mergedLogits[base + c] - maxVal);
    }
    predIds[i] = bestC;
    predScores[i] = 1.0 / Math.max(sumExp, 1e-12); // exp(maxVal - maxVal) / sumExp
  }

  const rawSpans = [];
  let curType = null;
  let curS = 0;
  let curE = 0;
  let curSc = [];

  const flush = () => {
    if (curType !== null && curE > curS) {
      rawSpans.push({ entityType: curType, start: curS, end: curE, scores: curSc });
    }
    curType = null;
    curSc = [];
  };

  for (let i = 0; i < nToks; i++) {
    const lbl = id2label[predIds[i]] ?? "O";
    const [cs, ce] = offsets[i];
    if (ce <= cs) continue;
    const sc = predScores[i];
    if (lbl === "O") {
      flush();
      continue;
    }
    const dash = lbl.indexOf("-");
    const pfx = lbl.slice(0, dash);
    const et = lbl.slice(dash + 1);
    if (pfx === "B") {
      flush();
      curType = et;
      curS = cs;
      curE = ce;
      curSc = [sc];
    } else if (pfx === "I" && curType === et && cs <= curE + 2) {
      curE = ce;
      curSc.push(sc);
    } else {
      flush();
      curType = et;
      curS = cs;
      curE = ce;
      curSc = [sc];
    }
  }
  flush();

  const entities = [];
  for (const sp of rawSpans) {
    const meanSc =
      sp.scores.reduce((acc, v) => acc + v, 0) / Math.max(1, sp.scores.length);
    if (meanSc < minScore) continue;

    let s = sp.start;
    let e = sp.end;
    while (s < e && PUNCT_STRIP.has(text[s])) s++;
    while (e > s && PUNCT_STRIP.has(text[e - 1])) e--;
    if (e <= s) continue;

    let span = text.slice(s, e);
    const et = sp.entityType;
    if ((et === "PERSON" || et === "ORG" || et === "TITLE") && span.length >= 3) {
      const ml = LONG_JOSA_RE.exec(span);
      if (ml && ml.index >= 2) {
        e = s + ml.index;
        span = text.slice(s, e);
      } else if (
        et === "PERSON" &&
        span.length >= 4 &&
        !COMPOUND_SURNAMES.some((csn) => span.startsWith(csn))
      ) {
        const ms = SHORT_JOSA_RE.exec(span);
        if (ms && ms.index >= 2) {
          e = s + ms.index;
          span = text.slice(s, e);
        }
      }
    }
    if (span.length < 2) continue;

    entities.push({
      entity_type: et,
      text: span,
      start: s,
      end: e,
      score: Math.round(meanSc * 10000) / 10000,
    });
  }

  return entities;
}

export function formatSegmentsAndMask(text, entities, maskStyle = "[ENTITY_TYPE]") {
  const sorted = [...entities].sort((a, b) => a.start - b.start);
  const segments = [];
  const maskedParts = [];
  let cursor = 0;

  for (const ent of sorted) {
    if (ent.start < cursor) continue;
    if (ent.start > cursor) {
      const plain = text.slice(cursor, ent.start);
      segments.push({ text: plain, entityType: null });
      maskedParts.push(plain);
    }
    const spanTxt = text.slice(ent.start, ent.end);
    segments.push({ text: spanTxt, entityType: ent.entity_type, score: ent.score });
    if (maskStyle === "***") {
      maskedParts.push("*".repeat(Math.max(3, spanTxt.length)));
    } else {
      maskedParts.push(`[${ent.entity_type}]`);
    }
    cursor = ent.end;
  }

  if (cursor < text.length) {
    const tail = text.slice(cursor);
    segments.push({ text: tail, entityType: null });
    maskedParts.push(tail);
  }

  return { segments, maskedText: maskedParts.join("") };
}

function boxIou(a, b) {
  const interW = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const interH = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = interW * interH;
  if (inter <= 0) return 0;
  const aa = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const ab = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / Math.max(1e-6, aa + ab - inter);
}

export function postprocessDFine(
  logitsData,
  boxesData,
  numQueries,
  numClasses,
  origW,
  origH,
  id2label,
  thresholds = DEFAULT_VISION_THRESHOLDS,
  nmsIou = 0.55
) {
  const minThr = Math.min(...Object.values(thresholds));
  const total = numQueries * numClasses;
  const candidates = [];

  for (let idx = 0; idx < total; idx++) {
    const raw = Math.max(-40, Math.min(40, logitsData[idx]));
    const sc = 1.0 / (1.0 + Math.exp(-raw));
    if (sc < minThr) continue;
    const cid = idx % numClasses;
    const qid = Math.floor(idx / numClasses);
    const label = id2label[cid];
    if (sc < (thresholds[label] ?? 0.5)) continue;

    const bOff = qid * 4;
    const cx = boxesData[bOff];
    const cy = boxesData[bOff + 1];
    const bw = boxesData[bOff + 2];
    const bh = boxesData[bOff + 3];

    const x1 = Math.max(0, Math.min(origW, (cx - 0.5 * bw) * origW));
    const y1 = Math.max(0, Math.min(origH, (cy - 0.5 * bh) * origH));
    const x2 = Math.max(0, Math.min(origW, (cx + 0.5 * bw) * origW));
    const y2 = Math.max(0, Math.min(origH, (cy + 0.5 * bh) * origH));
    if (x2 - x1 < 8.0 || y2 - y1 < 8.0) continue;

    candidates.push({
      label,
      score: Math.round(sc * 10000) / 10000,
      x1: Math.round(x1 * 10) / 10,
      y1: Math.round(y1 * 10) / 10,
      x2: Math.round(x2 * 10) / 10,
      y2: Math.round(y2 * 10) / 10,
    });
  }

  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const d of candidates) {
    if (kept.some((k) => k.label === d.label && boxIou(d, k) >= nmsIou)) {
      continue;
    }
    kept.push(d);
  }
  return kept;
}
