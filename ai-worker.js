/* Photo Selects optional AI worker.
   Runs three opt-in models off the main thread:
   - DINOv2-small (image embeddings for duplicate detection)
   - SigLIP base patch16-224 (zero-shot categories)
   - YuNet + SFace (face detection + person grouping)
   Photos arrive as ImageBitmaps from the page and never leave the browser.
   Models download from CDN/Hugging Face once, then come from browser cache. */
"use strict";

var TJS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";
var ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js";
var ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
var YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx";
var SFACE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx";

var tjs = null, dinoPipe = null;
var ort = null, yunet = null, sface = null;
var cancelled = false;

function post(msg, transfer){ self.postMessage(msg, transfer || []); }
function progress(task, done, total, note){ post({ type:"progress", task:task, done:done, total:total, note:note || "" }); }

async function loadTJS(){
  if(tjs) return tjs;
  tjs = await import(TJS_URL);
  tjs.env.allowLocalModels = false;
  tjs.env.useBrowserCache = true;
  return tjs;
}
async function makePipe(task, model){
  var T = await loadTJS();
  var opts = { dtype:"q8" };
  // WebGPU when available, WASM otherwise. q8 on WebGPU can be flaky on
  // some drivers, so any failure falls back to WASM.
  try{
    if(self.navigator && navigator.gpu){
      return await T.pipeline(task, model, Object.assign({ device:"webgpu" }, opts));
    }
  }catch(e){ /* fall through to WASM */ }
  return await T.pipeline(task, model, opts);
}
function bitmapToRawImage(T, bitmap){
  var c = new OffscreenCanvas(bitmap.width, bitmap.height);
  var ctx = c.getContext("2d", { willReadFrequently:true });
  ctx.drawImage(bitmap, 0, 0);
  var d = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  return new T.RawImage(new Uint8ClampedArray(d.data), bitmap.width, bitmap.height, 4);
}
function norm(v){
  var s = 0; for(var i=0;i<v.length;i++) s += v[i]*v[i];
  s = Math.sqrt(s) || 1;
  var out = new Float32Array(v.length);
  for(var j=0;j<v.length;j++) out[j] = v[j]/s;
  return out;
}

async function runDino(items){
  if(!dinoPipe) dinoPipe = await makePipe("image-feature-extraction", "Xenova/dinov2-small");
  var T = tjs;
  for(var i=0;i<items.length;i++){
    if(cancelled) return;
    var it = items[i];
    try{
      var img = bitmapToRawImage(T, it.bitmap);
      var out = await dinoPipe(img);
      var vec = norm(Float32Array.from(out.data.slice(0, out.dims[out.dims.length-1])));
      post({ type:"result", task:"dino", id:it.id, vec:vec }, [vec.buffer]);
    }catch(e){
      post({ type:"result", task:"dino", id:it.id, error:String(e && e.message || e) });
    }
    if(it.bitmap.close) it.bitmap.close();
    progress("dino", i+1, items.length);
  }
}

/* SigLIP split route: text embeddings once, vision per photo (~5x faster
   than the pipeline, which re-runs the text tower every photo).
   Scores are cosines (sigmoid scores run tiny and don't rank well). */
var siglipText = null, siglipVision = null, siglipProc = null;
async function runSiglip(items, labels){
  var T = await loadTJS();
  var M = "Xenova/siglip-base-patch16-224";
  if(!siglipVision){
    var tok = await T.AutoTokenizer.from_pretrained(M);
    siglipProc = await T.AutoProcessor.from_pretrained(M);
    var tm = await T.SiglipTextModel.from_pretrained(M, { dtype:"q8" });
    siglipVision = await T.SiglipVisionModel.from_pretrained(M, { dtype:"q8" });
    var texts = labels.map(function(l){ return "This is a photo of " + l; });
    var out = await tm(tok(texts, { padding:"max_length", truncation:true }));
    var data = out.pooler_output.data, dim = out.pooler_output.dims[1];
    siglipText = labels.map(function(l, i){ return norm(Float32Array.from(data.slice(i*dim, (i+1)*dim))); });
    if(tm.dispose) tm.dispose();
  }
  for(var i=0;i<items.length;i++){
    if(cancelled) return;
    var it = items[i];
    try{
      var img = bitmapToRawImage(T, it.bitmap);
      var res = await siglipVision(await siglipProc(img));
      var emb = norm(Float32Array.from(res.pooler_output.data));
      var scores = {};
      labels.forEach(function(l, j){
        var s2 = 0; for(var k=0;k<emb.length;k++) s2 += emb[k]*siglipText[j][k];
        scores[l] = s2;
      });
      post({ type:"result", task:"siglip", id:it.id, scores:scores });
    }catch(e){
      post({ type:"result", task:"siglip", id:it.id, error:String(e && e.message || e) });
    }
    if(it.bitmap.close) it.bitmap.close();
    progress("siglip", i+1, items.length);
  }
}

/* ---------- YuNet + SFace via onnxruntime-web ---------- */
async function loadOrt(){
  if(ort) return ort;
  importScripts(ORT_URL);
  ort = self.ort;
  ort.env.wasm.wasmPaths = ORT_WASM;
  ort.env.wasm.numThreads = 1; // GitHub Pages sends no COOP/COEP, so threaded WASM is unavailable
  ort.env.logLevel = "error";
  return ort;
}
async function cachedFetch(url){
  try{
    var cache = await caches.open("photoselects-models-v1");
    var hit = await cache.match(url);
    if(hit) return await hit.arrayBuffer();
    var resp = await fetch(url);
    if(!resp.ok) throw new Error("download failed (" + resp.status + ")");
    try{ await cache.put(url, resp.clone()); }catch(e){}
    return await resp.arrayBuffer();
  }catch(e){
    var r2 = await fetch(url);
    if(!r2.ok) throw new Error("download failed (" + r2.status + ")");
    return await r2.arrayBuffer();
  }
}
async function loadFaceModels(){
  await loadOrt();
  if(!yunet){
    var yb = await cachedFetch(YUNET_URL);
    yunet = await ort.InferenceSession.create(yb, { executionProviders:["wasm"] });
  }
  if(!sface){
    var sb = await cachedFetch(SFACE_URL);
    sface = await ort.InferenceSession.create(sb, { executionProviders:["wasm"] });
  }
}
function iou(a, b){
  var x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  var x2 = Math.min(a.x+a.w, b.x+b.w), y2 = Math.min(a.y+a.h, b.y+b.h);
  var inter = Math.max(0, x2-x1) * Math.max(0, y2-y1);
  return inter / (a.w*a.h + b.w*b.h - inter || 1);
}
/* YuNet decode: strides 8/16/32, cls/obj/bbox/kps heads. Input is the
   image letterboxed to 640x640, BGR, 0-255. */
async function detectFaces(bitmap){
  var S = 640;
  var scale = Math.min(S/bitmap.width, S/bitmap.height);
  var w = Math.round(bitmap.width*scale), h = Math.round(bitmap.height*scale);
  var ox = (S-w)/2, oy = (S-h)/2;
  var c = new OffscreenCanvas(S, S);
  var ctx = c.getContext("2d", { willReadFrequently:true });
  ctx.fillStyle = "#000"; ctx.fillRect(0,0,S,S);
  ctx.drawImage(bitmap, ox, oy, w, h);
  var d = ctx.getImageData(0,0,S,S).data;
  var input = new Float32Array(3*S*S);
  for(var i=0;i<S*S;i++){
    input[i] = d[i*4+2];            // B
    input[S*S+i] = d[i*4+1];        // G
    input[2*S*S+i] = d[i*4];        // R
  }
  var feeds = {};
  feeds[yunet.inputNames[0]] = new ort.Tensor("float32", input, [1,3,S,S]);
  var out = await yunet.run(feeds);
  var faces = [];
  [8,16,32].forEach(function(stride){
    var cls = out["cls_"+stride].data, obj = out["obj_"+stride].data;
    var bbox = out["bbox_"+stride].data, kps = out["kps_"+stride].data;
    var cols = S/stride;
    for(var idx=0; idx<cls.length; idx++){
      var score = Math.sqrt(Math.max(0, cls[idx]) * Math.max(0, obj[idx]));
      if(score < 0.6) continue;
      var cx = (idx % cols + bbox[idx*4]) * stride;
      var cy = (Math.floor(idx/cols) + bbox[idx*4+1]) * stride;
      var fw = Math.exp(bbox[idx*4+2]) * stride;
      var fh = Math.exp(bbox[idx*4+3]) * stride;
      var lm = [];
      for(var k=0;k<5;k++){
        lm.push({ x:((idx%cols + kps[idx*10+k*2]) * stride - ox) / scale,
                  y:((Math.floor(idx/cols) + kps[idx*10+k*2+1]) * stride - oy) / scale });
      }
      faces.push({ x:(cx-fw/2-ox)/scale, y:(cy-fh/2-oy)/scale, w:fw/scale, h:fh/scale,
                   score:score, lm:lm });
    }
  });
  faces.sort(function(a,b){ return b.score-a.score; });
  var kept = [];
  faces.forEach(function(f){
    if(kept.every(function(k){ return iou(f,k) < 0.3; })) kept.push(f);
  });
  return kept.slice(0, 20);
}
/* Align face to the standard 112x112 template with a similarity transform
   (least squares over the 5 landmarks), then SFace embedding. */
var TEMPLATE = [[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]];
function similarity(src, dst){
  var n = src.length, mx=0, my=0, ux=0, uy=0, i;
  for(i=0;i<n;i++){ mx+=src[i].x; my+=src[i].y; ux+=dst[i][0]; uy+=dst[i][1]; }
  mx/=n; my/=n; ux/=n; uy/=n;
  var a=0, b=0, den=0;
  for(i=0;i<n;i++){
    var x=src[i].x-mx, y=src[i].y-my, u=dst[i][0]-ux, v=dst[i][1]-uy;
    a += x*u + y*v; b += x*v - y*u; den += x*x + y*y;
  }
  a/=den; b/=den;
  return { a:a, b:b, tx:ux-(a*mx-b*my), ty:uy-(b*mx+a*my) };
}
async function faceEmbedding(bitmap, face){
  var t = similarity(face.lm, TEMPLATE);
  var c = new OffscreenCanvas(112,112);
  var ctx = c.getContext("2d", { willReadFrequently:true });
  ctx.setTransform(t.a, t.b, -t.b, t.a, t.tx, t.ty);
  ctx.drawImage(bitmap, 0, 0);
  var d = ctx.getImageData(0,0,112,112).data;
  var input = new Float32Array(3*112*112);
  for(var i=0;i<112*112;i++){
    input[i] = d[i*4+2];
    input[112*112+i] = d[i*4+1];
    input[2*112*112+i] = d[i*4];
  }
  var feeds = {};
  feeds[sface.inputNames[0]] = new ort.Tensor("float32", input, [1,3,112,112]);
  var out = await sface.run(feeds);
  return norm(Float32Array.from(out[sface.outputNames[0]].data));
}
async function runFaces(items){
  await loadFaceModels();
  for(var i=0;i<items.length;i++){
    if(cancelled) return;
    var it = items[i];
    try{
      var faces = await detectFaces(it.bitmap);
      var embs = [];
      for(var f=0; f<faces.length; f++){
        if(faces[f].w < 32 || faces[f].h < 32) continue; // too small to trust
        var vec = await faceEmbedding(it.bitmap, faces[f]);
        embs.push({ vec:vec, score:faces[f].score });
      }
      var transfer = embs.map(function(e){ return e.vec.buffer; });
      post({ type:"result", task:"faces", id:it.id, faces:embs }, transfer);
    }catch(e){
      post({ type:"result", task:"faces", id:it.id, error:String(e && e.message || e) });
    }
    if(it.bitmap.close) it.bitmap.close();
    progress("faces", i+1, items.length);
  }
}

self.onmessage = async function(e){
  var m = e.data;
  if(m.type === "cancel"){ cancelled = true; return; }
  if(m.type !== "run") return;
  cancelled = false;
  try{
    if(m.task === "dino") await runDino(m.items);
    else if(m.task === "siglip") await runSiglip(m.items, m.labels);
    else if(m.task === "faces") await runFaces(m.items);
    post({ type:"done", task:m.task, cancelled:cancelled });
  }catch(err){
    post({ type:"error", task:m.task, error:String(err && err.message || err) });
  }
};
