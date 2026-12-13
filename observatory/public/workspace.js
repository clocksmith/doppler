// The one page: a prompt with a model already chosen, and a recorded answer
// already below it, so there is something to pick apart before any download.
// Everything else opens from there: the Model chip holds model choice, saved
// models and the precision comparison; Look inside (or picking a word) holds
// every view of the run, following one shared selection. It speaks plainly
// until Technical details is on, which adds the exact maths, run IDs, saved
// runs and comparison. Recording needs WebGPU; recorded runs and saved files
// open without it.

import { loadFlags } from './flags.js';
import { describeDevice } from './run.js';
import { take } from './handoff.js';
import { describeRuntime, loadRuntimeChoice } from './runtimes.js';
import { answerIndex, availableViews, choiceVectors, createRun, forkRequest, sequencePosition, serializeRun, validateRun } from './shared-run.js';
import { createSelection } from './selection.js';
import { $, h, percent, visible } from './viz/dom.js';
import { answerSignals, averageChoices, closestCall, DIVERSITY_WINDOW, effectiveChoices, perplexity } from './viz/signals.js';
import { layoutAnswer } from './viz/answer-text.js';
import { renderForestTree, renderTokenPanel } from './views/forest.js';
import { renderJourney } from './views/journey.js';
import { renderActivity } from './views/activity.js';
import { renderAttention } from './views/attention.js';
import { renderMemory } from './views/memory.js';
import { renderGearbox } from './views/gearbox.js';
import { renderAtlas } from './views/atlas.js';
import { renderFaultline } from './views/faultline.js';
import { readRecordingBlob, readRecordingJson } from '/doppler/demo/ui/recording-import.js';
import { retain, downloadFile, retainedBytes, retainedLimit } from './run-files.js';
import { assertRunModel, validateProjection } from './projection-contract.js';

const DEMO = '/doppler/demo';
// The download offered for the recorded answer's activity (assets/activity-example.json.gz).
const EXAMPLE_SIZE = '15 MB';
// The model a first visit answers with: small, and quick to download.
const DEFAULT_MODEL = 'qwen-3-5-0-8b-q4k-ehaf16';
// The runtime profile that asks for 16-bit activations on unchanged weights.
const F16_PROFILE = 'profiles/demo-f16-comparison';
// Answer length: long enough that simple answers finish; Continue doubles it up to the most.
const MAX_LENGTH = 1024;
// In the order of VIEW_IDS (shared-run.js), which decides which ones a run can draw.
// A view with a `plain` name can say what it shows in everyday words; the others
// wait for Technical details.
const VIEWS = [
  { id: 'activity', label: 'Activity', plain: 'Activity', render: renderActivity },
  { id: 'journey', label: 'Layer journey', render: renderJourney },
  { id: 'attention', label: 'Attention', plain: 'What it looked back at', render: renderAttention },
  { id: 'memory', label: 'Memory (KV cache)', render: renderMemory },
  { id: 'gearbox', label: 'Gearbox (FFN)', render: renderGearbox },
  { id: 'forest', label: 'Branches', plain: 'Branches', render: null },
  { id: 'atlas', label: 'Candidates', render: renderAtlas },
];
// Why a view is not offered for the shown run, as the one line under the views says it.
const MISSING = {
  'example-activity': 'until you open the recorded activity in Activity',
  'larger-recording': 'unless the Model panel records attention, memory and weights',
  'not-captured': 'because this recording lacks them',
  'no-layer-outputs': 'because this run has no layer outputs',
  'no-branches': 'until you branch from a word',
  'no-candidates': 'because no alternatives were recorded',
};

const viewLabel = (view) => (state.technical ? view.label : view.plain);
const offered = (id) => state.technical || Boolean(VIEWS.find((view) => view.id === id).plain);

const selection = createSelection();
const state = {
  runs: [],
  live: null, // { prompt, tokens } while an answer streams in
  view: 'activity',
  device: null,
  choice: null,
  runtime: null, // { dr, version, commit, channel, selection }
  model: null,
  busy: false,
  abort: null, // stops the answer being generated
  saved: new Set(),
  downloads: new Set(),
  retained: new Map(),
  partialSaved: false,
  partialDownload: false,
  importing: null,
  projections: new Map(),
  exampleRun: null,
  unavailable: '', // why this browser cannot answer, once known
  restoreView: null, // a view remembered from an earlier visit, shown once its recording is open
  inside: false, // Look inside is open
  technical: false, // exact maths, run IDs, saved runs and comparison are shown
  here: new Set(), // ids of the runs this device answered during this visit
};

// Plain words by default. The choice is remembered in this browser.
const TECHNICAL_KEY = 'doppler.page.technical';
function setTechnical(on) {
  state.technical = Boolean(on);
  try { localStorage.setItem(TECHNICAL_KEY, state.technical ? '1' : '0'); } catch { /* the choice lasts for this visit */ }
  render();
}

const WEBGPU_BROWSERS = 'Use a recent Chrome or Edge on desktop or Android, or Safari 26 on macOS or iOS. You can still look inside the recorded answer below.';
const needsWebGpu = (webgpu) => `This browser can’t run models here: ${webgpu === 'unavailable' ? 'it has no WebGPU' : 'it has WebGPU but gave no graphics adapter'}. ${WEBGPU_BROWSERS}`;

// Remembered within this tab, so leaving for Benchmark and coming back keeps your place.
const PLACE_KEY = 'doppler.explore.place';
function savePlace() {
  const run = shown();
  try {
    sessionStorage.setItem(PLACE_KEY, JSON.stringify({
      example: run?.kind === 'recorded-example', activity: Boolean(run?.kind === 'recorded-example' && run.layerOutputs),
      position: selection.get().position, layer: selection.get().layer, view: state.restoreView ?? state.view,
      lost: state.runs.filter((item) => item.kind !== 'recorded-example').length, inside: state.inside,
    }));
  } catch { /* storage unavailable: the page still works */ }
}
function readPlace() {
  try { return JSON.parse(sessionStorage.getItem(PLACE_KEY) ?? 'null'); } catch { return null; }
}

const shown = () => state.runs.find((run) => run.id === selection.get().runId) ?? null;

// What a run's answer reads as. A branch inherits the words before its fork from
// the run it continues (with their recorded probabilities and candidates), puts
// one other word there, then generates its own. Display index k is sequence
// position base + k in the shown run.
function displayOf(run, seen = new Set()) {
  const own = run.tokens.map((token, i) => ({ ...token, owner: run, ownIndex: i }));
  const start = sequencePosition(run, 0);
  const parent = run.parent && !seen.has(run.id) ? state.runs.find((item) => item.id === run.parent.runId) : null;
  if (!parent || start === null) return { tokens: own, inherited: 0, base: start, parent: null };
  const above = displayOf(parent, new Set([...seen, run.id]));
  const forkAt = above.inherited + run.parent.index;
  const replaced = above.tokens[forkAt] ?? null;
  const fork = { index: forkAt, tokenId: run.parent.tokenId, text: run.parent.tokenText, probability: run.parent.probability ?? null,
    candidates: replaced?.candidates ?? null, owner: replaced?.owner ?? parent, ownIndex: replaced?.ownIndex ?? run.parent.index, inherited: true, forked: true };
  return { tokens: [...above.tokens.slice(0, forkAt).map((token) => ({ ...token, inherited: true })), fork, ...own], inherited: forkAt + 1, base: start - (forkAt + 1), parent };
}

// The display index of the selected position, or null.
function pickedIndex(run, display) {
  const position = selection.get().position;
  if (!run || position === null || display.base === null) return answerIndex(run, position);
  const k = position - display.base;
  return k >= 0 && k < display.tokens.length ? k : null;
}
// A stopped answer stays on screen only until another run is chosen.
const showRun = (runId) => { if (!leavePartial()) return; selection.select({ runId }); render(); };
// A note about a run (such as where it came from) stays while that run is shown.
let runNote = null;
const status = (text) => { $('ws-status').textContent = [text, runNote && shown()?.id === runNote.runId && !state.live ? runNote.text : ''].filter(Boolean).join(' '); };

// ------------------------------------------------------------------ runtime

function leavePartial() {
  if (!state.live?.stopped) return true;
  if (state.technical && state.live.tokens.length && !state.partialSaved && !confirm('Discard the unsaved partial answer?')) return false;
  state.live = null;
  return true;
}

async function loadRuntime() {
  const module = await import(state.choice.moduleUrl);
  const dr = module.dr ?? module.doppler;
  // Read the policy registry from this runtime before starting any model download.
  const policyModule = new URL('./client/inspection.js', new URL(state.choice.moduleUrl, location.href));
  const policies = (await import(policyModule.href)).listObservationPolicies();
  const details = (await dr.listModelDetails()).filter((entry) => entry?.modes?.includes('text') && entry?.classification?.tasks?.includes('generation'));
  let stored = new Set();
  try { stored = new Set((await dr.listPersistentModels()).map((entry) => entry.modelId)); } catch { /* shown as not saved */ }
  state.runtime = { dr, version: module.DOPPLER_VERSION ?? null, commit: state.choice.release?.sourceCommit ?? null, channel: state.choice.id, details, stored, policies };
  renderModelOptions();
  // The default model when it is saved, else any saved model, else the default (a download).
  const pick = [DEFAULT_MODEL, ...stored].find((id) => stored.has(id) && details.some((entry) => entry.modelId === id))
    ?? details.find((entry) => entry.modelId === DEFAULT_MODEL)?.modelId ?? details[0]?.modelId;
  if (pick) $('ws-model').value = pick;
  $('ws-model').disabled = false;
  syncModel();
}

const megabytes = (bytes) => `${Math.ceil(bytes / 1e6)} MB`;
const modelEntry = (id) => state.runtime?.details.find((entry) => entry.modelId === id) ?? null;
const modelName = (id) => modelEntry(id)?.label ?? id;
// The chip's short name: the catalog label without its configuration, e.g. "Gemma 3 270M".
const shortName = (id) => modelName(id).replace(/\s*\(.*\)\s*$/, '').replace(/\s+Instruct$/, '');
const chipWhere = (id) => ({ loaded: 'ready', 'saved on this device': 'saved' })[modelWhere(id)] ?? (modelEntry(id)?.sizeBytes ? megabytes(modelEntry(id).sizeBytes) : 'size not stated');
// Where a model is: loaded for answering, saved in this browser, or a download of a stated size.
function modelWhere(id) {
  if (state.model?.modelId === id) return 'loaded';
  if (state.runtime?.stored.has(id)) return 'saved on this device';
  const size = modelEntry(id)?.sizeBytes;
  return size ? `${megabytes(size)} download` : 'download size not stated';
}

function renderModelOptions() {
  const value = $('ws-model').value;
  $('ws-model').replaceChildren(...state.runtime.details.map((entry) => h('option', { value: entry.modelId }, `${modelName(entry.modelId)} · ${modelWhere(entry.modelId)}`)));
  if (state.runtime.details.some((entry) => entry.modelId === value)) $('ws-model').value = value;
}

// The chip names the model the next answer uses and what sending will fetch.
function syncModel() {
  updateSend();
  const id = $('ws-model').value;
  $('ws-model-chip').replaceChildren(h('span', { className: 'sr-only' }, 'Model: '), state.runtime && modelEntry(id) ? `${shortName(id)} · ${chipWhere(id)}` : state.unavailable ? 'unavailable here' : 'checking this browser…');
  if (!state.runtime) return;
  const entry = modelEntry(id);
  $('ws-model-facts').textContent = entry ? `${modelWhere(id) === 'loaded' ? 'Loaded and ready.' : state.runtime.stored.has(id) ? 'Saved in this browser; loads without a download.' : `Sending downloads it once (${entry.sizeBytes ? megabytes(entry.sizeBytes) : 'size not stated'}) and saves it in this browser.`}` : '';
  const saved = state.runtime.details.filter((item) => state.runtime.stored.has(item.modelId));
  $('ws-saved').replaceChildren(...(saved.length ? [h('span', { className: 'demo-note' }, 'Saved on this device'), h('ul', {}, ...saved.map((item) => h('li', {},
    h('span', {}, `${modelName(item.modelId)}${item.sizeBytes ? ` · ${megabytes(item.sizeBytes)}` : ''}`),
    h('button', { type: 'button', className: 'btn btn-small btn-ghost', disabled: state.busy, on: { click: () => removeModel(item.modelId) } }, 'Remove'))))] : []));
  const precision = precisionSupport(id);
  $('ws-precision').hidden = !precision.ok;
  $('ws-precision').disabled = state.busy || Boolean(state.importing);
  $('ws-precision-note').textContent = precision.ok
    ? 'Answers the prompt twice, once asking for 16-bit math, and shows where the two answers first differ.' : precision.why;
}

// Whether Doppler will run this model with 16-bit math. A model's files can fix
// its activation precision; Doppler then refuses an override rather than
// rewriting it, so the comparison is offered only when the loaded files leave it open.
function precisionSupport(id) {
  if (state.model?.modelId !== id) return { ok: false, why: '16-bit comparison: available after this model has answered once, if its files allow it.' };
  const pinned = state.model.handle.manifest?.inference?.session?.compute?.defaults?.activationDtype ?? null;
  if (pinned === 'f16') return { ok: false, why: '16-bit comparison: this model already runs 16-bit math.' };
  if (pinned) return { ok: false, why: `16-bit comparison: not available for this model. Its files fix its math at ${pinned === 'f32' ? '32-bit' : pinned}, and Doppler does not override that.` };
  return { ok: true };
}

function toggleModelPanel(open = $('ws-model-panel').hidden) {
  $('ws-model-panel').hidden = !open;
  $('ws-model-chip').setAttribute('aria-expanded', String(open));
}

// Deletes the browser's copy of a model; it can be downloaded again.
async function removeModel(id) {
  if (state.busy || !confirm(`Remove ${modelName(id)} from this device? You can download it again.`)) return;
  setBusy(true);
  try {
    if (state.model?.modelId === id) { await state.model.handle.unload?.().catch(() => {}); state.model = null; }
    const removed = await state.runtime.dr.removePersistentModel(id);
    state.runtime.stored.delete(id);
    status(removed === false ? `${modelName(id)} had no saved copy left to remove.` : `Removed ${modelName(id)} from this device.`);
  } catch (error) {
    status(`Could not remove ${modelName(id)}: ${error.message}`);
  }
  setBusy(false);
  renderModelOptions();
  syncModel();
}

// Send names its download on the button. Every other way of running the model asks first.
function okToFetch(modelId) {
  if (state.model?.modelId === modelId || state.runtime?.stored.has(modelId)) return true;
  const size = modelEntry(modelId)?.sizeBytes;
  return confirm(`This runs the model on this device, which first downloads ${modelName(modelId)}${size ? ` (${megabytes(size)})` : ''}. It stays saved in this browser. Download it now?`);
}

async function ensureModel(modelId, signal) {
  signal?.throwIfAborted();
  if (state.model?.modelId === modelId) return state.model.handle;
  if (state.model) { await state.model.handle.unload?.().catch(() => {}); state.model = null; }
  signal?.throwIfAborted();
  const handle = await state.runtime.dr.load(modelId, { cache: 'opfs', signal,
    onProgress: (event) => { if (!signal?.aborted) status(event?.message ?? 'Loading the model…'); } });
  state.runtime.stored.add(modelId);
  if (signal?.aborted) { await handle.unload(); signal.throwIfAborted(); }
  state.model = { modelId, handle };
  return handle;
}

// Every answer records layer outputs; attention, memory and weights only when asked.
// Neither tier times the GPU: speed belongs to Benchmark.
function observationFor({ witnesses }) {
  const policyId = witnesses ? 'demo/model-activity' : 'demo/activation-grid';
  const policy = state.runtime.policies.find((item) => item.id === policyId);
  if (!policy || (witnesses && policy.activationTrace?.activitySelection === undefined)) {
    throw new Error(witnesses ? 'This runtime cannot record attention, memory and weights. Turn that off in the Model panel.' : 'This runtime cannot record layer outputs.');
  }
  return { policyId };
}

const environment = () => ({ runtimeVersion: state.runtime.version, runtimeCommit: state.runtime.commit, runtimeChannel: state.runtime.channel, userAgent: navigator.userAgent });

// ------------------------------------------------------------------ asking

// Deterministic, so the same prompt gives the same run and two runs compare.
const answerGeneration = (maxTokens) => ({ temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1, presencePenalty: 0, maxTokens, useChatTemplate: true });

// Streams an answer's tokens into state.live as they arrive.
function streamInto(signal) {
  return (event) => {
    if (event.type !== 'token' || !state.live || signal.aborted) return;
    const record = event.token ?? null;
    state.live.tokens.push({ index: event.index, tokenId: event.tokenId, text: record?.text ?? null, probability: record?.probability ?? null, entropy: record?.entropy ?? null,
      candidates: record?.topCandidates?.map((c) => ({ tokenId: c.tokenId, text: c.text, probability: c.probability })) ?? null });
    scheduleRender();
  };
}

// Returns the finished run, or null when the answer stopped or failed.
async function ask(prompt, captures = menuCaptures()) {
  if (!prompt || state.busy || state.importing || !state.runtime) return null;
  const maxTokens = Number($('ws-length').value);
  if (!Number.isInteger(maxTokens) || maxTokens < 2 || maxTokens > MAX_LENGTH) { status(`Answer length must be between 2 and ${MAX_LENGTH} tokens.`); return null; }
  let observation;
  try { observation = observationFor(captures); } catch (error) { status(error.message); return null; }
  if (!leavePartial()) return null;
  let run = null;
  state.partialSaved = false;
  state.partialDownload = false;
  state.abort = new AbortController();
  state.live = { prompt, tokens: [], stopped: false };
  setBusy(true);
  selection.select({ runId: null, position: null });
  render();
  try {
    const handle = await ensureModel($('ws-model').value, state.abort.signal);
    state.abort.signal.throwIfAborted();
    status('Thinking…');
    const receipt = await handle.inspect.generate(prompt, {
      ...observation,
      topKSize: 8,
      generation: { ...answerGeneration(maxTokens), signal: state.abort.signal },
      onEvent: streamInto(state.abort.signal),
    });
    state.abort.signal.throwIfAborted();
    run = await createRun({ receipt, prompt, environment: environment() });
    state.abort.signal.throwIfAborted();
    state.here.add(run.id);
    addRun(run);
    state.live = null;
    status('');
  } catch (error) {
    if (state.abort?.signal.aborted && state.live) {
      // What streamed stays on screen; without the finished receipt it is not a run.
      state.live.stopped = true;
      status(`Stopped after ${state.live.tokens.length} tokens.`);
    } else {
      if (state.live?.tokens.length) state.live.stopped = true;
      else state.live = null;
      status(`Could not answer: ${error.message}`);
    }
  }
  state.abort = null;
  setBusy(false);
  return run;
}

// The same prompt twice: as usual, then on a second copy of the model that asks
// for 16-bit activations. Both are runs, and the comparison opens on them.
async function comparePrecision() {
  if (!precisionSupport($('ws-model').value).ok) return;
  const prompt = $('ws-prompt').value.trim() || shown()?.prompt || '';
  if (!state.runtime) { status('Comparing precision needs WebGPU, which this browser does not provide.'); return; }
  if (!prompt) { status('Write a prompt first; both answers use it.'); $('ws-prompt').focus(); return; }
  if (state.busy || state.importing) return;
  toggleModelPanel(false);
  const usual = await ask(prompt);
  if (!usual) return;
  if (!usual.inputTokenIds?.length) { status('The first answer did not keep its exact prompt tokens, so a 16-bit run cannot be given the same input.'); return; }
  state.abort = new AbortController();
  const signal = state.abort.signal;
  state.live = { prompt, tokens: [], stopped: false };
  setBusy(true);
  selection.select({ runId: null });
  let copy = null;
  try {
    status('Loading a second copy of the model that asks for 16-bit math…');
    const { loadRuntimeProfile } = await import(new URL('./tooling-exports/runtime.js', state.choice.moduleUrl).href);
    const { runtime } = await loadRuntimeProfile(F16_PROFILE);
    signal.throwIfAborted();
    copy = await state.runtime.dr.load(usual.model.modelId, { cache: 'opfs', runtimeConfig: runtime, isolatedLoader: true, signal });
    if (copy.manifestHash !== usual.model.manifestHash) throw new Error('the second copy loaded different model files');
    status('Answering again with 16-bit math…');
    const chosen = usual.observation.captureSelection;
    const receipt = await copy.inspect.generate(prompt, {
      policyId: usual.observation.policyId,
      ...(chosen ? { capture: { roles: chosen.roles, layers: chosen.layers, tokens: chosen.tokens } } : {}),
      topKSize: 8,
      inputTokenIds: usual.inputTokenIds,
      generation: { ...answerGeneration(Number($('ws-length').value)), signal },
      onEvent: streamInto(signal),
    });
    signal.throwIfAborted();
    const sixteen = await createRun({ receipt, prompt, environment: environment() });
    state.live = null;
    state.here.add(sixteen.id);
    addRun(sixteen, { select: false });
    // The comparison is a technical detail, so asking for one turns those on.
    state.inside = true;
    state.technical = true;
    selection.select({ runId: sixteen.id, compareRunId: usual.id, position: null });
    const same = sixteen.tokens.length === usual.tokens.length && sixteen.tokens.every((token, i) => token.tokenId === usual.tokens[i].tokenId);
    status(same ? `With 16-bit math the model wrote the same ${usual.tokens.length} tokens; Compare two runs shows where the numbers inside first differ.`
      : 'With 16-bit math the answer changed; Compare two runs shows the first different token.');
  } catch (error) {
    if (state.live) state.live = state.live.tokens.length ? { ...state.live, stopped: true } : null;
    status(signal.aborted ? 'Stopped. The usual answer is kept.' : `Could not compare: ${error.message.replace(/\.+$/, '')}. Not every model or device supports 16-bit math.`);
  } finally {
    await copy?.unload?.().catch(() => {});
  }
  state.abort = null;
  setBusy(false);
  if (state.inside) document.querySelector('.ws-compare')?.scrollIntoView({ block: 'start' });
}

function stop() {
  state.abort?.abort();
  status('Stopping…');
  updateSend();
}

const menuCaptures = () => ({ witnesses: $('ws-witnesses').checked });

// Every control that can start work reads state.busy while rendering, so a change re-renders.
function updateSend() {
  const button = $('ws-send');
  const id = $('ws-model').value;
  const selected = state.runtime?.details.find(model => model.modelId === id);
  const ready = state.model?.modelId === id;
  const download = selected?.sizeBytes ? `Download ${Math.ceil(selected.sizeBytes / 1e6)} MB & answer` : 'Download model & answer';
  const idle = !selected || ready ? 'Send' : state.runtime.stored.has(id) ? 'Load & answer' : download;
  button.textContent = state.abort?.signal.aborted ? 'Stopping…' : state.abort ? 'Stop' : state.busy ? 'Working…' : idle;
  button.disabled = state.importing ? true : state.busy ? !state.abort || state.abort.signal.aborted : !selected;
  button.classList.toggle('ws-stop', Boolean(state.abort));
  // A prompt that can never be sent is not offered for typing.
  $('ws-prompt').disabled = Boolean(state.unavailable);
  $('ws-needs').hidden = !state.unavailable;
  $('ws-needs').textContent = state.unavailable;
}

function setBusy(busy) {
  state.busy = busy;
  if (state.runtime) renderModelOptions();
  updateSend();
  render();
}

let pending = false;
function scheduleRender() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; render(); });
}

// Opens on the answer's least likely token: a moment worth looking at.
function addRun(run, { select = true, saved = false, replaces = null } = {}) {
  if (!state.runs.some(existing => existing.id === run.id)) {
    retain(state.retained, run.id, run, replaces);
    state.runs = [run, ...state.runs.filter(item => item.id !== replaces)];
  }
  if (saved) state.saved.add(run.id);
  if (select) {
    const known = run.tokens.filter((token) => Number.isFinite(token.probability));
    const least = known.length ? known.reduce((low, token) => (token.probability < low.probability ? token : low)) : null;
    selection.select({ runId: run.id, position: least ? sequencePosition(run, least.index) : null });
  }
  render();
}

async function branch(run, index, tokenId) {
  // One model operation at a time: a second fork would start a second model load.
  if (state.busy || state.importing) return;
  let request;
  try { request = forkRequest(run, index, tokenId); } catch (error) { $('token-note').textContent = error.message; return; }
  if (!okToFetch(run.model.modelId)) return;
  state.abort = new AbortController();
  const signal = state.abort.signal;
  setBusy(true);
  status('Continuing from the chosen token…');
  try {
    const handle = await ensureModel(run.model.modelId, signal);
    signal.throwIfAborted();
    assertRunModel(run, handle.manifestHash);
    const chosen = run.observation.captureSelection;
    const receipt = await handle.inspect.generate(run.prompt, {
      policyId: run.observation.policyId,
      ...(chosen ? { capture: { roles: chosen.roles, layers: chosen.layers, tokens: chosen.tokens } } : {}),
      topKSize: 8,
      inputTokenIds: request.inputTokenIds,
      generation: { ...request.generation, signal },
    });
    const child = await createRun({ receipt, prompt: run.prompt, parent: request.parent, environment: environment() });
    signal.throwIfAborted();
    if (child.model.manifestHash !== run.model.manifestHash) throw new Error('the model files loaded now are not the ones this run used');
    state.here.add(child.id);
    addRun(child, { select: false });
    state.view = 'forest'; state.restoreView = null;
    if (state.technical) status(`Branch ${child.id.slice(4, 10)}: ${child.tokens.length} tokens. It is under Branches.`);
    // In plain words the point of trying another word is to read what follows it.
    // The tried word stays picked: it sits just before the branch's own first token.
    else { selection.select({ runId: child.id, position: sequencePosition(child, 0) - 1 }); status(`This is where the answer goes from "${visible(request.parent.tokenText)}". The first answer is under Branches.`); }
  } catch (error) {
    status(signal.aborted ? 'Branch stopped.' : `Could not continue: ${error.message}`);
  }
  state.abort = null;
  setBusy(false);
  render();
}

// The same prompt again, with layer outputs (every answer asked here has them).
function recordAgain(run) {
  if (!state.runtime) { status('Recording needs WebGPU, which this browser does not provide.'); return; }
  if (!run.prompt) { status('This run did not keep its prompt, so it cannot be recorded again.'); return; }
  const option = [...$('ws-model').options].find((item) => item.value === run.model.modelId);
  if (option) $('ws-model').value = option.value;
  if (!okToFetch($('ws-model').value)) return;
  return ask(run.prompt, { witnesses: Boolean(run.activityTrace) });
}

function projectUnavailable(run) {
  if (state.busy) return 'A run is in progress.';
  if (!state.runtime) return 'Projecting needs the model on a GPU, which this browser does not provide.';
  if (!run.model.modelId) return 'This run did not keep which model produced it.';
  return '';
}

async function project(run, index) {
  if (state.busy || state.importing) return;
  const key = `${run.id}:${index}`;
  const chosen = choiceVectors(run, index);
  if (!chosen || !okToFetch(run.model.modelId)) return;
  state.projections.set(key, { state: 'running' });
  state.abort = new AbortController();
  const signal = state.abort.signal;
  setBusy(true);
  render();
  try {
    const handle = await ensureModel(run.model.modelId, signal);
    signal.throwIfAborted();
    assertRunModel(run, handle.manifestHash);
    if (typeof handle.inspect.projectLayerOutputs !== 'function') throw new Error('this Doppler runtime cannot project layer outputs');
    const result = await handle.inspect.projectLayerOutputs({ vectors: chosen.vectors.map((vector) => Float32Array.from(vector)), topK: 3 });
    signal.throwIfAborted();
    validateProjection(result, chosen.vectors.length);
    state.projections.set(key, { state: 'done', rows: result.rows });
  } catch (error) {
    state.projections.set(key, { state: 'failed', reason: signal.aborted ? 'Projection stopped.' : `Could not project: ${error.message}.` });
  }
  state.abort = null;
  setBusy(false);
  render();
}

// ---------------------------------------------------------------- examples

// The demo's recorded answer: tokens and alternatives, no inside-the-model capture.
async function openExample() {
  const { SAMPLE_INSPECTION_RECEIPT: receipt } = await import(`${DEMO}/data/sample-inspection.js`);
  const run = await createRun({ receipt, prompt: receipt.recording?.prompt ?? receipt.prompt ?? '', kind: 'recorded-example',
    environment: { runtimeVersion: receipt.fingerprint?.identity?.runtime?.version ?? null, runtimeChannel: 'recording', userAgent: null } });
  addRun(run, { saved: true });
  state.exampleRun = run.id;
  return receipt;
}

// The same answer with its recorded activity: layer outputs, attention queries and keys, memory.
async function openExampleActivity() {
  if (state.busy || state.importing) return;
  setBusy(true);
  state.abort = new AbortController();
  const signal = state.abort.signal;
  updateSend();
  status(`Opening the recorded activity · ${EXAMPLE_SIZE}…`);
  try {
    const { SAMPLE_INSPECTION_RECEIPT: receipt } = await import(`${DEMO}/data/sample-inspection.js`);
    const metadata = await (await fetch(`${DEMO}/assets/activity-example.json`, { signal })).json();
    const fetched = await fetch(`${DEMO}/assets/activity-example.json.gz`, { signal });
    if (!fetched.ok) throw new Error(`Activity file returned HTTP ${fetched.status}.`);
    const total = metadata.compressedBytes;
    const mb = (bytes) => (bytes / 1e6).toFixed(1);
    let received = 0, shownAt = 0;
    const counted = fetched.body?.pipeThrough(new TransformStream({ transform(chunk, controller) {
      received += chunk.byteLength;
      const now = performance.now();
      if (now - shownAt > 100) { shownAt = now; status(`Downloading the recorded activity · ${mb(received)} of ${mb(total)} MB…`); }
      controller.enqueue(chunk);
    } }));
    const response = counted ? new Response(counted) : fetched;
    const blob = await readRecordingBlob(response, total);
    status('Checking the download’s integrity…');
    const bytes = await blob.arrayBuffer();
    const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((n) => n.toString(16).padStart(2, '0')).join('');
    if (hash !== metadata.sha256) throw new Error('the recording failed its integrity check');
    status('Expanding the recording…');
    const { value, byteLength } = await readRecordingJson(blob, { signal });
    if (byteLength !== metadata.decodedBytes) throw new Error('Incorrect expanded activity size.');
    const { decodeRecording } = await import(`${DEMO}/ui/activation-grid/recording-codec.js`);
    status('Decoding layer outputs and attention…');
    await new Promise((resolve) => setTimeout(resolve, 0));
    const recording = decodeRecording(value);
    const same = recording.generatedTokenIds?.length === receipt.generatedTokenIds.length && recording.generatedTokenIds.every((id, i) => id === receipt.generatedTokenIds[i]);
    if (!same) throw new Error('the recorded activity belongs to a different answer');
    const run = await createRun({ receipt: { ...receipt, activationTrace: recording.trace }, prompt: metadata.prompt ?? receipt.recording?.prompt ?? '', kind: 'recorded-example',
      environment: { runtimeVersion: receipt.fingerprint?.identity?.runtime?.version ?? null, runtimeChannel: 'recording', userAgent: null } });
    signal.throwIfAborted();
    const position = selection.get().position;
    addRun(run, { select: false, saved: true, replaces: state.exampleRun });
    state.saved.delete(state.exampleRun);
    state.exampleRun = run.id;
    selection.select({ runId: run.id, position });
    status('');
  } catch (error) {
    status(signal.aborted ? 'Opening cancelled.' : `Could not open the recorded activity: ${error.message}`);
  }
  state.abort = null;
  setBusy(false);
  render();
}

// ---------------------------------------------------------------- rendering

// The recorded answer opens with the page; the way back to it is offered once another answer is shown.
function renderExample() {
  const button = $('ws-example');
  button.hidden = Boolean(shown()?.kind === 'recorded-example' && !state.live);
  button.disabled = state.busy || Boolean(state.importing);
}

// The answer's tokens, coloured by surprise. Selecting one selects it everywhere.
function renderAnswer(run, tokens, display) {
  // The picked word is marked once Look inside shows what was picked.
  const picked = run && state.inside ? pickedIndex(run, display) : null;
  const known = (token) => (token && Number.isFinite(token.probability) ? token.probability : null);
  $('ws-prompt-echo').textContent = run?.prompt ?? state.live?.prompt ?? '';
  // The model's Markdown is shown as formatting; each token stays one selectable piece.
  const chip = (piece) => {
    const i = piece.token, token = tokens[i];
    const p = known(token);
    const near = (offset) => known(tokens[i + offset]) ?? p ?? 0.5;
    const text = token.text ?? `[${token.tokenId}]`;
    const markup = piece.first && piece.runs.length === 0;
    return h('button', {
      type: 'button',
      className: ['token-chip', piece.first ? '' : 'ws-cont', markup ? 'ws-markup' : '', piece.heading ? 'ws-heading' : '', p === null ? 'token-chip--unavailable' : '', i === picked ? 'is-selected' : '',
        token.inherited && !token.forked ? 'ws-inherited' : '', token.forked ? 'ws-forked' : ''].filter(Boolean).join(' '),
      ariaPressed: String(i === picked),
      disabled: !run,
      tabIndex: piece.first ? 0 : -1,
      title: `${token.forked ? 'The token this branch put here' : token.inherited ? 'Inherited from the run this branched from' : `Token ${i + 1}`}${text === '' ? ' · empty text' : ''}${p === null ? '' : ` · ${percent(p)} likely`}`,
      style: `--token-surprisal: ${p === null ? 0.5 : 1 - p}; --token-gradient-start: ${1 - (near(-1) + (p ?? 0.5)) / 2}; --token-gradient-end: ${1 - (near(1) + (p ?? 0.5)) / 2}`,
      attrs: piece.first ? { 'aria-label': `Token ${i + 1}: ${text === '' ? 'empty text' : visible(text)}` } : { 'aria-hidden': 'true' },
      data: { index: i },
      on: { click: () => { if (!run) return; const position = display.base === null ? sequencePosition(run, i) : display.base + i; const before = selection.get(); state.inside = true; selection.select({ position }); if (selection.get() === before) render(); }, mouseenter: () => highlight(i), mouseleave: () => highlight(null) },
    }, ...piece.runs.map((part) => (part.bold || part.italic || part.code ? h(part.code ? 'code' : part.bold ? 'strong' : 'em', {}, part.text) : part.text)));
  };
  $('ws-tokens').replaceChildren(...layoutAnswer(tokens.map((token) => token.text ?? `[${token.tokenId}]`)).map((item) => (
    item.kind === 'piece' ? chip(item)
      : item.kind === 'bullet' ? h('span', { className: 'ws-bullet', attrs: { 'aria-hidden': 'true' } }, item.label)
        : h('span', { className: item.blank ? 'ws-break ws-paragraph' : 'ws-break' }))));
  const recorded = run?.kind === 'recorded-example';
  $('ws-continue').hidden = true;
  if (state.live?.stopped) { $('ws-answer-note').textContent = state.technical ? 'Stopped. You can save the partial answer as a transcript.' : 'Stopped.'; return; }
  const underline = 'Underline: blue where the model was sure, red where it was surprised.';
  // An answer that used its whole length limit was cut, not finished: say so and offer more.
  const limit = run?.sampling?.maxTokens;
  const cut = Boolean(run && !display?.parent && !recorded && Number.isInteger(limit) && run.tokens.length >= limit);
  $('ws-continue').hidden = !cut;
  $('ws-continue').disabled = state.busy || !state.runtime || limit >= MAX_LENGTH;
  // First that it ran here (or that it is a recording), then the step into how it formed.
  const source = !run ? ''
    : display?.parent ? `${state.technical ? `Branch of run ${display.parent.id.slice(4, 10)}` : 'A branch'}: lighter words are inherited, the outlined one is where it branched.`
    : recorded ? (state.technical ? `Recorded answer from ${run.model.modelId ?? 'a model'}.` : `A recorded answer${state.unavailable ? '' : ', here before anything downloads'}.`)
      : state.here.has(run.id) ? `Answered on this device by ${state.technical ? run.model.modelId : shortName(run.model.modelId)}. Your question stayed here.` : '';
  $('ws-answer-note').textContent = !tokens.length ? ''
    : cut ? `Stopped at the length limit (${limit} tokens).`
      : [source, underline, run ? 'Pick a word to see how it formed.' : ''].filter(Boolean).join(' ');
}

// The same question with twice the room: the deterministic settings repeat the
// words already written, then the answer goes on.
function continueRun(run) {
  const longer = Math.min(MAX_LENGTH, run.sampling.maxTokens * 2);
  $('ws-length').value = String(longer);
  return ask(run.prompt, { witnesses: Boolean(run.activityTrace) });
}

function highlight(index) {
  for (const node of document.querySelectorAll('[data-index].is-hovered')) node.classList.remove('is-hovered');
  if (index === null) return;
  for (const node of document.querySelectorAll(`[data-index="${index}"]`)) node.classList.add('is-hovered');
}

// One column per answer token, in three aligned rows.
function renderSignals(run, tokens, display) {
  const rows = answerSignals(tokens);
  const picked = run ? pickedIndex(run, display) : null;
  const ppl = perplexity(tokens);
  const pick = (i) => run && selection.select({ position: display.base === null ? sequencePosition(run, i) : display.base + i });
  $('ws-signals-title').textContent = state.technical ? 'Signals' : 'How sure it was, word by word';
  // In plain words perplexity is confidence in the words written, never accuracy and never a count of choices.
  if (!state.technical) $('ws-perplexity').replaceChildren(...(ppl ? ['Confidence in the words it wrote: ', h('strong', {}, ppl.value.toFixed(1)), ' (1 is certain, higher is less sure). This is not accuracy.'] : []));
  else $('ws-perplexity').replaceChildren(...(ppl
    ? [h('strong', {}, ppl.value.toFixed(2)), ppl.tokens === tokens.length
      ? ` perplexity over all ${tokens.length} answer tokens`
      : ` perplexity over the ${ppl.tokens} of ${tokens.length} answer tokens that recorded a probability`]
    : [tokens.length ? 'Perplexity: no probabilities recorded' : '']));
  const tie = state.technical ? null : closestCall(tokens);
  $('ws-tie').hidden = !tie;
  if (tie) {
    const said = (candidate) => `"${visible(candidate.text).trim() || visible(candidate.text)}" ${percent(candidate.probability)}`;
    $('ws-tie').replaceChildren('Closest call: ', h('button', { type: 'button', className: 'btn btn-small', disabled: !run, on: { click: () => pick(tie.index) } }, `${said(tie.first)} or ${said(tie.second)}`));
  }
  if (!tokens.length) { $('ws-strip').replaceChildren(); return; }
  const maxSurprise = Math.max(1, ...rows.map((row) => row.surprise ?? 0));
  const maxConfusion = Math.max(1, ...rows.map((row) => row.confusion ?? 0));
  const row = (label, note, value, describe, variant = '') => h('div', { className: 'ws-row' },
    h('div', { className: 'ws-row-label' }, h('span', {}, label), h('span', { className: 'demo-note' }, note)),
    h('div', { className: `ws-bars ${variant}`, style: `--ws-columns: ${tokens.length}` }, ...rows.map((signal, i) => {
      const v = value(signal);
      return h('button', {
        type: 'button',
        className: ['ws-bar', v === null ? 'is-missing' : '', i === picked ? 'is-selected' : ''].filter(Boolean).join(' '),
        style: v === null ? '' : `--ws-value: ${Math.max(0.02, Math.min(1, v)).toFixed(3)}`,
        title: `${state.technical ? `Token ${i + 1} ` : ''}"${visible(tokens[i].text)}": ${describe(signal, i)}`,
        disabled: !run,
        data: { index: i },
        on: { click: () => pick(i), mouseenter: () => highlight(i), mouseleave: () => highlight(null) },
      });
    })));
  if (!state.technical) {
    $('ws-strip').replaceChildren(row('Less sure', 'taller and redder: the model was less sure of that word', (s) => (s.surprise === null ? null : s.surprise / maxSurprise),
      (s, i) => (s.surprise === null ? 'not recorded' : `${percent(tokens[i].probability)} likely`)),
    ...(rows.some((signal) => signal.confusion !== null) ? [row('Effective choices', `taller and redder: more words were in the running, ${averageChoices(tokens).toFixed(1)} on average`, (s) => (s.confusion === null ? null : s.confusion / maxConfusion),
      (s, i) => (s.confusion === null ? 'not recorded' : `like choosing between ${effectiveChoices(tokens[i]).toFixed(1)} equally likely words`))] : []));
    return;
  }
  $('ws-strip').replaceChildren(
    row('Surprise', '−ln p of the chosen token', (s) => (s.surprise === null ? null : s.surprise / maxSurprise),
      (s) => (s.surprise === null ? 'not recorded' : `${s.surprise.toFixed(2)} nats`)),
    // Full-distribution entropy when the runtime recorded it; otherwise the labelled top-candidate spread.
    rows.some((signal) => signal.confusion !== null)
      ? row('Confusion', 'entropy of the full next-token distribution', (s) => (s.confusion === null ? null : s.confusion / maxConfusion),
        (s, i) => (s.confusion === null ? 'not recorded' : `${s.confusion.toFixed(2)} nats, ${effectiveChoices(tokens[i]).toFixed(1)} effective choices`))
      : row('Spread', 'among the recorded top candidates, renormalized; not full entropy', (s) => (s.spread ? s.spread.entropy / s.spread.max : null),
        (s) => (s.spread ? `${s.spread.entropy.toFixed(2)} nats over ${s.spread.count} candidates holding ${percent(s.spread.coverage)}` : 'candidates not recorded')),
    row('Repetition', `share of repeated tokens in the last ${DIVERSITY_WINDOW}; a property of the text`, (s) => 1 - s.diversity.distinct,
      (s) => `${Math.round(s.diversity.distinct * s.diversity.window)} of ${s.diversity.window} distinct${s.diversity.repeated ? ', repeats an earlier token' : ''}`, 'ws-bars--neutral'),
  );
}

// Only the views the shown run can draw are offered; one line names the others and why.
function renderTabs(run, display) {
  const available = availableViews(run, state.runs);
  const missing = available.missing.filter(item => offered(item.id));
  const views = VIEWS.filter(view => available.drawable.includes(view.id) && offered(view.id));
  if (state.restoreView && views.some(view => view.id === state.restoreView)) { state.view = state.restoreView; state.restoreView = null; }
  if (!views.some(view => view.id === state.view)) state.view = views[0]?.id ?? null;
  const label = (id) => viewLabel(VIEWS.find(view => view.id === id));
  const reasons = [...new Set(missing.map(item => item.reason))];
  $('ws-views-missing').replaceChildren(...(reasons.length ? ['Not shown: ', reasons.map(reason => `${missing.filter(item => item.reason === reason).map(item => label(item.id)).join(', ')} ${reason === 'no-branches' && !state.technical ? 'until you try another word' : MISSING[reason]}`).join('; '), '.'] : []),
    ...(reasons.includes('no-layer-outputs') && run.prompt ? [' ', h('button', { type: 'button', className: 'btn btn-small', disabled: !state.runtime || state.busy, title: state.runtime ? '' : 'Needs WebGPU', on: { click: () => recordAgain(run) } }, 'Ask again and record')] : []));
  $('ws-tabs').replaceChildren(...views.map((view) => h('button', {
    type: 'button', role: 'tab', className: 'ws-tab', id: `ws-tab-${view.id}`,
    tabIndex: view.id === state.view ? 0 : -1, ariaSelected: String(view.id === state.view), attrs: { 'aria-controls': `ws-view-${view.id}` },
    on: { click: () => { state.view = view.id; state.restoreView = null; render(); } },
  }, viewLabel(view))));
  for (const view of VIEWS) {
    const panel = $(`ws-view-${view.id}`);
    panel.hidden = view.id !== state.view;
    panel.setAttribute('aria-label', viewLabel(view));
  }
  $('ws-view-picker').replaceChildren(...views.map(view => h('option', { value: view.id }, viewLabel(view))));
  $('ws-view-picker').value = state.view;
  const chosen = selection.get();
  $('ws-inside-model').hidden = $('ws-selection').hidden = !state.technical;
  $('ws-word-label').textContent = state.technical ? 'Token' : 'Word';
  document.querySelector('.ws-inside .ws-layer').hidden = !state.technical;
  $('ws-inside-model').textContent = run ? `${run.kind === 'recorded-example' ? 'Recorded example' : 'Inspecting answer'} · ${run.model.modelId ?? 'unknown model'}` : '';
  const index = run ? pickedIndex(run, display) : null;
  // Selection is available beside the views, including on a narrow screen.
  const words = run && display.base !== null ? display.tokens : [];
  const promptSelected = chosen.position !== null && index === null;
  $('ws-word').replaceChildren(h('option', { value: '' }, promptSelected ? `Prompt position ${chosen.position}` : state.technical ? 'Choose a token' : 'Choose a word'),
    ...words.map((token, i) => h('option', { value: String(display.base + i) }, `${i + 1}: ${visible(token.text)}`)));
  $('ws-word').value = index === null ? '' : String(chosen.position);
  $('ws-word').disabled = words.length === 0;
  // One layer picker for every view; the journey and attention views can also set it.
  const layers = run ? (run.layerOutputs?.layers ?? run.activityTrace?.geometry?.layers ?? 0) : 0;
  $('ws-layer').replaceChildren(h('option', { value: '' }, 'All'), ...Array.from({ length: layers }, (_, i) => h('option', { value: String(i) }, String(i + 1))));
  $('ws-layer').value = chosen.layer === null || chosen.layer >= layers ? '' : String(chosen.layer);
  $('ws-layer').disabled = !layers;
  $('ws-selection').textContent = run ? `${index === null ? 'No token selected' : `Token ${index + 1}: "${visible(display.tokens[index].text)}"`} · ${chosen.layer === null ? 'all layers' : `layer ${chosen.layer + 1}`}` : '';
}

function renderInside(run, display) {
  document.querySelector('.ws-inside').hidden = !run;
  if (!run) return;
  const focusOnTab = document.activeElement?.getAttribute('role') === 'tab';
  renderTabs(run, display);
  if (focusOnTab) $(`ws-tab-${state.view}`)?.focus({ preventScroll: true });
  const holder = state.view ? $(`ws-view-${state.view}`) : null;
  const canRun = Boolean(state.runtime) && !state.busy;
  const why = state.runtime ? '' : 'Running the model needs WebGPU, which this browser does not provide.';
  const plain = !state.technical;
  const context = { run, runs: state.runs, selection, canRun, why, plain, projections: state.projections, actions: { showRun, branch, project, projectUnavailable } };
  // The selected word's panel. An inherited word is shown as its own run recorded it,
  // so its candidates, branches and actions are the same as on that run.
  const k = pickedIndex(run, display), word = k === null ? null : display.tokens[k];
  if (word && word.owner !== run) {
    const owner = word.owner, position = sequencePosition(owner, word.ownIndex);
    renderTokenPanel({ ...context, run: owner, selection: { ...selection, get: () => ({ ...selection.get(), runId: owner.id, position }) },
      note: word.forked ? ` This branch put "${visible(word.text)}" here instead; these are the choices ${plain ? 'the first answer' : `run ${owner.id.slice(4, 10)}`} had.`
        : plain ? ' This word comes from the answer this one branched from.' : ` Inherited from run ${owner.id.slice(4, 10)}.` });
  } else {
    renderTokenPanel(context);
  }
  renderForestTree(context);
  const view = VIEWS.find((item) => item.id === state.view);
  // A recorded example without its activity offers to open it here, in place of the
  // view's "not recorded" note: the activity exists, it is just not loaded yet.
  // Only the visible view carries the offer; a hidden one would keep a stale copy.
  for (const stale of document.querySelectorAll('.ws-load-activity')) stale.remove();
  const offer = run.kind === 'recorded-example' && !run.layerOutputs && state.view === 'activity';
  if (offer) $(state.view).replaceChildren();
  else view?.render?.(context);
  if (offer) {
    holder.prepend(h('div', { className: 'ws-load-activity status-row' }, h('span', {}, `Not loaded yet: what happened inside the model for this answer is a separate ${EXAMPLE_SIZE} file.`),
      h('button', { type: 'button', className: 'btn btn-small', disabled: state.busy, on: { click: openExampleActivity } }, 'Open it')));
  }
}

function unsaved(run) { return !state.saved.has(run.id); }
function warnBeforeUnload(event) { event.preventDefault(); event.returnValue = ''; }
function updateUnloadWarning() {
  // Saving runs is a technical detail: a visitor who never saw Save is not warned about it.
  const pending = state.technical && (state.runs.some(unsaved) || (state.live?.tokens.length && !state.partialSaved));
  if (pending) window.addEventListener('beforeunload', warnBeforeUnload);
  else window.removeEventListener('beforeunload', warnBeforeUnload);
}

function renderRuns() {
  const current = selection.get().runId;
  $('ws-clear').hidden = !state.runs.length;
  $('ws-clear').disabled = state.busy || Boolean(state.importing);
  $('ws-budget').textContent = state.runs.length ? `Estimated memory: ${Math.ceil(retainedBytes(state.retained) / 1048576)} of ${retainedLimit / 1048576} MiB` : '';
  $('ws-save-partial').hidden = !state.technical || !state.live?.stopped || !state.live.tokens.length;
  $('ws-mark-partial').hidden = !state.technical || !state.live?.stopped || !state.partialDownload || state.partialSaved;
  $('ws-cancel-import').hidden = !state.importing;
  updateSend();
  $('ws-open-button').disabled = state.busy || Boolean(state.importing);
  $('ws-runs').replaceChildren(...state.runs.map((run) => h('li', { className: run.id === current ? 'is-current' : '' },
    h('button', { type: 'button', className: 'ws-run', ariaPressed: String(run.id === current), disabled: state.busy, on: { click: () => showRun(run.id) } },
      h('code', {}, run.id.slice(4, 10)), ' ',
      h('span', {}, (run.prompt || '(no prompt)').slice(0, 70)),
      h('span', { className: 'demo-note' }, ` · ${run.tokens.length} tokens${unsaved(run) ? ' · Unsaved' : ''}${run.parent ? ` · branch at token ${run.parent.index + 1}` : ''}${run.layerOutputs ? ' · layers' : ''}${run.activityTrace ? ' · activity' : ''}`)),
    h('button', { type: 'button', className: 'btn btn-small btn-ghost', on: { click: () => save(run) } }, 'Save'),
    state.downloads.has(run.id) && unsaved(run) ? h('button', { type: 'button', className: 'btn btn-small btn-ghost', on: { click: () => { state.saved.add(run.id); renderRuns(); } } }, 'Mark saved') : null,
    h('button', { type: 'button', className: 'btn btn-small btn-ghost', disabled: state.busy || Boolean(state.importing), on: { click: () => removeRuns([run]) } }, 'Remove'))));
  updateUnloadWarning();
}

function removeRuns(list) {
  if (list.some(unsaved) && !confirm('Discard unsaved recordings?')) return;
  const removed = new Set(list.map(run => run.id));
  state.runs = state.runs.filter(run => !removed.has(run.id));
  for (const id of removed) { state.saved.delete(id); state.downloads.delete(id); state.retained.delete(id); }
  for (const key of state.projections.keys()) if (removed.has(key.split(':')[0])) state.projections.delete(key);
  if (removed.has(state.exampleRun)) state.exampleRun = null;
  const current = selection.get();
  selection.select({ runId: removed.has(current.runId) ? state.runs[0]?.id ?? null : current.runId,
    compareRunId: removed.has(current.compareRunId) ? null : current.compareRunId });
  render();
}

function save(run) {
  downloadFile(`doppler-${run.id}.json`, serializeRun(run));
  state.downloads.add(run.id);
  if (unsaved(run)) status('When your download finishes, choose Mark saved.');
  renderRuns();
}

async function openFiles(files) {
  if (state.importing || state.busy || !files.length || !leavePartial()) return;
  state.importing = new AbortController();
  const signal = state.importing.signal;
  const problems = [];
  render();
  try {
    for (const file of files) {
      status(`Opening ${file.name}…`);
      try {
        const { value } = await readRecordingJson(file, { signal });
        signal.throwIfAborted();
        addRun(validateRun(value), { saved: true });
      } catch (error) {
        if (signal.aborted) break;
        problems.push(`${file.name}: ${error.message}`);
      }
    }
    status([signal.aborted ? 'Opening cancelled.' : '', ...problems].filter(Boolean).join(' '));
  } finally {
    state.importing = null;
    $('ws-open').value = '';
    render();
  }
}

// The run picked to compare with the shown one; the faultline view does the comparing.
function renderCompare(run) {
  const others = run ? state.runs.filter((item) => item.id !== run.id) : [];
  const chosen = selection.get().compareRunId;
  $('ws-compare-with').replaceChildren(h('option', { value: '' }, others.length ? 'Choose a run' : 'No other run'),
    ...others.map((item) => h('option', { value: item.id }, `${item.id.slice(4, 10)} · ${(item.prompt || '(no prompt)').slice(0, 40)} · ${item.tokens.length} tokens${item.parent ? ' · branch' : ''}`)));
  $('ws-compare-with').value = others.some((item) => item.id === chosen) ? chosen : '';
  $('ws-compare-with').disabled = !others.length;
  const other = others.find((item) => item.id === chosen) ?? null;
  document.querySelector('.ws-compare').hidden = !state.technical || !others.length;
  $('ws-compare-empty').hidden = Boolean(other);
  renderFaultline({ run: other ? run : null, other, selection });
}

function render() {
  const run = state.live ? null : shown();
  const display = run ? displayOf(run) : { tokens: state.live?.tokens ?? [], inherited: 0, base: null, parent: null };
  const tokens = display.tokens;
  renderExample();
  if (state.runtime || state.unavailable) syncModel();
  // Runs stay reachable after a stopped answer, when no run is shown.
  const more = state.inside && (Boolean(run) || state.runs.length > 0);
  $('ws-more').hidden = !more;
  $('ws-glossary').hidden = !more;
  $('ws-look').hidden = !run && !state.runs.length;
  $('ws-look').textContent = more ? 'Hide the inside view' : 'Look inside';
  $('ws-look').setAttribute('aria-expanded', String(more));
  $('ws-technical-row').hidden = !more;
  $('ws-technical').checked = state.technical;
  document.querySelector('.ws-runs').hidden = !state.technical;
  renderAnswer(run, tokens, display);
  renderSignals(run, tokens, display);
  $('ws-token-empty').hidden = !run || pickedIndex(run, display) !== null;
  document.querySelector('.ws-signals').hidden = !tokens.length;
  if (!run) $('token-panel').hidden = true;
  renderInside(run, display);
  renderRuns();
  renderCompare(run);
  savePlace();
}

selection.subscribe(render);

// ---------------------------------------------------------------------- boot

async function boot() {
  const flags = await loadFlags().catch(() => ({}));
  $('ws-form').addEventListener('submit', (event) => { event.preventDefault(); if (state.abort) stop(); else ask($('ws-prompt').value.trim()); });
  $('ws-prompt').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); if (!state.busy) ask($('ws-prompt').value.trim()); }
  });
  $('ws-model').addEventListener('change', syncModel);
  $('ws-model-chip').addEventListener('click', () => toggleModelPanel());
  $('ws-precision').addEventListener('click', comparePrecision);
  $('ws-continue').addEventListener('click', () => { const run = shown(); if (run && !state.busy) continueRun(run); });
  $('ws-example').addEventListener('click', () => (state.exampleRun ? showRun(state.exampleRun) : openExample().catch((error) => status(`The recorded answer did not open: ${error.message}`))));
  $('ws-technical').addEventListener('change', (event) => setTechnical(event.target.checked));
  try { state.technical = localStorage.getItem(TECHNICAL_KEY) === '1'; } catch { /* plain words */ }
  $('ws-look').addEventListener('click', () => {
    state.inside = !state.inside;
    render();
    if (state.inside) document.querySelector('.ws-signals')?.scrollIntoView({ block: 'start' });
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || $('ws-model-panel').hidden) return;
    toggleModelPanel(false);
    $('ws-model-chip').focus();
  });
  $('ws-tabs').addEventListener('keydown', event => {
    const tabs = [...$('ws-tabs').querySelectorAll('[role=tab]')];
    const i = tabs.indexOf(event.target);
    if (i < 0) return;
    const next = { ArrowLeft: (i - 1 + tabs.length) % tabs.length, ArrowRight: (i + 1) % tabs.length, Home: 0, End: tabs.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    state.view = tabs[next].id.slice('ws-tab-'.length); state.restoreView = null; render(); $(`ws-tab-${state.view}`).focus();
  });
  $('ws-clear').addEventListener('click', () => removeRuns(state.runs));
  $('ws-cancel-import').addEventListener('click', () => state.importing?.abort());
  $('ws-save-partial').addEventListener('click', () => {
    if (!state.live?.stopped) return;
    downloadFile('doppler-partial-answer.txt', state.live.tokens.map(token => token.text ?? '').join(''), 'text/plain');
    state.partialDownload = true; renderRuns(); status('When your text download finishes, choose Mark saved.');
  });
  $('ws-mark-partial').addEventListener('click', () => {
    state.partialSaved = true; renderRuns(); status('Partial answer marked saved.');
  });
  $('ws-view-picker').addEventListener('change', (event) => { state.view = event.target.value; state.restoreView = null; render(); });
  $('ws-word').addEventListener('change', (event) => selection.select({ position: event.target.value === '' ? null : Number(event.target.value) }));
  $('ws-layer').addEventListener('change', (event) => selection.select({ layer: event.target.value === '' ? null : Number(event.target.value) }));
  $('ws-open-button').addEventListener('click', () => $('ws-open').click());
  $('ws-open').addEventListener('change', (event) => openFiles([...event.target.files]));
  $('ws-compare-with').addEventListener('change', (event) => selection.select({ compareRunId: event.target.value || null }));
  $('tolerance').addEventListener('input', render);
  globalThis.__DOPPLER_WORKSPACE__ = state;
  const place = readPlace();
  if (place && VIEWS.some((view) => view.id === place.view)) state.view = state.restoreView = place.view;
  state.inside = Boolean(place?.inside);
  // The demo's old address lands here with the model panel open.
  if (location.hash === '#model') toggleModelPanel(true);
  render();
  // The recorded answer is on screen from the start: something to pick apart before any download.
  await openExample().catch((error) => status(`The recorded answer did not open: ${error.message}`));
  if (place?.example && state.exampleRun) {
    try { selection.select({ runId: state.exampleRun, position: place.position ?? selection.get().position, layer: place.layer ?? null }); } catch { /* a stale place is ignored */ }
    if (place.activity) openExampleActivity();
  }
  if (place?.lost > 0) {
    $('ws-lost').hidden = false;
    $('ws-lost').textContent = `${place.lost} run${place.lost === 1 ? '' : 's'} from your last visit to this page ${place.lost === 1 ? 'was' : 'were'} not kept: runs stay only while the page is open. Save a run to keep it.`;
  }
  // An answer handed over from the Benchmark page opens as a run, like a saved one.
  const handed = take('run');
  if (handed) {
    try {
      const run = validateRun(handed);
      addRun(run);
      runNote = { runId: run.id, text: 'Opened the answer from the benchmark. It has no layer outputs: the benchmark records only tokens and time.' };
      status('');
    }
    catch (error) { status(error.message); }
  }
  registerOfflineWorker();

  state.device = await describeDevice();
  if (state.device.webgpu !== 'available') {
    $('ws-model').replaceChildren(h('option', {}, 'Needs WebGPU'));
    $('ws-runtime').textContent = 'This browser can’t run models here: WebGPU isn’t available. The recorded answer and saved runs still open.';
    $('ws-prompt').placeholder = 'This browser can’t run models. Explore the recorded answer below.';
    state.unavailable = needsWebGpu(state.device.webgpu);
    render();
    return;
  }
  status('Loading Doppler…');
  try {
    state.choice = await loadRuntimeChoice(flags);
    $('ws-runtime').textContent = `Runtime: ${describeRuntime(state.choice)}`;
    await loadRuntime();
    setBusy(false);
    status('');
  } catch (error) {
    status('');
    state.unavailable = `Doppler did not load, so this page cannot answer: ${error.message}`;
    $('ws-prompt').placeholder = 'This page cannot answer here. Explore the recorded answer below.';
  }
  render();
}

// Keeps the page's files for offline use; models are saved by the runtime itself.
async function registerOfflineWorker() {
  if (!globalThis.isSecureContext || !('serviceWorker' in navigator) || state.choice?.preview || new URLSearchParams(location.search).get('runtime') === 'preview') return;
  try { await navigator.serviceWorker.register(new URL('./sw.js', import.meta.url), { scope: './' }); } catch { /* the page works online without it */ }
}

boot();
