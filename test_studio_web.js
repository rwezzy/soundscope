// Offline dashboard behavior checks. Run: node test_studio_web.js
// No server, sensors, browser microphone, model calls or arm connection.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const nodes = new Map();
function element(id) {
  if (!nodes.has(id)) nodes.set(id, {
    textContent: '', value: '', checked: true, disabled: false, hidden: false,
    dataset: {}, style: {}, children: [], attributes: {},
    replaceChildren() { this.children = []; },
    append(...items) { this.children.push(...items); },
    setAttribute(k, v) { this.attributes[k] = v; },
    removeAttribute(k) { delete this.attributes[k]; },
    scrollIntoView() {},
  });
  return nodes.get(id);
}
const classes = new Set();
const context = vm.createContext({
  document: {
    getElementById: element,
    createElement: tag => ({...element(Symbol(tag)), append(...items) { this.children.push(...items); }}),
    activeElement: null,
    body: {classList: {toggle(name) { if (classes.has(name)) { classes.delete(name); return false; } classes.add(name); return true; }}},
  },
  // Startup polling intentionally remains pending; test only explicit transitions.
  fetch: () => new Promise(() => {}),
  AbortSignal: {timeout: () => undefined},
  setTimeout: () => {},
  Date, URL, console,
});
vm.runInContext(fs.readFileSync(path.join(__dirname, 'studio_web/app.js'), 'utf8'), context);
const run = source => vm.runInContext(source, context);

run("connected=true;status={meta:{enabled:true,remaining:0},jobs:[],media_available:{e:{audio:true,image:true}}};selected='e';selectedEvent={id:'e',pixel:[4,5]};updateButtons();");
for (const id of ['voice','interpret','sound','context','segment']) assert.equal(element(id).disabled, true, id);
assert.match(element('voice').title, /allowance/);
assert.equal(element('palette').disabled, false, 'free controls survive exhausted Meta allowance');
assert.equal(element('preview').disabled, false, 'free coordinate preview remains available');
run('status.meta.remaining=2;updateButtons();');
assert.equal(element('sound').disabled, false);
assert.equal(element('segment').disabled, false);
run("selectedEvent.pixel=null;updateButtons();");
assert.equal(element('segment').disabled, true, 'no acoustic point must not enable SAM');

run('connected=false;displayConnection();updateButtons();');
assert.equal(element('live').textContent, 'DISCONNECTED');
assert.equal(element('live').dataset.state, 'error');
assert.equal(element('preview').disabled, true);
run('connected=true;status={frame_age_s:.1,stable:true,demo:false};displayConnection();');
assert.equal(element('live').textContent, 'LIVE VIDEO');
run('status.frame_age_s=4;displayConnection();');
assert.equal(element('live').textContent, 'VIDEO STALE');
run('status.paused=true;displayConnection();');
assert.equal(element('live').textContent, 'PAUSED');
run('status={frame_age_s:.1,stable:true,demo:true};displayConnection();');
assert.equal(element('live').textContent, 'SIMULATED VIDEO');
assert.notEqual(element('live').dataset.state, 'live');
run('status.rig={array_origin_camera_m:[0,-.128,.014]};displayRig();');
assert.match(element('rig-setup').textContent, /128 mm above/);
run('status.rig.array_origin_camera_m=[0,.08,0];displayRig();');
assert.match(element('rig-setup').textContent, /80 mm below/);

run('fitVideo(1280,720);');
assert.equal(element('video-shell').style.aspectRatio, '1280 / 720');
run('fitVideo(0,0);');
assert.equal(element('video-shell').style.aspectRatio, '1280 / 720', 'invalid frame dimensions must not collapse stage');
element('large-view').onclick();
assert.equal(element('large-view').attributes['aria-pressed'], 'true');
assert(classes.has('large-view'));
element('large-view').onclick();
assert.equal(element('large-view').attributes['aria-pressed'], 'false');
assert(!classes.has('large-view'));
assert.equal(run("relativeTime('invalid')"), '');
assert.match(run('relativeTime(new Date(Date.now()-120000).toISOString())'), /^2m ago$/);

console.log('PASS: dashboard budget gates, stale/live/demo labels, point gate, aspect ratio and large-view toggle.');
