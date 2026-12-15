import assert from "node:assert/strict";
import test from "node:test";
import { gridLayout, observeGridWidth } from "../src/components/gridLayout.ts";
import { subscribeProgress } from "../src/hooks/subscribeProgress.ts";

test("columns fill the viewport, including one-column widths", () => {
  for (const [width,count] of [[248,1],[510,2],[1010,4],[1450,6]]) {
    const {columns,tileSize,gap} = gridLayout(width);
    assert.equal(columns,count);
    assert.equal(tileSize*columns + gap*(columns-1) + 48,width);
  }
});
test("measure the mounted scroller immediately, then resize and disconnect", () => {
  let resize, observed, disconnected=false;
  globalThis.ResizeObserver=class {
    constructor(fn) { resize=fn; }
    observe(el) { observed=el; }
    disconnect() { disconnected=true; }
  };
  const el={clientWidth:510}, widths=[];
  const stop=observeGridWidth(el,w=>widths.push(w));
  assert.equal(observed,el);
  el.clientWidth=1010; resize();
  assert.deepEqual(widths,[510,1010]);
  stop();
  assert.ok(disconnected);
});
test("progress burst coalesces and completion cancels the stale update", () => {
  let source, pending, closed=false;
  globalThis.EventSource=class {
    constructor(url) { assert.equal(url,"http://localhost/events/progress"); source=this; }
    close() { closed=true; }
  };
  globalThis.window={setTimeout(fn){pending=fn;return 1},clearTimeout(){pending=undefined}};
  const states=[], completed=[];
  const stop=subscribeProgress("http://localhost",p=>states.push(p.state),id=>completed.push(id));
  const emit=state=>source.onmessage({data:JSON.stringify({state,job_id:"j"})});
  for(let i=0;i<100;i++) emit("running");
  assert.deepEqual(states,["running"]); assert.equal(typeof pending,"function");
  emit("complete"); assert.deepEqual(completed,["j"]);
  assert.equal(pending,undefined); assert.deepEqual(states,["running","complete"]);
  stop(); assert.ok(closed);
});
