import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Package the production bundle with an in-memory API in an offline browser test page.
function fixtures() {
  const w = window;
  w.audit = { calls: [], errors: [], failNext: false };
  const pixel = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
  const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src");
  Object.defineProperty(HTMLImageElement.prototype, "src", {
    ...src, set(value) { src.set.call(this, String(value).includes("/api/media/") ? pixel : value); }
  });
  const logError = console.error.bind(console);
  console.error = (...args) => { w.audit.errors.push(args.join(" ")); logError(...args); };
  addEventListener("unhandledrejection", e => w.audit.errors.push(String(e.reason)));
  addEventListener("error", e => w.audit.errors.push(e.message));
  w.EventSource = class {
    constructor() { w.audit.sse = this; }
    close() {}
  };
  const photos = Array.from({length: 250}, (_, i) => ({
    id: i+1, folder_id: 1, file_name: "sample-" + (i+1), width: 100, height: 100,
    effective_at: "2026-01-01", thumbnail_url: "/api/media/thumb/" + (i+1)
  }));
  const people = [{id: 1, name: "Sam", face_count: 2, photo_count: 2}, {id: 2, name:"Alex", face_count:2, photo_count:2}];
  let canUndoMerge = false;
  let membershipVersion = 1;
  let dismissed = false;
  let rejected = false;
  const face = {id:9, photo_id:1, bbox_x1:0.1,bbox_y1:0.1,bbox_x2:0.5,bbox_y2:0.5, person_cluster_id:1,person_name:"Sam"};
  const health = {status:"ok",db_ready:true,device_name:"GPU fixture",gpu_available:true};
  let settings = {watcher_enabled:false,prefer_gpu:true,faces:{det_thresh:.5,dbscan_eps:.4,dbscan_min_samples:2},scenes:{batch_size_gpu:48,zero_shot_threshold:.23,hdbscan_min_cluster_size:5},locations:{dbscan_eps_km:5,trip_gap_hours:48}};
  w.fetch = async (url, init={}) => {
    const u = new URL(url, location.href), p = u.pathname, method = init.method || "GET";
    w.audit.calls.push(method+" "+p);
    let data;
    if (p === "/health") data = health;
    else if (p === "/api/folders" || p === "/api/trips") data = {items:[]};
    else if (p === "/api/categories") data = {zero_shot:[],themes:[]};
    else if (p === "/api/stats") data = {total_photos:250,total_people:2,total_categories:0,total_themes:0};
    else if (p === "/api/people") data = {items:people,unassigned_faces:0,membership_version:membershipVersion,can_undo_merge:canUndoMerge,latest_merge:canUndoMerge?{merge_id:1,target_name:people[0].name,source_count:1,created_at:"2026-01-01"}:null,unresolved_decisions:0};
    else if (p === "/api/photos" || p === "/api/search") {
      if (w.audit.failNext) { w.audit.failNext=false; return new Response("Photo load failed",{status:503}); }
      const offset = Number(u.searchParams.get("offset")), limit=Number(u.searchParams.get("limit"));
      data = {total:photos.length,offset,limit,items:photos.slice(offset,offset+limit)};
    } else if (p.startsWith("/api/photos/")) {
      const id=Number(p.split("/").pop());
      data={...photos[id-1],file_size:200,exif:{iso:100},categories:[],faces:[face]};
    } else if (p === "/api/backups") {
      data={count:1,latest:"example.sqlite",latest_ms:1760000000000,warning:null};
    } else if (p === "/api/settings") {
      if (method === "PATCH") settings=JSON.parse(init.body);
      data=settings;
    } else if (p === "/api/people/1/faces") data={person_id:1,faces:[face]};
    else if (p === "/api/people/1/avatar") data=people[0];
    else if (p === "/api/people/1/faces/9") data={status:"ok"};
    else if (p === "/api/people/1" && method === "PATCH") { people[0].name=JSON.parse(init.body).name; data=people[0]; }
    else if (p === "/api/people/1/suggestions") {
      if (w.audit.failSuggestionsNext) { w.audit.failSuggestionsNext=false; return new Response("Suggestion timeout",{status:500}); }
      const cand = (!dismissed && !rejected) ? [{
        person_id:2, name:"Alex", is_user_named:false, avatar_url:null, face_count:2, photo_count:2,
        similarity:0.61, peak_similarity:0.65, support_photos:2,
        reason:"Matches across 2 of 2 sample photos in Alex (cosine similarity 0.61)",
        target_sample_faces:[{id:9,photo_id:1,det_score:.99,face_url:"/api/media/face/9",thumbnail_url:"/api/media/thumb/1"}],
        candidate_sample_faces:[{id:10,photo_id:2,det_score:.98,face_url:"/api/media/face/10",thumbnail_url:"/api/media/thumb/2"}]
      }] : [];
      data={person_id:1,person_name:people[0].name,membership_version:membershipVersion,model_name:"buffalo_s",candidates:cand,dismissed_count:dismissed?1:0,latency_ms:1.2,cache_memory_bytes:1024};
    } else if (p === "/api/people/1/suggestions/dismiss") { dismissed=true; data={status:"dismissed",person_id:1,candidate_id:2,membership_version:membershipVersion}; }
    else if (p === "/api/people/1/suggestions/restore-dismissed") { dismissed=false; data={status:"restored",person_id:1,restored_count:1}; }
    else if (p === "/api/people/1/suggestions/reject") { rejected=true; membershipVersion+=1; data={status:"rejected",rejection_id:1,person_id:1,candidate_id:2,membership_version:membershipVersion}; }
    else if (p === "/api/people/rejections" && method === "GET") { data={items:rejected?[{id:1,person_a_id:1,person_a_name:people[0].name,person_a_avatar_url:null,person_b_id:2,person_b_name:"Alex",person_b_avatar_url:null,reason:null,created_at:"2026-01-01"}]:[]}; }
    else if (p === "/api/people/rejections/1" && method === "DELETE") { rejected=false; membershipVersion+=1; data={status:"deleted",rejection_id:1,membership_version:membershipVersion}; }
    else if (p === "/api/people/merge") data=people[1];
    else if (p === "/api/people/merge/preview") data={target:{...people[0],sample_faces:[{id:9,photo_id:1,det_score:.99,face_url:"/api/media/face/9",thumbnail_url:"/api/media/thumb/1"}]},sources:[{...people[1],sample_faces:[{id:10,photo_id:2,det_score:.98,face_url:"/api/media/face/10",thumbnail_url:"/api/media/thumb/2"}]}],distinct_photo_count:4,total_face_count:4,membership_version:membershipVersion,co_occurring_photo_count:0,co_occurring_photos:[],rejected_pair_count:0,requires_extra_confirmation:false};
    else if (p === "/api/people/merge/batch") { canUndoMerge=true; membershipVersion+=1; data={...people[0],photo_count:4,face_count:4,membership_version:membershipVersion,merge_id:1,merged_sources_count:1}; }
    else if (p === "/api/people/merge/undo") { canUndoMerge=false; membershipVersion+=1; data={status:"undone",undone_merge_id:1,restored_count:2,restored_profiles:people,membership_version:membershipVersion,can_undo_merge:false}; }
    else if (p === "/api/duplicates") data={groups:[],total_groups:0,total_duplicate_photos:0};
    else if (p === "/api/stacks/suggestions") data={items:[],total:0};
    else if (p === "/api/cache/stats") data={cache_db_path:"cache.db",schema_version:1,tracked_payload_bytes:1024,disk_bytes:4096,max_cache_bytes:536870912,corruption_recoveries:0,entries:{grouping_features_cache:2,media_face_cache:2,media_clip_cache:2}};
    else if (p === "/api/cache/rebuild" && method === "POST") data={cleared:true,manual_decisions_preserved:true,job_id:"rebuild-1",stats:{cache_db_path:"cache.db",schema_version:1,tracked_payload_bytes:0,disk_bytes:4096,max_cache_bytes:536870912,corruption_recoveries:0,entries:{grouping_features_cache:0,media_face_cache:0,media_clip_cache:0}}};
    else if (p === "/api/people/unassigned-faces") data={membership_version:membershipVersion,target:null,mode:"all",scoring_mode:"centroid",model_name:"buffalo_s",ranking_available:false,ranking_unavailable_reason:null,total:0,total_unassigned:0,offset:0,limit:20,abstained_count:0,rejected_count:0,dismissed_count:0,can_undo_assignment:false,latest_assignment:null,items:[]};
    else throw Error("Unexpected route "+method+" "+p);
    return Response.json(data);
  };
}

async function check() {
  const frame=document.querySelector("iframe"), doc=frame.contentDocument, w=frame.contentWindow;
  const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const until=async (fn,msg) => {
    for(let i=0;i<100;i++) { const value=fn(); if(value) return value; await sleep(50); }
    throw Error(msg+"; "+w.audit.errors.join("; "));
  };
  const q=s=>doc.querySelector(s);
  const text=()=>q("#root")?.textContent||"";
  const button=s=>[...doc.querySelectorAll("button")].find(b=>!b.disabled && b.textContent.trim().startsWith(s));
  const click=async s=>(await until(()=>button(s),s)).click();
  const title=async s=>(await until(()=>q('[title="'+s+'"]'),s)).click();
  const key=k=>w.dispatchEvent(new w.KeyboardEvent("keydown",{key:k}));
  const setInput=(el,v)=>{ Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype,"value").set.call(el,v); el.dispatchEvent(new w.Event("input",{bubbles:true})); };
  const calls=()=>w.audit.calls.filter(x=>x==="GET /api/photos").length;
  const row=()=>q("[style*='grid-template-columns']");
  const columns=()=>row() && w.getComputedStyle(row()).gridTemplateColumns.split(" ").length;
  await until(()=>columns()>=4,"wide grid");
  frame.style.width="790px";
  await until(()=>columns()===2,"ResizeObserver columns");
  const scroller=row().parentElement.parentElement;
  scroller.scrollTop=scroller.scrollHeight;
  await until(()=>q('img[alt="sample-250"]'),"final virtual row");
  scroller.scrollTop=0;
  await until(()=>q('img[alt="sample-1"]'),"first virtual row");
  const before=calls();
  for(let i=0;i<60;i++) w.audit.sse.onmessage({data:JSON.stringify({state:"running",job_id:"test",stage:"ingesting",current:i,total:60,percent:i,stats:{}})});
  await sleep(450);
  if(calls()!==before) throw Error("progress refetched photos");
  q('img[alt="sample-1"]').closest("button").click();
  await title("Zoom in");
  await until(()=>text().includes("125%"),"zoom");
  key("ArrowRight");
  await until(()=>w.audit.calls.includes("GET /api/photos/2"),"keyboard navigation");
  await until(()=>q('[title="Set as person avatar"]'),"face overlay");
  key("f"); await until(()=>!q('[title="Set as person avatar"]'),"hide face boxes");
  key("i"); await until(()=>!text().includes("Details & EXIF"),"EXIF drawer");
  key("Escape");
  await click("People");
  await title("Rename person");
  const name=q("input[autofocus]") || doc.activeElement;
  setInput(name,"Jamie"); name.dispatchEvent(new w.KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
  await until(()=>w.audit.calls.includes("PATCH /api/people/1"),"rename");
  await title("Manage faces & avatar");
  await title("Set as cover avatar");
  await title("Remove misclassified face");
  await until(()=>w.audit.calls.includes("DELETE /api/people/1/faces/9"),"remove");
  q("h3").parentElement.querySelector("button").click();
  await click("Merge People");
  const cards=doc.querySelectorAll("button.rounded-full,button.overflow-hidden.rounded-full");
  if(cards.length<2) throw Error("missing person cards");
  cards[0].click(); await sleep(80); cards[1].click();
  await until(()=>w.audit.calls.includes("POST /api/people/merge/preview"),"merge preview");
  if(w.audit.calls.includes("POST /api/people/merge/batch") || w.audit.calls.includes("POST /api/people/merge")) throw Error("avatar click committed merge");
  await click("Confirm Merge");
  await until(()=>w.audit.calls.includes("POST /api/people/merge/batch"),"batch merge");
  await click("Undo Merge");
  await until(()=>w.audit.calls.includes("POST /api/people/merge/undo"),"undo merge");
  await until(()=>w.audit.calls.lastIndexOf("GET /api/people") > w.audit.calls.lastIndexOf("POST /api/people/merge/undo"),"people refresh after undo");
  w.audit.failSuggestionsNext=true;
  await title("Find matches for Jamie");
  await until(()=>text().includes("Could not load suggestions"),"suggestion error");
  await click("Retry");
  await until(()=>text().includes("Side-by-Side Comparison"),"side by side review");
  await click("Later");
  await until(()=>text().includes("Show 1 snoozed"),"dismissed state");
  await click("Show 1 snoozed");
  await until(()=>text().includes("Side-by-Side Comparison"),"restored dismissed");
  await click("Different people");
  await until(()=>text().includes("No likely matches found"),"rejected state");
  q('[aria-label="Close match review"]').click();
  await click("Separated Pairs");
  await until(()=>text().includes("Allow suggestions again"),"rejections list");
  await click("Allow suggestions again");
  await until(()=>w.audit.calls.includes("DELETE /api/people/rejections/1"),"reverse rejection");
  q('[aria-label="Separated People Pairs"] button').click();
  await title("Find matches for Jamie");
  await until(()=>text().includes("Side-by-Side Comparison"),"suggestions after unreject");
  await click("Review");
  await until(()=>text().includes("Distinct-photo union: 4 photos"),"match confirmation summary");
  await click("Confirm Merge");
  await until(()=>w.audit.calls.filter(c=>c==="POST /api/people/merge/batch").length===2,"match merge confirm");
  await click("Undo Merge");
  await until(()=>w.audit.calls.filter(c=>c==="POST /api/people/merge/undo").length===2,"second undo");
  await click("Unassigned Faces");
  await until(()=>w.audit.calls.includes("GET /api/people/unassigned-faces"),"unassigned modal");
  key("Escape");
  await click("Duplicates");
  await until(()=>text().includes("No near-duplicate photos found"),"duplicates");
  await click("All Photos");
  await until(()=>row(),"photos");
  w.audit.failNext=true;
  setInput(q('[placeholder="Semantic search..."]'),"ocean");
  await until(()=>q('[role="alert"]'),"search error");
  await click("Retry");
  await until(()=>row(),"search retry");
  await click("Settings & Hardware");
  await click("Back up now");
  await until(()=>text().includes("Catalog backup verified."),"backup");
  await until(()=>text().includes("Persistent Derived Caches"),"cache panel");
  await click("Rebuild Caches");
  await until(()=>w.audit.calls.includes("POST /api/cache/rebuild"),"rebuild caches");
  await click("Save");
  await until(()=>text().includes("Settings saved."),"save");
  key("Escape");
  if(w.audit.errors.length) throw Error(w.audit.errors.join("; "));
  return "PASS grid resize and final row; SSE burst; lightbox navigation, zoom, EXIF and face boxes; People edits & Unassigned modal; duplicates; search retry; settings & cache rebuild. No console errors.";
}

const [dist, output] = process.argv.slice(2);
if (!dist || !output) throw Error("Usage: node frontend/tests/browser-smoke.mjs frontend/dist <output.html>");
const assets=join(dist,"assets"), files=readdirSync(assets);
const js=readFileSync(join(assets,files.find(n=>n.endsWith(".js"))),"utf8");
const css=readFileSync(join(assets,files.find(n=>n.endsWith(".css"))),"utf8");
const fixture='<head><meta charset="utf-8"><style>'+css+'</style><script>('+fixtures.toString()+')()<\/script><script type="module">'+js.replaceAll("</script","<\\/script")+'<\/script></head><body><div id="root"></div></body>';
const escaped=JSON.stringify(fixture).replaceAll("<","\\u003c");
writeFileSync(output,'<!doctype html><title>Lumina UI regression</title><pre id="result">Running</pre><iframe style="width:1400px;height:820px"></iframe><script>const frame=document.querySelector("iframe");frame.onload=async()=>{try{result.textContent=await ('+check.toString()+')()}catch(e){result.textContent="FAIL "+e.message}document.title=result.textContent;if(typeof dump==="function")dump(result.textContent+"\\n")};frame.srcdoc='+escaped+'<\/script>');
