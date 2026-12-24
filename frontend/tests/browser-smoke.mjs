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
  const albums=[];
  const people = [{id: 1, name: "Sam", is_user_named:true, face_count: 2, photo_count: 2}, {id: 2, name:"Alex", is_user_named:false, face_count:9, photo_count:2}];
  let canUndoMerge = false;
  let membershipVersion = 1;
  let dismissed = false;
  let rejected = false;
  const face = {id:9, photo_id:1, bbox_x1:0.1,bbox_y1:0.1,bbox_x2:0.5,bbox_y2:0.5, person_cluster_id:1,person_name:"Sam"};
  const health = {status:"ok",db_ready:true,device_name:"GPU fixture",gpu_available:true};
  let settings = {face_model_options:{locked:false,installed:["buffalo_s","buffalo_l"]},watcher_enabled:false,prefer_gpu:true,faces:{model_name:"buffalo_s",det_thresh:.5,dbscan_eps:.4,dbscan_min_samples:2},scenes:{batch_size_gpu:48,zero_shot_threshold:.23,hdbscan_min_cluster_size:5},locations:{dbscan_eps_km:5,trip_gap_hours:48}};
  w.fetch = async (url, init={}) => {
    const u = new URL(url, location.href), p = u.pathname, method = init.method || "GET";
    w.audit.calls.push(method+" "+p);
    let data;
    if (p === "/health") data = health;
    else if (p === "/api/library") data = {
      favorite_count:photos.filter(a=>a.favorite).length,
      albums:albums.map(a=>({id:a.id,name:a.name,photo_count:a.ids.size,cover_photo_id:[...a.ids][0]??null})),
    };
    else if (p === "/api/albums" && method === "POST") {
      const {name,photo_ids}=JSON.parse(init.body);
      const a={id:albums.length+1,name,ids:new Set(photo_ids)};
      albums.push(a); data={album_id:a.id,changed_ids:photo_ids};
    }
    else if (p.startsWith("/api/albums/")) {
      const id=Number(p.split("/")[3]), a=albums.find(x=>x.id===id);
      if(method==="DELETE") { albums.splice(albums.indexOf(a),1); data={album_id:id}; }
      else if(method==="PATCH") { a.name=JSON.parse(init.body).name; data={album_id:id}; }
      else {
        const {photo_ids,present}=JSON.parse(init.body);
        const changed_ids=photo_ids.filter(i=>a.ids.has(i)!==present);
        changed_ids.forEach(i=>present?a.ids.add(i):a.ids.delete(i)); data={changed_ids};
      }
    }
    else if (p === "/api/favorites") {
      const {photo_ids,present}=JSON.parse(init.body);
      const changed_ids=photo_ids.filter(i=>!!photos[i-1].favorite!==present);
      changed_ids.forEach(i=>photos[i-1].favorite=present); data={changed_ids};
    }
    else if (p === "/api/folders/1/rescan" && method === "POST") {
      (w.audit.rescans ??= []).push(u.search);
      data = {job_id:"rescan-1"};
    }
    else if (p === "/api/folders") data = {items:[{id:1,path:"C:/Samples/Weekend",status:"ready",photo_count:250}]};
    else if (p === "/api/trips") data = {items:[]};
    else if (p === "/api/categories") data = {zero_shot:[],themes:[]};
    else if (p === "/api/stats") data = {total_photos:250,total_people:2,total_categories:0,total_themes:0};
    else if (p === "/api/people") data = {items:people,unassigned_faces:0,membership_version:membershipVersion,can_undo_merge:canUndoMerge,latest_merge:canUndoMerge?{merge_id:1,target_name:people[0].name,source_count:1,created_at:"2026-01-01"}:null,unresolved_decisions:0};
    else if (p === "/api/photos" || p === "/api/search") {
      if (w.audit.failNext) { w.audit.failNext=false; return new Response("Photo load failed",{status:503}); }
      const offset = Number(u.searchParams.get("offset")), limit=Number(u.searchParams.get("limit"));
      if (w.audit.catalogSize && !u.searchParams.has("stacks_only")) {
        const total=w.audit.catalogSize;
        const items=Array.from({length:Math.max(0,Math.min(limit,total-offset))},(_,i)=>({
          ...photos[i%photos.length],id:offset+i+1,file_name:"large-"+(offset+i+1),
        }));
        return Response.json({total,offset,limit,items,stack_count:0});
      }
      let results = photos;
      let stack_count=0;
      if(w.audit.stacks && u.searchParams.has("grouped")) {
        const stack=photos.slice(0,3).map(photo=>({...photo,stack_id:"example",stack_size:3,stack_kind:"exact"}));
        if (u.searchParams.has("stack_id")) results=stack;
        else {
          results=u.searchParams.has("stacks_only") ? [stack[0]] : [stack[0],...photos.slice(3)];
          stack_count=1;
        }
      } else if (u.searchParams.has("stacks_only")) results=[];
      if (u.searchParams.has("favorite")) results=results.filter(a=>a.favorite);
      if (u.searchParams.has("album_id")) results=results.filter(a=>albums.find(b=>b.id===Number(u.searchParams.get("album_id")))?.ids.has(a.id));
      if (u.searchParams.has("filename")) results=results.filter(a=>a.file_name.includes(u.searchParams.get("filename")));
      if (u.searchParams.has("person_id")) results=results.filter(a=>a.id===1);
      if (u.searchParams.has("camera")) results=results.filter(a=>String(u.searchParams.get("camera")).toLowerCase()==="sony" && a.id===1);
      if (u.searchParams.has("similar_to")) results=results.filter(a=>a.id!==Number(u.searchParams.get("similar_to"))).slice(0,60);
      if (u.searchParams.has("orientation")) results=results.filter(a=>u.searchParams.get("orientation")==="square");
      data = {total:results.length,stack_count,offset,limit,items:results.slice(offset,offset+limit)};
    } else if (p.startsWith("/api/photos/")) {
      const id=Number(p.split("/").pop());
      data={...photos[id-1],file_size:200,exif:{iso:100},categories:[],faces:[face]};
    } else if (p === "/api/backups") {
      data={count:1,latest:"example.sqlite",latest_ms:1760000000000,warning:null};
    } else if (p === "/api/settings") {
      if (method === "PATCH") {
        const body=JSON.parse(init.body);
        if(body.face_model_options || body.faces.model_name !== "buffalo_l") throw Error("Invalid face model patch");
        settings={...settings,...body};
      }
      data=settings;
    } else if (p === "/api/people/1/faces") data={person_id:1,faces:[face]};
    else if (p === "/api/people/1/avatar") data=people[0];
    else if (p === "/api/people/1/faces/9") data={status:"ok"};
    else if (p === "/api/people/1" && method === "PATCH") { people[0].name=JSON.parse(init.body).name; data=people[0]; }
    else if (p === "/api/people/review-pairs") data={membership_version:membershipVersion,items:dismissed||rejected||canUndoMerge?[]:[
      {target_id:1,candidate_id:2,target_face:"/api/media/face/9",candidate_face:"/api/media/face/10"}
    ]};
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
    else if (p === "/api/duplicates") data=w.audit.duplicates ? {groups:[{group_id:1,max_clip_similarity:0.99,min_hamming_distance:1,photos:[{...photos[0],file_path:"C:/Samples/Weekend/sample-1",file_size:2048},{...photos[1],file_path:"C:/Samples/Weekend/sample-2",file_size:2048}]}],total_groups:1,total_duplicate_photos:2} : {groups:[],total_groups:0,total_duplicate_photos:0};
    else if (p === "/api/stacks/suggestions") data={items:[],total:0};
    else if (p === "/api/stacks/example/covers") data={items:[],has_manual_override:false};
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
  const key=(k,opts={})=>w.dispatchEvent(new w.KeyboardEvent("keydown",{key:k,...opts}));
  const setInput=(el,v)=>{ Object.getOwnPropertyDescriptor(w.HTMLInputElement.prototype,"value").set.call(el,v); el.dispatchEvent(new w.Event("input",{bubbles:true})); };
  const calls=()=>w.audit.calls.filter(x=>x==="GET /api/photos").length;
  const row=()=>q("[style*='grid-template-columns']");
  const columns=()=>row() && w.getComputedStyle(row()).gridTemplateColumns.split(" ").length;
  await until(()=>columns()>=4,"wide grid");
  if (calls()!==1) throw Error("Expected one initial gallery page, got "+calls());
  await title("Verify file integrity");
  await until(()=>text().includes("SHA-256"),"verify confirmation");
  await click("Cancel");
  if(w.audit.rescans?.length) throw Error("Verification started on cancel");
  await title("Rescan folder");
  await until(()=>w.audit.rescans?.length===1,"quick rescan");
  await title("Verify file integrity");
  await click("Verify files");
  await until(()=>w.audit.rescans.length===2 && !q("dialog"),"full verification");
  if(w.audit.rescans.join(",")!==",?verify_hashes=true") throw Error("Wrong rescan mode");
  await title("Remove folder from library");
  await until(()=>text().includes("Original files stay on disk"),"remove folder confirmation");
  await click("Cancel");
  if(w.audit.calls.some(c=>c.startsWith("DELETE /api/folders"))) throw Error("Folder removed on cancel");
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
  await until(()=>q('[title="Set as person avatar"]'),"viewer and face");
  const stage=await until(()=>q('div[style*="touch-action: none"]'),"zoom stage");
  const zoom=()=>q('[role="dialog"] [aria-live="polite"]')?.textContent;
  stage.dispatchEvent(new w.WheelEvent("wheel",{bubbles:true,cancelable:true,deltaY:-120,clientX:220,clientY:300}));
  await until(()=>parseInt(zoom())>100,"wheel zoom");
  stage.dispatchEvent(new w.MouseEvent("dblclick",{bubbles:true,clientX:220,clientY:300}));
  await until(()=>zoom()==="100%","double-click fit");
  stage.dispatchEvent(new w.MouseEvent("dblclick",{bubbles:true,clientX:220,clientY:300}));
  await until(()=>parseInt(zoom())>100,"double-click zoom");
  key("0"); await until(()=>zoom()==="100%","keyboard fit");
  await title("Zoom in");
  await until(()=>text().includes("125%"),"zoom");
  key("ArrowRight");
  await until(()=>w.audit.calls.includes("GET /api/photos/2"),"keyboard navigation");
  await until(()=>zoom()==="100%","navigation resets zoom");
  frame.style.width="900px";
  frame.style.height="620px";
  await sleep(120);
  const viewerHeader=q('[role="dialog"] header');
  if(viewerHeader.scrollWidth>viewerHeader.clientWidth+1)
    throw Error("Viewer toolbar overflows "+viewerHeader.scrollWidth+" > "+viewerHeader.clientWidth);
  await until(()=>q('[title="Set as person avatar"]'),"face overlay");
  key("f");
  await until(()=>q('[aria-label="Remove from favorites"]'),"favorite in viewer");
  key("f",{shiftKey:true}); await until(()=>!q('[title="Set as person avatar"]'),"hide face boxes");
  key("i"); await until(()=>!text().includes("Details & EXIF"),"EXIF drawer");
  key("Escape");
  await until(()=>!q('[aria-label^="Photo viewer"]'),"viewer closed");
  await click("Favorites");
  await until(()=>q('.grid-count')?.textContent==="1 photo","favorite collection");
  await click("All Photos");
  await until(()=>q('img[alt="sample-4"]'),"all photos after favorites");
  q('[aria-label="Select sample-1"]').click();
  await until(()=>text().includes("1 selected"),"toggle selection");
  q('[aria-label="Select sample-3"]').dispatchEvent(new w.MouseEvent("click",{shiftKey:true,bubbles:true}));
  await until(()=>text().includes("3 selected"),"shift selection");
  await click("Combine photos");
  await until(()=>text().includes("Combine into one stack?"),"stack confirmation");
  await click("Cancel");
  await click("Compare");
  await click("Zoom together");
  await until(()=>q('dialog[open] img')?.style.transform.includes("2.5"),"synchronized comparison");
  q('[aria-label="Close comparison"]').click();
  await click("Add to album");
  const field=await until(()=>q('dialog[open] input'),"new album");
  setInput(field,"First trip");
  await click("Create and add");
  await click("First trip");
  await until(()=>q('.grid-count')?.textContent==="3 photos","album opened");
  await title("Manage album"); await click("Rename album");
  setInput(await until(()=>q('dialog[open] input'),"rename field"),"Jaipur");
  await click("Save name");
  await until(()=>q('h1')?.textContent==="Jaipur","renamed album");
  q('[aria-label="Select sample-2"]').click();
  await click("Remove from album");
  await until(()=>q('.grid-count')?.textContent==="2 photos","remove from album");
  await click("Undo");
  await until(()=>q('.grid-count')?.textContent==="3 photos","restore album item");
  await title("Find similar photos");
  await until(()=>q('.grid-count')?.textContent==="60 photos" && !q('img[alt="sample-1"]'),"similar photos");
  await title("Back to previous photos");
  await until(()=>q('.grid-count')?.textContent==="3 photos","back to album");
  q('img[alt="sample-1"]').closest("button").click();
  await until(()=>q('[aria-label^="Photo viewer"]'),"album viewer");
  await click("Add to album");
  await until(()=>q("dialog[open] .album-choice"),"add to existing album");
  const detailCount=()=>w.audit.calls.filter(c=>c.startsWith("GET /api/photos/")).length;
  const beforeNested=detailCount();
  key("ArrowRight");
  await sleep(80);
  if (detailCount()!==beforeNested) throw Error("Viewer navigated inside album dialog");
  q('[aria-label="Close dialog"]').click();
  await until(()=>!q('dialog[open]'),"nested dialog closed");
  key("Escape");
  await until(()=>!q('[aria-label^="Photo viewer"]'),"album viewer closed");
  await title("Manage album"); await click("Delete album");
  await until(()=>q("dialog[open] .danger-btn"),"delete album confirmation");
  await click("Cancel");
  if (w.audit.calls.includes("DELETE /api/albums/1")) throw Error("Album removed on cancel");
  await title("Manage album"); await click("Delete album");
  (await until(()=>q("dialog[open] .danger-btn"),"confirm delete album")).click();
  await until(()=>q('.grid-count')?.textContent==="250 photos" && !button("Jaipur"),"delete keeps photos");
  q('img[alt="sample-4"]').closest("button").dispatchEvent(new w.MouseEvent("click",{ctrlKey:true,bubbles:true}));
  await until(()=>text().includes("1 selected"),"Ctrl selection");
  key("a",{ctrlKey:true});
  await until(()=>text().includes("250 selected"),"select across unloaded pages");
  key("Escape");
  await until(()=>!q('[aria-label="Selected photos"]'),"cancel multi-select");
  w.audit.stacks=true;
  await click("Weekend");
  await until(()=>q('.grid-count')?.textContent==="248 items","grouped item count");
  await title("Show only grouped stacks");
  await until(()=>q('.grid-count')?.textContent==="1 stack","only collapsed stacks");
  q('[aria-label="Open stack of 3 photos"]').click();
  await until(()=>text().includes("Exact copies") && q('img[alt="sample-3"]'),"open stack members");
  await click("Photos");
  await until(()=>q('.grid-count')?.textContent==="1 stack","back to collapsed stacks");
  w.audit.stacks=false;
  await click("All Photos");
  await until(()=>q('.grid-count')?.textContent==="250 photos","reset stack scope");
  await title("Search mode"); await click("By file name");
  setInput(q('[aria-label="Search by file name"]'),"sample-218");
  await until(()=>q('.grid-count')?.textContent==="1 photo" && q('img[alt="sample-218"]'),"filename filter");
  await title("Clear search");
  await title("Search mode"); await click("By description");
  await click("Filters");
  const orientation=await until(()=>q('select'),"orientation control");
  orientation.value="landscape"; orientation.dispatchEvent(new w.Event("change",{bubbles:true}));
  await click("Apply filters");
  await until(()=>text().includes("No matching photos"),"no results after filter");
  await click("Clear filters");
  await until(()=>q('img[alt="sample-1"]'),"reset filters");
  await click("Filters");
  const personSelect=await until(()=>q('[aria-label="Filter by person"]'),"person filter");
  personSelect.value="1"; personSelect.dispatchEvent(new w.Event("change",{bubbles:true}));
  setInput(q('[aria-label="Filter by camera or lens"]'),"Sony");
  await click("Apply filters");
  await until(()=>q('.grid-count')?.textContent==="1 photo" && text().includes("Person: Sam") && text().includes("Camera: Sony"),"person and camera filter");
  await click("Clear filters");
  await until(()=>q('.grid-count')?.textContent==="250 photos","clear person and camera filter");
  await click("People");
  await until(()=>button("Review merge"),"automatic suggestion");
  const minimum=q('[aria-label="Minimum photos per person"]');
  if(minimum.value!=="5" || q('[title="Find matches for Alex"]') || !q('[title="Find matches for Sam"]')) throw Error("minimum distinct photos or named exception");
  await click("Show all (1 hidden)");
  await until(()=>q('[title="Find matches for Alex"]'),"restore rare profiles");
  minimum.value="10"; minimum.dispatchEvent(new w.Event("change",{bubbles:true}));
  await until(()=>!q('[title="Find matches for Alex"]'),"raise photo threshold");
  await click("Review merge");
  await until(()=>button("Confirm Merge") && !button("Confirm Merge").disabled,"suggested pair preview");
  if(w.audit.calls.includes("POST /api/people/merge/batch")) throw Error("suggestion auto merged");
  await click("Cancel");
  await until(()=>button("Review merge"),"cancel suggested merge");
  await click("Later");
  await until(()=>w.audit.calls.includes("POST /api/people/1/suggestions/dismiss") && !button("Review merge"),"snooze suggested pair");
  await title("Find matches for Sam");
  await click("Show 1 snoozed");
  await until(()=>text().includes("Side-by-Side Comparison"),"restore snoozed pair");
  q('[aria-label="Close match review"]').click();
  await until(()=>button("Review merge"),"restored automatic pair");
  await click("Different people");
  await until(()=>w.audit.calls.includes("POST /api/people/1/suggestions/reject") && !button("Review merge"),"separate automatic pair");
  await click("Separated Pairs");
  await click("Allow suggestions again");
  await until(()=>text().includes("No profiles have been marked"),"reconsider automatic pair");
  q('[aria-label="Separated People Pairs"] button').click();
  await until(()=>button("Review merge"),"reconsidered automatic pair");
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
  await until(()=>w.audit.calls.filter(c=>c==="POST /api/people/merge/preview").length>=2,"merge preview");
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
  await until(()=>w.audit.calls.filter(c=>c==="DELETE /api/people/rejections/1").length===2,"reverse rejection");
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
  w.audit.duplicates=true;
  await click("Duplicates");
  await until(()=>text().includes("Near-Duplicate Groups (1)"),"duplicate groups");
  await click("Compare");
  await until(()=>q('dialog[open] h2')?.textContent==="Compare photos","compare duplicates");
  q('[aria-label="Close comparison"]').click();
  await until(()=>!q('dialog[open]'),"close duplicate compare");
  w.audit.duplicates=false;
  await click("All Photos");
  await until(()=>row(),"photos");
  await click("Duplicates");
  await until(()=>text().includes("No near-duplicate photos found"),"duplicates empty");
  await click("All Photos");
  await until(()=>row(),"photos");
  w.audit.failNext=true;
  setInput(q('[aria-label="Search by description"]'),"ocean");
  await until(()=>q('[role="alert"]'),"search error");
  await click("Retry");
  await until(()=>row(),"search retry");
  setInput(q('[aria-label="Search by description"]'),"");
  await until(()=>button("Grouped"),"back to browsing");
  await click("People");
  await until(()=>q('[aria-label="Minimum photos per person"]')?.value==="10","saved people filter");
  w.audit.catalogSize=100000;
  const started=performance.now(), startCalls=calls();
  await click("All Photos");
  await until(()=>q('img[alt="large-1"]'),"first large catalog item");
  const bigGrid=row().parentElement.parentElement;
  bigGrid.scrollTop=bigGrid.scrollHeight;
  await until(()=>q('img[alt="large-100000"]'),"100k final row");
  const rendered=doc.querySelectorAll(".photo-tile").length;
  if(rendered>100 || calls()-startCalls>8) throw Error("Too many tiles or requests for 100k jump");
  const benchmark=Math.round(performance.now()-started)+" ms for 100k simulated open and jump, "+rendered+" mounted tiles";
  await title("Compact thumbnails");
  await until(()=>columns()>=4,"compact density");
  await title("Large thumbnails");
  await until(()=>columns()===2,"large density");
  await title("Comfortable thumbnails");
  await title("Collapse sidebar");
  await until(()=>row().parentElement.parentElement.clientWidth>=810,"collapsed rail");
  await title("Expand sidebar");
  await until(()=>columns()===3 && row().parentElement.parentElement.clientWidth<700,"expanded rail");
  w.audit.catalogSize=0;
  await click("Settings & Hardware");
  const models=await until(()=>q('select[aria-describedby="model-help"]'),"face model selection");
  models.value="buffalo_l";
  models.dispatchEvent(new w.Event("change",{bubbles:true}));
  await click("Back up now");
  await until(()=>text().includes("Catalog backup verified."),"backup");
  await until(()=>text().includes("Persistent Derived Caches"),"cache panel");
  await click("Rebuild Caches");
  await until(()=>w.audit.calls.includes("POST /api/cache/rebuild"),"rebuild caches");
  await click("Save");
  await until(()=>text().includes("Settings saved."),"save");
  key("Escape");
  if(w.audit.errors.length) throw Error(w.audit.errors.join("; "));
  return "PASS "+benchmark+"; favorites, range select, comparison, album create/rename/remove/undo, similar images, filename and orientation filters; grid resize and final row; SSE burst; lightbox navigation, wheel/double-click/key zoom, EXIF and face boxes; People edits & Unassigned modal; duplicates; search retry; settings & cache rebuild. No console errors.";
}

const [dist, output] = process.argv.slice(2);
if (!dist || !output) throw Error("Usage: node frontend/tests/browser-smoke.mjs frontend/dist <output.html>");
const assets=join(dist,"assets"), files=readdirSync(assets);
const js=readFileSync(join(assets,files.find(n=>n.endsWith(".js"))),"utf8");
const css=readFileSync(join(assets,files.find(n=>n.endsWith(".css"))),"utf8");
const fixture='<head><meta charset="utf-8"><style>'+css+'</style><script>('+fixtures.toString()+')()<\/script><script type="module">'+js.replaceAll("</script","<\\/script")+'<\/script></head><body><div id="root"></div></body>';
const escaped=JSON.stringify(fixture).replaceAll("<","\\u003c");
writeFileSync(output,'<!doctype html><title>Lumina UI regression</title><pre id="result">Running</pre><iframe style="width:1400px;height:820px"></iframe><script>const frame=document.querySelector("iframe");frame.onload=async()=>{try{result.textContent=await ('+check.toString()+')()}catch(e){result.textContent="FAIL "+e.message}document.title=result.textContent;if(typeof dump==="function")dump(result.textContent+"\\n")};frame.srcdoc='+escaped+'<\/script>');
