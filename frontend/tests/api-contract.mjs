import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { readFileSync } from "node:fs";

const root = fileURLToPath(new URL("../../", import.meta.url));
function developmentSchema() {
  const schemaProbe = spawnSync("backend/.venv/Scripts/python.exe", ["-c", [
    "import json, tempfile",
    "from pathlib import Path",
    "from backend.api import create_app",
    "from backend.config import AppConfig",
    "with tempfile.TemporaryDirectory() as directory:",
    "    app = create_app(AppConfig(), Path(directory))",
    "    print(json.dumps(app.openapi()))",
    "    from backend.tests.windows_offline import OfflinePolicy",
    "    import asyncio",
    "    asyncio.set_event_loop_policy(OfflinePolicy())",
    "    from fastapi.testclient import TestClient",
    "    with TestClient(app): pass",
  ].join("\n")], {cwd:root, encoding:"utf8"});
  assert.equal(schemaProbe.status, 0, schemaProbe.stderr);
  return JSON.parse(schemaProbe.stdout.split(/\r?\n/).find(line => line.startsWith('{"openapi"')));
}

async function developmentClient() {
  const { build } = await import("esbuild");
  const bundled = await build({entryPoints:["frontend/src/api/client.ts"],absWorkingDir:root,bundle:true,write:false,format:"esm",logLevel:"silent"});
  return import("data:text/javascript;base64," + Buffer.from(bundled.outputFiles[0].contents).toString("base64"));
}

async function offlineClient() {
  // The HTTP contract never uses IPC or the native folder dialog.
  const { registerHooks } = await import("node:module");
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (["@tauri-apps/api/core", "@tauri-apps/plugin-dialog"].includes(specifier)) {
        const stub = 'export function invoke(){throw Error("Unexpected native call")} export {invoke as open}';
        return { shortCircuit: true, url: "data:text/javascript," + encodeURIComponent(stub) };
      }
      return next(specifier, context);
    }
  });
  try {
    return await import("../src/api/client.ts");
  } finally {
    hooks.deregister();
  }
}

const packaged = process.argv.includes("--packaged");
const schema = packaged ? JSON.parse(readFileSync(0, "utf8")) : developmentSchema();
const client = packaged ? await offlineClient() : await developmentClient();
const base = "http://localhost";
const filter={album_id:2,favorite:true,unfiled:false,has_gps:false,has_faces:true,orientation:'portrait',filename:'abc',camera:'Sony',folder_id:1,person_id:2,trip_id:3,category:"Nature",scene_cluster_id:4,date_from:"2025-01-01",date_to:"2026-01-01"};
const calls = [];
globalThis.fetch = async (url, init) => {
  const {pathname, searchParams}=new URL(url);
  const route=Object.keys(schema.paths).find(template =>
    new RegExp("^"+template.replace(/\{\w+\}/g,"[0-9]+")+"$").test(pathname));
  const method=(init.method ?? "GET").toLowerCase();
  const operation=schema.paths[route]?.[method];
  assert.ok(operation, method+" "+pathname);
  const queryNames=new Set(operation.parameters?.filter(p=>p.in==="query").map(p=>p.name));
  for (const key of searchParams.keys()) assert.ok(queryNames.has(key),route+": "+key);
  if(init.body) {
    const ref=operation.requestBody.content["application/json"].schema.$ref.split("/").pop();
    const model=schema.components.schemas[ref], payload=JSON.parse(init.body);
    for(const key of Object.keys(payload)) assert.ok(key in model.properties,key);
    for(const key of model.required ?? []) assert.ok(key in payload,key);
  }
  calls.push(method+" "+route);
  return Response.json({items:[]});
};
const cases = {
  fetchBackups:[],createBackup:[],fetchLibrary:[],createAlbum:['Travel',[2]],renameAlbum:[1,'Trip'],
  deleteAlbum:[1],changeAlbumPhotos:[1,[1,2],true],changeFavorites:[[2],false],
  fetchHealth:[],fetchStats:[],fetchFolders:[],addFolder:["synthetic",false],rescanFolder:[1,true],deleteFolder:[1],
  fetchPhotos:[{offset:0,limit:120,search:"sky",filter,sort:"date_desc",grouped:true,stackId:"123"}],fetchPhotoDetail:[1],
  editStack:["123",{cover:2}],
  fetchStackDetails:["123"],
  fetchStackCovers:["123"],
  removeStackOutlier:["123",2],
  splitWrongStack:["123"],
  mergePhotosIntoStack:[{photoIds:[1,2],groupType:"similar_stack",coverPhotoId:1}],
  undoLastStackCorrection:[],
  fetchStackReviewSuggestions:[],
  resolveStackReviewSuggestion:[1,"accept"],
  fetchPeople:[],fetchReviewPairs:[5],renamePerson:[1,"Jamie"],fetchTrips:[],renameTrip:[1,"Trip"],fetchCategories:[],
  mergePeople:[1,2],previewBatchMerge:[1,[2,3],1],batchMergePeople:[{targetId:1,sourceIds:[2,3],expectedVersion:1,confirmCooccurrence:true}],undoLastMerge:[2],removePersonFace:[1,9],setPersonAvatar:[1,9],fetchPersonFaces:[1],
  fetchPersonSuggestions:[1,{limit:5,includeDismissed:true}],rejectPersonSuggestion:[1,2,1,"different"],dismissPersonSuggestion:[1,2,1],restoreDismissedSuggestions:[1],fetchPairRejections:[],deletePairRejection:[1],
  fetchUnassignedFaces:[{targetPersonId:1,mode:"ranked",scoringMode:"centroid",offset:0,limit:10,includeDismissed:true,includeRejected:true}],
  previewFaceAssignment:[1,[11,12],1],
  assignUnassignedFaces:[{targetId:1,faceIds:[11,12],expectedVersion:1,allowRemovedRestore:false}],
  undoLastFaceAssignment:[2],
  rejectUnassignedFace:[1,11,1,"not them"],
  dismissUnassignedFace:[1,11,1],
  restoreDismissedUnassignedFaces:[1],
  fetchFaceRejections:[1],
  deleteFaceRejection:[1,5],
  fetchSettings:[],updateSettings:[{faces:{model_name:"buffalo_l"},scenes:{batch_size_gpu:12}}],triggerRecluster:[],
  fetchCacheStats:[],rebuildCaches:[true],
  establishBackendSession:[],
  searchPhotos:[{filter:{...filter,similar_to:1},offset:0,limit:120}],fetchDuplicates:[.96,10]
};
for(const [name,args] of Object.entries(cases)) await client[name](base,...args);
assert.deepEqual(
  Object.keys(client).filter(k=>![
    "resolveBackendUrl",
    "resolveBackendConnection",
    "setBackendToken",
    "hasBackendToken",
    "isTauriRuntime",
    "pickFolderNative",
  ].includes(k)).sort(),
  Object.keys(cases).sort()
);
assert.ok(schema.paths["/events/progress"].get && schema.paths["/api/shutdown"].post && schema.paths["/api/auth/session"].post);
console.log(calls.length+" client methods matched FastAPI methods, paths, query keys and request body fields; progress and shutdown routes present.");
