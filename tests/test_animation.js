"use strict";
// Browser-independent smoke test of animation rendering and controls, with real Python trace.
const assert=require("node:assert/strict"),vm=require("node:vm"),fs=require("node:fs"),cp=require("node:child_process");
const modelTrace=JSON.parse(cp.execFileSync("python3",["-S","-c","import json;from jun_transformer_lab.model import Model;print(json.dumps(Model().analyze('the sky is')))"],{encoding:"utf8"}));
let draws=0,labels=[],next=1;const frames=new Map();
const canvas=new Proxy({}, {get(o,k){return o[k]||(o[k]=(...args)=>{draws++;if(k==="fillText")labels.push(args[0]);});},set(o,k,v){o[k]=v;return true;}});
class Elem{
 constructor(){this.children=[];this.listeners={};this.value="";this.attributes={};this.textContent="";this.disabled=false;}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=items;}
 setAttribute(k,v){this.attributes[k]=v;}
 removeAttribute(k){delete this.attributes[k];}
 addEventListener(k,fn){this.listeners[k]=fn;}
 getContext(){return canvas;}
}
const elems=new Map();const get=id=>{if(!elems.has(id))elems.set(id,new Elem());return elems.get(id);};
get("head").value="0";get("anim-speed").value="1";
const context=vm.createContext({document:{getElementById:get,createElement:()=>new Elem()},window:{matchMedia:()=>({matches:false})},requestAnimationFrame:fn=>{const id=next++;frames.set(id,fn);return id;},cancelAnimationFrame:id=>frames.delete(id),trace:modelTrace});
const run=code=>vm.runInContext(code,context);
run(fs.readFileSync("jun_transformer_lab/static/app.js","utf8"));
assert.equal(get("anim-play").disabled,true);
run("result=trace; query=3; key=3; animLoad();");
assert.equal(get("anim-play").disabled,false);
assert.equal(get("anim-prev").disabled,true);
for(let step=0;step<6;step++){
 labels=[];const before=draws;run("animSeek("+step+");");
 assert.ok(draws>before);
 assert.ok(get("anim-title").textContent.startsWith((step+1)+" / 6"));
 assert.equal(get("anim-stages").children[step].attributes["aria-current"],"step");
 if(step===3)assert.ok(get("anim-facts").textContent.includes("1.0000"));
 if(step===5)assert.ok(labels.some(x=>x.includes("blue")));
}
assert.equal(get("anim-next").disabled,true);
run("animSeek(0);animPlay();");
assert.equal(frames.size,1);
assert.equal(get("anim-play").textContent,"Ⅱ 一時停止");
function frame(t){const [id,cb]=frames.entries().next().value;frames.delete(id);cb(t);}
for(let t=0;t<=2500;t+=100)frame(t);
assert.equal(run("animStep"),1);
run("animPause();");assert.equal(frames.size,0);assert.equal(run("animPlaying"),false);
get("anim-speed").value="2";run("animSeek(4);animPlay();");
for(let t=0;t<=2500;t+=100){if(!frames.size)break;frame(t);}
assert.equal(run("animStep"),5);assert.equal(run("animPlaying"),false);
run("animPlay();");assert.equal(run("animStep"),0);
run("animPause();query=0;animSeek(3);");assert.ok(labels.some(x=>x.includes("マスク")));
get("head").value="1";run("animSync();animDraw();");assert.ok(get("anim-facts").textContent.includes("Head 2"));
run("animSeek(2);");
assert.ok(get("anim-facts").textContent.includes("Q₀="));
console.log("Animation: all 6 stages, real trace, seek, pause, speed, replay, mask and head passed");
