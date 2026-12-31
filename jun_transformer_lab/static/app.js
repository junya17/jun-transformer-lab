"use strict";
const $=id=>document.getElementById(id);
let result=null,query=0,key=0,busy=false;
const f=n=>Number(n).toFixed(4);
function el(tag,txt,cls){const x=document.createElement(tag);if(txt!==undefined)x.textContent=String(txt);if(cls)x.className=cls;return x;}
function clear(node){node.replaceChildren();}
function table(headers,rows){const t=el("table"),head=el("thead"),tr=el("tr");headers.forEach(v=>tr.append(el("th",v)));head.append(tr);t.append(head);const body=el("tbody");rows.forEach(r=>{const line=el("tr");r.forEach(v=>line.append(el("td",v)));body.append(line);});t.append(body);return t;}
async function api(path,data){const token=$("token").value.trim();if(!token)throw Error("セッショントークンを入力してください");const response=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-Lab-Token":token},body:JSON.stringify(data),cache:"no-store"});const json=await response.json();if(!response.ok)throw Error(json.error||"通信エラー");return json;}
function status(msg,err=false){$("status").textContent=msg;$("status").className=err?"error":"";}
async function run(action){if(busy)return;busy=true;["analyze","generate","corpus-button"].forEach(id=>$(id).disabled=true);status("計算中…");try{await action();status("完了しました。");}catch(e){status(e.message,true);}finally{busy=false;["analyze","generate","corpus-button"].forEach(id=>$(id).disabled=false);}}
function renderTokens(){const box=$("tokens");clear(box);result.tokens.forEach((t,i)=>{const b=el("button",t.model_token,"chip"+(i===query?" active":""));b.type="button";b.append(el("small","ID "+t.id+" · pos "+i+(t.text!==t.model_token?" · "+t.text:"")));b.addEventListener("click",()=>{query=i;key=i;renderTrace();animSync();animDraw(1);});box.append(b);});}
function renderTrace(){if(!result)return;renderTokens();const t=result.trace;const names=result.tokens.map(x=>x.model_token);$("selected").textContent="選択中: "+names[query]+" / 位置 "+query;const emb=$("embedding");clear(emb);emb.append(table(["次元","Token embedding","Position","合計"],t.x[query].map((v,i)=>[i,f(t.embedding[query][i]),f(t.position[query][i]),f(v)])));
const h=t.heads[Number($("head").value)];const heat=$("heat");clear(heat);const tbl=el("table",undefined,"heat"),hr=el("tr");hr.append(el("th","Q ↓ / K →"));names.forEach(x=>hr.append(el("th",x)));tbl.append(hr);h.attention.forEach((row,i)=>{const tr=el("tr");tr.append(el("th",names[i]));row.forEach((p,j)=>{const td=el("td"),masked=j>i,b=el("button",masked?"×":(100*p).toFixed(1)+"%",""+(masked?"masked":"heat"+Math.min(9,Math.floor(p*10)))+(i===query&&j===key?" selected":""));b.type="button";b.setAttribute("aria-label",names[i]+" → "+names[j]+(masked?" マスク":" "+(p*100).toFixed(2)+"%"));b.addEventListener("click",()=>{query=i;key=j;renderTrace();animSync();animDraw(1);});td.append(b);tr.append(td);});tbl.append(tr);});heat.append(tbl);
const qkv=$("qkv");clear(qkv);qkv.append(el("h3",names[query]+" → "+names[key]+" の計算"));const score=h.raw_scores[query][key],prob=h.attention[query][key];qkv.append(el("div","Q · K / √"+h.q[query].length+" = "+f(score)+" → "+(key>query?"−∞（マスク）":f(score))+" → Softmax "+(prob*100).toFixed(2)+"%","mathline"));
qkv.append(table(["次元","Q（行）","K（列）","V（列）","Attention×Vの合計（行）"],h.q[query].map((v,i)=>[i,f(v),f(h.k[key][i]),f(h.v[key][i]),f(h.context[query][i])])));
const ff=$("ffn");clear(ff);const stages=[["入力 X","x"],["Head結合","joined"],["Attention出力","projected"],["Residual 1","residual1"],["LayerNorm 1","norm1"],["FFN ReLU","ff_hidden"],["FFN 出力","ff_output"],["Residual 2","residual2"],["LayerNorm 2","norm2"]];const tbl2=table(["段階","次元","ベクトル"],[]);const body=tbl2.querySelector("tbody");stages.forEach(([label,k])=>{const row=el("tr");row.append(el("td",label),el("td",t[k][query].length),el("td",t[k][query].map(f).join(", "),"vector"));body.append(row);});ff.append(tbl2);}
function renderPrediction(){const p=result.predictions[0];$("prediction").replaceChildren(el("div",p.token+"  "+(100*p.probability).toFixed(2)+"%","big"),el("p","語彙 "+result.vocab_size+" 個 · Temperature "+result.temperature+" · 上位10件"));clear($("distribution"));result.predictions.slice(0,10).forEach(v=>{const row=el("div",undefined,"prob-row"),bar=el("progress");bar.max=1;bar.value=v.probability;bar.setAttribute("aria-label",v.token+"の確率");row.append(el("span",v.token),bar,el("span",(100*v.probability).toFixed(2)+"%"));$("distribution").append(row);});$("distribution").append(table(["Token","Logit","Probability"],result.predictions.slice(0,10).map(v=>[v.token,f(v.logit),f(v.probability)])));}
function drawLoss(){const tr=result.metadata.training;const raw=tr.loss;const points=Array.isArray(raw)?raw.map((p,i)=>typeof p==="number"?[i,p]:Array.isArray(p)?p:[p.step,p.loss]):[];if(!points.length)return;const canvas=$("loss"),c=canvas.getContext("2d"),w=canvas.width,hh=canvas.height;const max=Math.max(...points.map(p=>p[1])),last=points.at(-1);c.clearRect(0,0,w,hh);c.strokeStyle="#45566e";c.beginPath();c.moveTo(45,10);c.lineTo(45,hh-28);c.lineTo(w-12,hh-28);c.stroke();c.fillStyle="#aab9ce";c.font="12px system-ui";c.fillText(max.toFixed(2),4,20);c.fillText("0",26,hh-28);c.fillText("0",45,hh-8);c.fillText(String(last[0]),w-42,hh-8);c.strokeStyle="#96e9ba";c.lineWidth=2;c.beginPath();points.forEach(([s,l],i)=>{const x=45+(w-60)*s/Math.max(last[0],1),y=hh-28-(hh-45)*l/max;i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();$("loss-info").textContent="訓練損失: "+points[0][1].toFixed(4)+" → "+last[1].toFixed(4);}
$("example").addEventListener("change",()=>{$("prompt").value=$("example").value;});
$("temperature").addEventListener("input",()=>{$("temp-value").value=Number($("temperature").value).toFixed(1);});
$("head").addEventListener("change",()=>{renderTrace();animSync();animDraw(1);});
$("analyze").addEventListener("click",()=>run(async()=>{result=await api("/api/analyze",{text:$("prompt").value,temperature:Number($("temperature").value)});query=result.tokens.length-1;key=query;renderTrace();renderPrediction();drawLoss();animLoad();}));
$("generate").addEventListener("click",()=>run(async()=>{const g=await api("/api/generate",{text:$("prompt").value,temperature:Number($("temperature").value),steps:Number($("steps").value),mode:$("mode").value,seed:Number($("seed").value)});clear($("generated"));g.generated.forEach(t=>{const b=el("div",t.token,"chip");b.append(el("small",(100*t.probability).toFixed(2)+"%"));$("generated").append(b);});$("stop").textContent="終了: "+g.stop_reason+" · "+g.mode+" · seed "+g.seed;}));
$("corpus-button").addEventListener("click",()=>run(async()=>{const d=await api("/api/corpus",{});const box=$("corpus");clear(box);const list=el("ol");d.corpus.forEach(s=>list.append(el("li",s)));box.append(list,el("p","語彙: "+d.vocab.join(", ")));$("corpus-details").open=true;$("corpus-details").scrollIntoView();}));

// Replay the exact forward trace. Time is pedagogical, not wall-clock model latency.
const animNames=["Token","Embedding","Q / K / V","Attention","FFN","Softmax"];
let animStep=0, animPlaying=false, animElapsed=0, animLast=null, animFrame=null;
const reducedMotion=window.matchMedia("(prefers-reduced-motion: reduce)");
const animDuration=2400;
const ac=$("anim-canvas").getContext("2d");
function animText(txt,x,y,color="#e8edf5",size=16,align="left"){ac.fillStyle=color;ac.font=size+"px system-ui";ac.textAlign=align;ac.fillText(String(txt),x,y);}
function animRect(x,y,w,h,fill,stroke="#344256"){ac.fillStyle=fill;ac.fillRect(x,y,w,h);ac.strokeStyle=stroke;ac.strokeRect(x+.5,y+.5,w-1,h-1);}
function compact(s){return s.length>12?s.slice(0,11)+"…":s;}
function animVector(v,x,y,w,cellH=30){const max=Math.max(.00001,...v.map(Math.abs));const cell=w/v.length;v.forEach((n,i)=>{const alpha=.2+.8*Math.abs(n)/max;animRect(x+i*cell,y,cell-2,cellH,n>=0?"rgba(96,215,158,"+alpha+")":"rgba(174,135,243,"+alpha+")","#263247");});}
function animArrow(x1,y1,x2,y2,color="#96e9ba",width=2){ac.strokeStyle=color;ac.lineWidth=width;ac.beginPath();ac.moveTo(x1,y1);ac.lineTo(x2,y2);ac.stroke();const a=Math.atan2(y2-y1,x2-x1);ac.beginPath();ac.moveTo(x2,y2);ac.lineTo(x2-9*Math.cos(a-.45),y2-9*Math.sin(a-.45));ac.lineTo(x2-9*Math.cos(a+.45),y2-9*Math.sin(a+.45));ac.closePath();ac.fillStyle=color;ac.fill();}
function animParticle(x,y,color,r=4){ac.beginPath();ac.arc(x,y,r,0,2*Math.PI);ac.fillStyle=color;ac.fill();}
function animSync(){
 const ok=!!result;
 $("anim-play").disabled=!ok;$("anim-prev").disabled=!ok||animStep===0;$("anim-next").disabled=!ok||animStep===5;$("anim-reset").disabled=!ok;
 $("anim-play").textContent=animPlaying?"Ⅱ 一時停止":"▶ 再生";
 Array.from($("anim-stages").children).forEach((b,i)=>{b.disabled=!ok;b.className=i===animStep?"current":i<animStep?"done":"";if(i===animStep)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current");});
 if(!ok)return;
 const t=result.trace, name=result.tokens[query].model_token,h=t.heads[Number($("head").value)],p=result.predictions[0];
 const descriptions=[
 ["単語をトークンIDに変換","入力テキストを単語・記号に分解します。学習語彙にないものはUNK。BOSは文の開始です。",result.tokens.map(a=>a.model_token+" = "+a.id).join("  /  ")],
 ["Embedding + Position","学習済みの単語ベクトルと位置ベクトルを足します。緑は正、紫は負。","選択: "+name+" ｜ "+t.x[query].length+"次元 ｜ X₀ = "+f(t.embedding[query][0])+" + "+f(t.position[query][0])+" = "+f(t.x[query][0])],
 ["Query / Key / Value","入力ベクトルを別々の重み行列で射影します。選択中のHeadの数値を表示。","Head "+(Number($("head").value)+1)+" ｜ Q₀="+f(h.q[query][0])+" / K₀="+f(h.k[query][0])+" / V₀="+f(h.v[query][0])],
 ["Self-Attention","選択したQueryが過去・現在のKeyに割り当てる重み。線の太さと%は実際のAttention。未来はマスクします。","Query: "+name+" ｜ 重み合計 "+h.attention[query].reduce((a,b)=>a+b,0).toFixed(4)+" ｜ Head "+(Number($("head").value)+1)],
 ["Residual / LayerNorm / FFN","2つのHeadを結合したAttention出力を残差・正規化・FFNへ通し、次の表現へ変換。","選択: "+name+" ｜ "+t.norm1[query].length+" → "+t.ff_hidden[query].length+" → "+t.norm2[query].length+" 次元"],
 ["Softmax・次トークン予測","最後の位置のLogitsを正規化し、語彙全体の確率を計算。ここでは最大確率の候補を表示。","最後の位置: "+result.tokens.at(-1).model_token+" ｜ Temperature "+result.temperature+" ｜ 最大候補 "+p.token+" = "+(p.probability*100).toFixed(2)+"%"]
 ][animStep];
 $("anim-title").textContent=(animStep+1)+" / 6  "+descriptions[0];$("anim-description").textContent=descriptions[1];$("anim-facts").textContent=descriptions[2];
}
function animDraw(progress=1){
 ac.clearRect(0,0,900,330);animRect(0,0,900,330,"#101823","#101823");
 if(!result){animText("Token → Embedding → Q/K/V → Attention → FFN → Softmax",450,154,"#aab9ce",17,"center");return;}
 const t=result.trace,h=t.heads[Number($("head").value)],tokens=result.tokens,n=tokens.length, q=query;
 const selected=tokens[q].model_token;const tween=reducedMotion.matches?1:Math.max(0,Math.min(1,progress));
 animText(animNames[animStep],24,30,"#96e9ba",18);
 if(animStep===0){
   animText("入力トークン → 語彙ID",24,65,"#aab9ce",14);
   tokens.forEach((tok,i)=>{const x=24+(i%8)*107,y=92+Math.floor(i/8)*104;const a=Math.max(0,Math.min(1,tween*n-i));ac.globalAlpha=.25+.75*a;animRect(x,y,98,78,i===q?"#234638":"#253247",i===q?"#96e9ba":"#43536a");animText(compact(tok.model_token),x+49,y+27,"#fff",14,"center");animText("ID "+tok.id,x+49,y+56,"#96e9ba",12,"center");ac.globalAlpha=1;});
 }else if(animStep===1){
   animText("選択トークン: "+compact(selected),24,64,"#aab9ce",15);
   [["Token embedding",t.embedding[q]],["Position embedding",t.position[q]],["X = E + P",t.x[q]]].forEach(([label,v],i)=>{const y=98+i*73;animText(label,24,y+20,"#e8edf5",15);ac.globalAlpha=i===2?.25+.75*tween:1;animVector(v,230,y,640,32);ac.globalAlpha=1;});
   animText("+",199,162,"#96e9ba",24);animText("=",199,235,"#96e9ba",24);
 }else if(animStep===2){
   animText("入力 X ("+compact(selected)+")",24,65,"#aab9ce",14);animVector(t.x[q],24,85,240,30);
   [["Query",h.q[q]],["Key",h.k[q]],["Value",h.v[q]]].forEach(([label,v],i)=>{const y=75+i*81;animArrow(276,100,408,y+15,"#7599b6",2);animParticle(276+132*tween,100+(y+15-100)*tween,"#96e9ba");animText(label,425,y+19,"#e8edf5",16);animVector(v,505,y,365,30);});
   animText("X × Wq / Wk / Wv",24,150,"#aab9ce",13);
 }else if(animStep===3){
   const columns=Math.min(8,n),rows=Math.ceil(n/columns),span=840/columns;
   const sourceX=450,sourceY=83;
   animRect(370,48,160,35,"#234638","#96e9ba");animText("Q: "+compact(selected),450,70,"#e8edf5",14,"center");
   tokens.forEach((tok,i)=>{const x=30+(i%columns)*span,y=143+Math.floor(i/columns)*87, cx=x+(span-10)/2,weight=h.attention[q][i],masked=i>q,color=masked?"#536276":"rgba(150,233,186,"+(.15+.85*weight)+")";
      ac.save();if(masked)ac.setLineDash([3,5]);ac.lineWidth=masked?1:1+8*weight;ac.strokeStyle=color;ac.beginPath();ac.moveTo(sourceX,sourceY);ac.lineTo(cx,y);ac.stroke();ac.restore();
      if(!masked&&weight>0)animParticle(sourceX+(cx-sourceX)*tween,sourceY+(y-sourceY)*tween,"#96e9ba",2+5*weight);
      animRect(x,y,span-10,62,masked?"#1b202b":"#28374a",masked?"#344256":"#618c77");animText(compact(tok.model_token),cx,y+22,masked?"#8291a6":"#e8edf5",12,"center");animText(masked?"× マスク":(weight*100).toFixed(1)+"%",cx,y+44,masked?"#8291a6":"#96e9ba",12,"center");
   });
   animText("各KeyのVを重み付き加算 → context "+h.context[q].length+"次元",450,rows===2?318:260,"#aab9ce",13,"center");
 }else if(animStep===4){
   const xs=[25,315,605],vs=[t.norm1[q],t.ff_hidden[q],t.norm2[q]],labels=["LayerNorm 1","FFN / ReLU","LayerNorm 2"];
   vs.forEach((v,i)=>{const x=xs[i];animText(labels[i],x+125,90,"#e8edf5",16,"center");animText(v.length+" dimensions",x+125,111,"#aab9ce",12,"center");animRect(x,132,250,88,"#223043");ac.globalAlpha=.25+.75*Math.max(0,Math.min(1,tween*3-i));animVector(v,x+10,155,230,42);ac.globalAlpha=1;if(i<2)animArrow(x+252,175,x+283,175,"#96e9ba");});
   animText("Residual + normalization     •     16 → 32 → 16",450,267,"#aab9ce",16,"center");
 }else{
   const ps=result.predictions.slice(0,5);
   animText("最終トークンから次の語彙を予測",24,63,"#aab9ce",14);
   ps.forEach((p,i)=>{const y=86+i*43;animText(compact(p.token),24,y+18,"#e8edf5",15);animRect(142,y,540,25,"#273449");ac.fillStyle=i===0?"#96e9ba":"#aa91ed";ac.fillRect(142,y,540*p.probability*tween,25);animText((p.probability*100).toFixed(2)+"%",699,y+18,"#e8edf5",14);});
   animText("最大確率: "+compact(ps[0].token),450,319,"#96e9ba",17,"center");
 }
}
function animPause(){animPlaying=false;animLast=null;if(animFrame!==null){cancelAnimationFrame(animFrame);animFrame=null;}animSync();}
function animSeek(step){animPause();animStep=Math.min(5,Math.max(0,step));animElapsed=0;animSync();animDraw(1);}
function animTick(now){
 if(!animPlaying)return;
 if(animLast!==null)animElapsed+=Math.min(100,now-animLast)*Number($("anim-speed").value);
 animLast=now;
 if(animElapsed>=animDuration){
   if(animStep===5){animDraw(1);animPause();return;}
   animStep++;animElapsed=0;animSync();
 }
 animDraw(Math.min(1,animElapsed/(animDuration*.7)));animFrame=requestAnimationFrame(animTick);
}
function animPlay(){
 if(!result)return;
 if(animPlaying){animPause();return;}
 if(animStep===5&&animElapsed>=animDuration){animStep=0;animElapsed=0;}
 animPlaying=true;animLast=null;animSync();animFrame=requestAnimationFrame(animTick);
}
function animLoad(){animSeek(0);}
animNames.forEach((name,i)=>{const b=el("button",(i+1)+" "+name);b.type="button";b.addEventListener("click",()=>animSeek(i));$("anim-stages").append(b);});
$("anim-play").addEventListener("click",animPlay);
$("anim-prev").addEventListener("click",()=>animSeek(animStep-1));
$("anim-next").addEventListener("click",()=>animSeek(animStep+1));
$("anim-reset").addEventListener("click",()=>animSeek(0));
animSync();animDraw();
