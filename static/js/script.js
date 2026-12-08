// Simple page switching keeps this prototype in plain JavaScript (no React).
const pages = ["home","predict","result","about"];
const names = {home:"Home",predict:"Predict",result:"Result",about:"About"};
function showPage(name){
  const prev=pages.find(p=>document.getElementById("page-"+p).classList.contains("active"));
  pages.forEach(p=>document.getElementById("page-"+p).classList.toggle("active",p===name));
  document.querySelectorAll(".nav button").forEach(b=>b.classList.toggle("active",b.dataset.page===name || (name==="result" && b.dataset.page==="predict")));
  document.getElementById("crumb-name").textContent=names[name]||"Home";
  if(name==="predict"&&prev==="result"){currentFeature=0;renderFeature();}   // "Try again" restarts at step 1
  window.scrollTo({top:0,behavior:"smooth"});
  if(window.lucide) lucide.createIcons();
}
document.querySelectorAll("[data-page]").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.page)));
document.querySelectorAll("[data-go]").forEach(b=>b.addEventListener("click",()=>showPage(b.dataset.go)));
const themeToggle=document.getElementById("theme-toggle");
try{ if(localStorage.getItem("roselle-theme")==="dark"){document.body.classList.add("dark");themeToggle.checked=true;} }catch(e){}
themeToggle.addEventListener("change",()=>{
  document.body.classList.toggle("dark",themeToggle.checked);
  try{localStorage.setItem("roselle-theme",themeToggle.checked?"dark":"light");}catch(e){}
});
 const features = [
  {id:"mean_radius",name:"Mean Radius",description:"The average distance from the center of the cell nucleus to its edge.",min:6.98,max:28.11,value:14.5,step:0.01,decimals:2,icon:"ruler"},
  {id:"mean_texture",name:"Mean Texture",description:"Measures variation in gray-scale values across the cell nucleus.",min:9.71,max:39.28,value:19.3,step:0.01,decimals:2,icon:"scan"},
  {id:"mean_perimeter",name:"Mean Perimeter",description:"The average length around the boundary of the cell nucleus.",min:43.79,max:188.5,value:91,step:0.01,decimals:2,icon:"circle"},
  {id:"mean_area",name:"Mean Area",description:"The average area enclosed by the cell nucleus boundary.",min:143.5,max:2501,value:654.9,step:0.1,decimals:1,icon:"shapes"},
  {id:"mean_smoothness",name:"Mean Smoothness",description:"Describes local variation in the radius lengths along the boundary.",min:0.05263,max:0.1634,value:0.096,step:0.00001,decimals:5,icon:"waves"},
  {id:"mean_compactness",name:"Mean Compactness",description:"Measures how compact the nucleus shape is.",min:0.01938,max:0.3454,value:0.104,step:0.00001,decimals:5,icon:"box"},
  {id:"mean_concavity",name:"Mean Concavity",description:"Measures the severity of inward curves along the nucleus boundary.",min:0,max:0.4268,value:0.088,step:0.00001,decimals:5,icon:"activity"},
  {id:"mean_concave_points",name:"Mean Concave Points",description:"Counts the inward-curving points along the nucleus boundary.",min:0,max:0.2012,value:0.048,step:0.00001,decimals:5,icon:"git-branch"},
  {id:"mean_symmetry",name:"Mean Symmetry",description:"Describes how similar the two sides of the nucleus are.",min:0.106,max:0.304,value:0.181,step:0.00001,decimals:5,icon:"scale"},
  {id:"mean_fractal_dimension",name:"Mean Fractal Dimension",description:"Describes the complexity of the nucleus boundary.",min:0.04996,max:0.09744,value:0.063,step:0.00001,decimals:5,icon:"fingerprint"}
];
let currentFeature = 0;
const slider = document.getElementById("feature-slider");
const chosenValues = Object.fromEntries(features.map(f=>[f.id,f.value]));
function formatFeatureValue(feature,value){return Number(value).toFixed(feature.decimals);}
function renderFeature(){
  const f=features[currentFeature];
  document.getElementById("current-step").textContent=String(currentFeature+1).padStart(2,"0");
  document.getElementById("wizard-title").textContent=f.name;
  document.getElementById("wizard-description").textContent=f.description;
  document.getElementById("wizard-icon").setAttribute("data-lucide",f.icon);
  slider.min=f.min;slider.max=f.max;slider.step=f.step;slider.value=chosenValues[f.id];
  document.getElementById("slider-value").textContent=formatFeatureValue(f,slider.value);
  document.getElementById("slider-min").textContent=formatFeatureValue(f,f.min);
  document.getElementById("slider-max").textContent=formatFeatureValue(f,f.max);
  document.querySelectorAll(".wizard-step").forEach((button,index)=>{
    button.classList.toggle("active",index===currentFeature);
    button.classList.toggle("completed",index<currentFeature);
    button.setAttribute("aria-current",index===currentFeature?"step":"false");
  });
  document.getElementById("previous-step").disabled=currentFeature===0;
  document.getElementById("next-step").innerHTML=currentFeature===features.length-1?'Get prediction <i data-lucide="arrow-right"></i>':'Next feature <i data-lucide="arrow-right"></i>';
  if(window.lucide) lucide.createIcons();
}
slider.addEventListener("input",()=>{
  const f=features[currentFeature];
  chosenValues[f.id]=Number(slider.value);
  document.getElementById("slider-value").textContent=formatFeatureValue(f,slider.value);
});
document.getElementById("previous-step").addEventListener("click",()=>{
  if(currentFeature>0){currentFeature--;renderFeature();}
});
document.getElementById("next-step").addEventListener("click",()=>{
  if(currentFeature<features.length-1){currentFeature++;renderFeature();}
  else{submitPrediction();}
});
document.querySelectorAll(".wizard-step").forEach((button,index)=>{
  button.addEventListener("click",()=>{currentFeature=index;renderFeature();});
});
document.getElementById("download-report").addEventListener("click",()=>{
  const r=lastResult;
  const lines=["Roselle_AI - Prediction summary",new Date().toLocaleString(),"",...features.map(f=>f.name+": "+formatFeatureValue(f,chosenValues[f.id])),""];
  if(r){lines.push("Result: "+r.label,"Probability of benign: "+r.p_benign+"%","Probability of malignant: "+r.p_malignant+"%","Decision threshold: "+Math.round(r.threshold*100)+"%","");}
  lines.push("Educational project. This is not a medical diagnosis.");
  const blob=new Blob([lines.join("\n")],{type:"text/plain"});
  const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download="roselle-ai-summary.txt";a.click();URL.revokeObjectURL(url);
});
// ================= Connection to the Flask API =================
// The page must be opened from Flask (http://127.0.0.1:5000) so that "/api/..." works.
let lastResult=null;
let rangesLoaded=false;
const apiName=(id)=>id.replaceAll("_"," ");                         // "mean_radius" -> "mean radius"
const prettyName=Object.fromEntries(features.map(f=>[apiName(f.id),f.name]));
const statusEl=document.getElementById("api-status");
function setStatus(online,text){statusEl.textContent=text;statusEl.classList.toggle("off",!online);}

// Ask the server for its info. Returns the info, or null if the server does not answer.
async function fetchInfo(){
const ctrl=new AbortController();
const timer=setTimeout(()=>ctrl.abort(),3000);                    // give up after 3 seconds
try{
  const res=await fetch("/api/info",{cache:"no-store",signal:ctrl.signal});
  if(!res.ok) return null;
  return await res.json();
}catch(e){return null;}
finally{clearTimeout(timer);}
}

function applyRanges(info){                                         // real min/max from the model
features.forEach(f=>{
  const r=info.ranges[apiName(f.id)];
  if(r){f.min=r[0];f.max=r[1];chosenValues[f.id]=Math.min(Math.max(chosenValues[f.id],f.min),f.max);}
});
renderFeature();
}

// Heartbeat: runs every 4 seconds, so the badge turns red when app.py is closed.
async function checkModel(){
if(location.protocol==="file:"){setStatus(false,"Open via http://127.0.0.1:5000");return;}
const info=await fetchInfo();
if(!info){setStatus(false,"Model offline");return;}
if(!rangesLoaded){applyRanges(info);rangesLoaded=true;}
setStatus(true,"Model online");
}
checkModel();
setInterval(checkModel,4000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden) checkModel();});

async function submitPrediction(){                                  // POST /api/predict
const btn=document.getElementById("next-step"),err=document.getElementById("api-error");
err.hidden=true;
const payload={};
features.forEach(f=>{payload[apiName(f.id)]=chosenValues[f.id];});
btn.disabled=true;btn.textContent="Analyzing...";
try{
  const res=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await res.json();
  if(!res.ok) throw new Error(data.error||("HTTP "+res.status));
  lastResult=data;renderResult(data);showPage("result");
}catch(e){
  if(e instanceof TypeError) setStatus(false,"Model offline");   // the server did not answer
  err.textContent="Could not get a prediction. Make sure app.py is running and open this page at http://127.0.0.1:5000. ("+e.message+")";
  err.hidden=false;
}finally{btn.disabled=false;renderFeature();}
}

function renderResult(d){
  const benign=d.label==="Benign", thr=Math.round(d.threshold*100);
  document.getElementById("result-status").classList.toggle("bad",!benign);
  document.getElementById("verdict").textContent=d.label;
  document.getElementById("verdict-sub").textContent=benign?"The tumor is likely non-cancerous.":"The tumor is likely cancerous. Please consult a doctor.";
  document.getElementById("verdict-icon-box").innerHTML='<i data-lucide="'+(benign?"check":"triangle-alert")+'" style="width:25px"></i>';
  document.getElementById("tile-benign").textContent=d.p_benign.toFixed(1)+"%";
  document.getElementById("tile-malignant").textContent=d.p_malignant.toFixed(1)+"%";
  document.getElementById("tile-threshold").textContent=thr+"%";
  document.getElementById("zone-bad").style.width=thr+"%";
  document.getElementById("zone-ok").style.width=(100-thr)+"%";
  document.getElementById("thr-tick").style.left=thr+"%";
  document.getElementById("thr-label").textContent=thr+"%";
  document.getElementById("side-thr").textContent=thr+"%";
  document.getElementById("pin").style.left=Math.min(Math.max(d.p_benign,1),99)+"%";   // keep the pin inside the bar
  document.getElementById("pin-label").textContent=d.p_benign.toFixed(1)+"%";
  document.getElementById("inputs-list").innerHTML=features.map(f=>"<dt>"+f.name+"</dt><dd>"+formatFeatureValue(f,chosenValues[f.id])+"</dd>").join("");
  const warn=document.getElementById("range-warn");
  warn.hidden=d.out_of_range.length===0;
  document.getElementById("range-list").textContent=d.out_of_range.map(n=>prettyName[n]||n).join(", ");
  if(window.lucide) lucide.createIcons();
}
if(window.lucide) lucide.createIcons();
