import {useEffect, useRef, useState} from "react";
import {API} from "./api";

type Point = [number, number];
export type Options = {
  line_ratio:number;
  camera:string;
  calibration?: {points:Point[]; width_m:number; length_m:number};
};
export type Report = {
  mobility?: {heatmap:number[][]; median_kmh:number|null; speed_samples:number;
    alerts:{kind:string; seconds:number; tracks:number[]}[]};
  forecast?: {seconds:number; counts:number[]; next:number|null;
    ridge_mae?:number; persistence_mae?:number; test_windows?:number};
};

export function Setup({file, options, change}:{file:File; options:Options; change:(o:Options)=>void}) {
  const ref = useRef<HTMLVideoElement>(null);
  const c = options.calibration;
  useEffect(()=>{
    const url = URL.createObjectURL(file);
    if(ref.current) ref.current.src=url;
    return ()=>URL.revokeObjectURL(url);
  },[file]);
  return <div className="lab">
    <label>Camera name <input maxLength={70} value={options.camera}
      onChange={e=>change({...options,camera:e.target.value})}/></label>
    <p>Counting line · {Math.round(options.line_ratio*100)}% from top</p>
    <input style={{width:'100%'}} type="range" min="5" max="95" value={options.line_ratio*100}
      onChange={e=>change({...options,line_ratio:Number(e.target.value)/100})}/>
    <label><input type="checkbox" checked={!!c} onChange={e=>change({...options,
      calibration:e.target.checked?{points:[],width_m:0,length_m:0}:undefined})}/> Estimate road speed</label>
    {c && <p>Click a known road rectangle clockwise, starting at far left. Enter measured dimensions in metres.</p>}
    <div style={{position:"relative",marginBlock:12}}>
      <video muted playsInline preload="auto" style={{width:"100%",display:"block"}} ref={ref}/>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{position:"absolute",inset:0,width:"100%",height:"100%",cursor:c?"crosshair":"default"}}
        onClick={e=>{
          if(!c || c.points.length===4) return;
          const r=e.currentTarget.getBoundingClientRect();
          change({...options,calibration:{...c,points:[...c.points,[(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]]}});
        }}>
        <path d={`M0 ${100*options.line_ratio} h100`} stroke="#ffda59" strokeWidth=".7"/>
        {c && <polygon points={c.points.map(([x,y])=>[x*100,y*100].join(",")).join(" ")} fill="#36e6cc42" stroke="#36e6cc" strokeWidth=".6"/>}
        {c?.points.map(([x,y],i)=><circle key={i} cx={100*x} cy={100*y} r="1" fill="white"/>)}
      </svg>
    </div>
    {c && <><button onClick={()=>change({...options,calibration:{...c,points:[]}})}>Reset corners ({c.points.length}/4)</button>
      {(["width_m","length_m"] as const).map(k=><label key={k}> {k} <input type="number" min=".1" step=".1" value={c[k]||""}
        onChange={e=>change({...options,calibration:{...c,[k]:Number(e.target.value)}})}/></label>)}</>}
  </div>;
}

export function Insights({report,id}:{report:Report;id:string}) {
  const m=report.mobility, f=report.forecast;
  if(!m || !f) return null;
  const peak=Math.max(1,...m.heatmap.flat());
  return <section className="lab">
    <div className="labsplit">
      <div><h3>Road occupancy</h3>
        <div className="heat">{m.heatmap.flat().map((n,i)=><div key={i} title={n+" observations"}
          style={{background:n?`hsl(${180-160*Math.sqrt(n/peak)} 85% ${23+40*Math.sqrt(n/peak)}%)`:"#101c30"}}/>)}</div>
        <p>Image coordinates · tracked positions per cell · peak {peak===1?Math.max(...m.heatmap.flat()):peak}</p>
        <strong>Median speed · {m.median_kmh==null?"Unavailable":m.median_kmh+" km/h"}</strong>
        <p>{m.speed_samples} calibrated observations</p>
      </div>
      <div><h3>Crossings per {f.seconds}s</h3>
        <div className="flow">{f.counts.slice(-60).map((v,i)=><div key={i} title={v+" crossings"}
          style={{height:Math.max(1,100*v/Math.max(1,...f.counts.slice(-60)))+"%"}}/>)}</div>
        <p>Last {Math.min(60,f.counts.length)} complete windows</p>
        <strong>{f.next==null?"Forecast requires 120s of video":`Ridge forecast · ${f.next} next window`}</strong>
        {f.next!=null && <p>MAE · Ridge {f.ridge_mae?.toFixed(2)} / persistence {f.persistence_mae?.toFixed(2)} · {f.test_windows} test windows</p>}
      </div>
    </div>
    <h3>Review queue · {m.alerts.length}</h3>
    <p>Motion cues only. Check the footage before drawing conclusions.</p>
    <div style={{maxHeight:235,overflow:"auto"}}>{m.alerts.map((a,i)=><button key={i} onClick={()=>{
      const video=document.querySelector<HTMLVideoElement>(".video-container video");
      if(video){video.currentTime=Math.max(0,a.seconds-2);video.scrollIntoView({block:"center"});}
    }}>{a.seconds}s · {a.kind} · #{a.tracks.join(" + #")}</button>)}</div>
    <a href={API+"/api/jobs/"+id+"/csv"}>Download crossings CSV</a>
    <a download="report.json" href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(report,null,2))}>Download report JSON</a>
    <Evaluate key={id} id={id}/>
  </section>;
}

type Bench={train:number;test:number;first_test:string;last_test:string;scores:Record<string,{mae:number;rmse:number}>};
export function Benchmark(){
  const [data,set]=useState<Bench>();
  useEffect(()=>{fetch(API+"/api/benchmark").then(r=>r.ok?r.json():null).then(set).catch(()=>set(undefined))},[]);
  if(!data)return null;
  return <section className="lab">
    <h3>Forecast benchmark · I-94</h3>
    <p>UCI Metro Interstate · one hour ahead · {data.train} train / {data.test} test hours · {data.first_test.slice(0,10)} – {data.last_test.slice(0,10)}</p>
    <p>MAE / RMSE in vehicles per hour · lower is better · independent of uploaded footage</p>
    {Object.entries(data.scores).map(([name,s])=><div className="score" key={name}>
      <span>{name}</span><div style={{background:"#2dd4bf",height:7,width:s.mae/Math.max(...Object.values(data.scores).map(x=>x.mae))*100+"%"}}/>
      <span>{s.mae} / {s.rmse}</span></div>)}
  </section>;
}

function Evaluate({id}:{id:string}){
  const [scores,setScores]=useState<Record<string,number|null>>({});
  const [error,setError]=useState("");
  async function score(file:File){
    const body=new FormData();
    body.append("file",file);
    setError("");
    setScores({});
    try{
      const response=await fetch(API+"/api/jobs/"+id+"/evaluate",{method:"POST",body});
      const result=await response.json();
      if(response.ok)setScores(result.overall);
      else setError(result.detail || "Invalid labels");
    }catch{setError("Could not evaluate crossings");}
  }
  return <div>
    <h3>Validate crossings</h3>
    <p>Upload independent labels · CSV columns frame, class_name, direction · ±5 frames</p>
    <input type="file" accept=".csv" onChange={e=>{const f=e.target.files?.[0];if(f)void score(f);}}/>
    {error && <p role="alert">{error}</p>}
    {Object.entries(scores).map(([k,v])=><div key={k} className="class-row"><span>{k.replaceAll("_"," ")}</span><strong>{v==null?"—":Number(v.toFixed(4))}</strong></div>)}
  </div>;
}
