import { $,h,percent,visible } from '../viz/dom.js';
import { gap } from '../viz/gap.js';
import { provenanceMark } from '../viz/provenance.js';
import { activityOf,attentionShares,attentionWitness,nearestRecorded } from './witness-data.js';
import { svg,withActivity,layerPicker,nearestOffer,sequenceLength } from './witness-ui.js';
const heads=new Map();
const MOST=6;
// In plain words: the answer's own words the model looked back at, and the
// question as one entry (its tokens are recorded as numbers, not as text).
function renderPlain(root,{run,selection}) {
  const say=(text)=>h('p',{className:'demo-note'},text);
  let activity,position=selection.get().position;
  try {
    activity=activityOf(run);
    if(!activity){root.replaceChildren(gap({what:'This answer did not record what the model looked back at.'}));return;}
    if(position===null){root.replaceChildren(say('Pick a word to see what the model looked back at.'));return;}
    const prompt=run.inputTokenIds?.length??0,found=attentionShares(activity,position);
    const word=(p)=>{const text=run.tokens[p-prompt]?.text??'';return text.trim()||visible(text);};
    if(!found){
      const queried=[...new Set(activity.frames.filter(f=>f.role==='attention-query').map(f=>f.layer))];
      // The answer word recorded in the most layers; the nearest one when several tie.
      const depth=new Map(run.tokens.map((_,i)=>[prompt+i,queried.filter(l=>{try{return attentionWitness(activity,prompt+i,l,0)!==null;}catch{return false;}}).length]));
      const most=Math.max(0,...depth.values());
      const near=most?nearestRecorded(position,sequenceLength(run),(p)=>depth.get(p)===most):null;
      root.replaceChildren(say('This was not recorded for the picked word.'),
        ...(near===null?[]:[h('button',{type:'button',className:'btn btn-small',data:{nearest:near},on:{click:()=>selection.select({position:near})}},`See it for "${word(near)}"`)]));
      return;
    }
    const question=found.shares.slice(0,prompt).reduce((sum,v)=>sum+v,0);
    const own=found.shares.slice(prompt).map((share,i)=>({share,position:prompt+i})).sort((a,b)=>b.share-a.share);
    const rest=own.slice(MOST).reduce((sum,item)=>sum+item.share,0);
    const rows=[...(prompt?[{share:question,label:'Your question'}]:[]),...own.slice(0,MOST).map(item=>({...item,label:word(item.position)})),...(rest>0?[{share:rest,label:'Other words'}]:[])];
    root.replaceChildren(
      h('p',{},position<prompt?'What the model looked back at while reading this part of the question:':`Right after writing "${word(position)}", the model looked back at:`),
      h('ul',{className:'ws-looks'},...rows.map(row=>h('li',{},
        row.position===undefined?h('span',{},row.label):h('button',{type:'button',className:'btn btn-small',on:{click:()=>selection.select({position:row.position})}},row.label),
        h('span',{className:'ws-look-bar',style:`width: ${(row.share*100).toFixed(2)}%`,attrs:{'aria-hidden':'true'}}),h('span',{className:'site-num'},percent(row.share))))),
      say(`Worked out from ${run.layerOutputs?.layers?`${found.layers} of the model's ${run.layerOutputs.layers} layers`:`${found.layers} recorded layer${found.layers===1?'':'s'}`}. It shows where the model looked, not why it chose a word.`));
  } catch(error){root.replaceChildren(gap({what:`This recording cannot be shown: ${error.message}`}));}
}
export function renderAttention(context) {
  if(context.plain){const at=$('attention');if(at)renderPlain(at,context);return;}
  const {run,selection}=context,root=$('attention');
  withActivity(root,run,selection,(activity,position,layer)=>{
    const chosen=layer??activity.frames.find(f=>f.role==='attention-query')?.layer;
    const key=`${run.id}:${chosen}`,head=heads.get(key)??0;
    const witness=attentionWitness(activity,position,chosen,head);
    const controls=layerPicker(activity,'attention-query',chosen,selection);
    if(!witness){
      // The closest recorded query: at this layer first, then at any recorded layer.
      const recordedAt=(l)=>(p)=>{try{return attentionWitness(activity,p,l,0)!==null;}catch{return false;}};
      const length=sequenceLength(run);
      let target=null;
      const here=nearestRecorded(position,length,recordedAt(chosen));
      if(here!==null) target={position:here};
      else for(const l of [...new Set(activity.frames.filter(f=>f.role==='attention-query').map(f=>f.layer))]){
        const p=recordedAt(l)(position)?position:nearestRecorded(position,length,recordedAt(l));
        if(p!==null&&(!target||Math.abs(p-position)<Math.abs(target.position-position))) target={position:p,layer:l};
      }
      root.replaceChildren(controls,gap({what:'A complete query and all unmasked keys were not captured at this position and layer. Partial keys cannot define attention probabilities.'}),nearestOffer(run,selection,target,'a complete attention query'));return;}
    const picker=h('select',{ariaLabel:'Attention head',on:{change:e=>{heads.set(key,Number(e.target.value));renderAttention(context);}}},...Array.from({length:witness.heads},(_,i)=>h('option',{value:String(i),selected:i===head},String(i+1))));
    const ranked=witness.probabilities.map((probability,position)=>({probability,position})).filter(x=>x.probability>0).sort((a,b)=>b.probability-a.probability);
    const displayed=ranked.slice(0,24).sort((a,b)=>a.position-b.position), omitted=ranked.slice(24).reduce((s,x)=>s+x.probability,0);
    const chart=svg('svg',{viewBox:'0 0 800 250',role:'img','aria-label':'Reconstructed attention arcs, strongest 24 keys',style:'width:100%;max-height:300px;overflow:visible'});
    chart.append(svg('line',{x1:20,y1:210,x2:780,y2:210,stroke:'currentColor','stroke-opacity':'.25'}));
    const n=witness.probabilities.length,x=p=>20+760*p/Math.max(1,n-1),qx=x(position);
    for(const item of displayed){const kx=x(item.position),height=40+Math.abs(qx-kx)*.2;
      const path=svg('path',{d:`M ${qx} 210 Q ${(qx+kx)/2} ${210-height} ${kx} 210`,fill:'none',stroke:'currentColor','stroke-width':1+8*item.probability,'stroke-opacity':.25+.75*item.probability});
      path.append(svg('title',{},`Head ${head+1} → position ${item.position}: ${percent(item.probability)}`));chart.append(path);
    }
    chart.append(svg('circle',{cx:qx,cy:210,r:6,fill:'currentColor'}),svg('text',{x:qx,y:235,'text-anchor':'middle',fill:'currentColor'},`query ${position}`));
    root.replaceChildren(h('p',{},provenanceMark('reconstructed'),' CPU softmax of captured Q · K, with recorded scale, grouped-query head mapping, causal/window mask and softcap. Not kernel-bit-exact, and not causal attribution.'),h('div',{className:'site-controls'},controls,h('label',{},' Head ',picker)),chart,
      h('p',{className:'demo-note'},`KV head ${witness.kvHead+1}. Strongest ${displayed.length} keys shown; omitted mass ${percent(omitted)}. Full distribution is not renormalized for display.`),
      h('div',{className:'site-scroll'},h('table',{},h('thead',{},h('tr',{},h('th',{},'Key position'),h('th',{},'Attention'))),h('tbody',{},...ranked.slice(0,24).map(item=>h('tr',{},h('td',{},h('button',{type:'button',className:'btn btn-small',on:{click:()=>selection.select({position:item.position})}},String(item.position))),h('td',{},percent(item.probability))))))));
  });
}
