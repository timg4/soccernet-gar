// Offline execution of the real viewer with minimal DOM/host stubs, no browser/network.
const fs=require('node:fs');const vm=require('node:vm');const assert=require('node:assert/strict');
const path=require('node:path');const crypto=require('node:crypto');
const root=path.resolve(__dirname,'..');
const file='C:/Users/timgr/.codex/visualizations/2026/10/22/01a16311-71ff-7381-991e-dfe39bbb4d4b/d09-tracking-sichtung.html';
const html=fs.readFileSync(file,'utf8');
const data=JSON.parse(html.match(/<script type="application\/json" data-role="data">([\s\S]*?)<\/script>/)[1]);
const code=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).join('\n');new vm.Script(code);
assert(html.length<1e6 && !/<!doctype|<html[ >]/i.test(html));assert(!/\bfetch\s*\(|XMLHttpRequest|WebSocket/.test(code));
class Element {
  constructor(tag){this.tag=tag;this.children=[];this.attrs={};this.handlers={};this.textContent='';this.hidden=false;this.value='';this.disabled=false;this.clientWidth=736;}
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=[...nodes];}
  setAttribute(k,v){this.attrs[k]=String(v);}
  addEventListener(k,fn){this.handlers[k]=fn;}
  emit(k){assert(this.handlers[k],k);return this.handlers[k]({});}
}
const reports=[];
for(const width of [320,736,1024]){
  const elements={};for(const m of html.matchAll(/data-role="([^"]+)"/g))elements[m[1]]=new Element(m[1]);
  elements.data.textContent=JSON.stringify(data);elements.answers.hidden=true;elements['pitch-host'].clientWidth=width;
  const section=new Element('section');section.clientWidth=width;section.querySelector=sel=>{const m=sel.match(/^\[data-role="([^"]+)"\]$/);assert(m && elements[m[1]],sel);return elements[m[1]];};
  const doc={getElementById:id=>{assert.equal(id,'sngar-d09-inspection-20261109');return section;},createElement:tag=>new Element(tag),createElementNS:(ns,tag)=>new Element(tag)};
  const snapshots=[],messages=[],globalEvents={};const media={matches:false,addEventListener:(event,fn)=>{media.listener=fn;}};
  let nextTimer=0;const timers=new Map();const delays=[];
  const context={document:doc,window:{matchMedia:()=>media,openai:{setWidgetState:s=>{snapshots.push(JSON.parse(JSON.stringify(s)));return Promise.resolve();},sendFollowUpMessage:s=>{messages.push(s);return Promise.resolve();}},addEventListener:(name,fn)=>{globalEvents[name]=fn;}},ResizeObserver:class{constructor(fn){this.fn=fn;}observe(){}},setTimeout:(fn,delay)=>{delays.push(delay);timers.set(++nextTimer,fn);return nextTimer;},clearTimeout:id=>timers.delete(id),console};
  vm.runInNewContext(code,context);assert.equal(snapshots.length,0);assert.equal(elements.clip.value,data.clips[0].id);assert(elements.answers.hidden);assert.equal(elements.answers.children.length,0);
  let frameChecks=0,markChecks=0;
  for(const clip of data.clips){
    elements.clip.value=clip.id;elements.clip.emit('change');assert(elements.answers.hidden);
    const all=clip.source_rows.flatMap(row=>['homePlayers','awayPlayers','balls'].flatMap(k=>JSON.parse(row[k])||[])).filter(o=>Number.isFinite(o.x)&&Number.isFinite(o.y)&&o.x!==-200&&o.y!==-200);
    const minX=Math.min(-52.5,...all.map(o=>o.x))-3,maxX=Math.max(52.5,...all.map(o=>o.x))+3,maxY=Math.max(34,...all.map(o=>o.y))+3;
    const pad=width<440?20:28,scale=(width-2*pad)/(maxX-minX);
    for(let frame=0;frame<16;frame++){
      elements.frame.value=String(frame);elements.frame.emit('input');elements.frame.emit('change');
      assert(elements.clock.textContent.includes('Quelle '+clip.source_rows[frame].videoTimeMs+' ms'));assert(elements.clock.textContent.includes('Frame '+clip.source_rows[frame].frameNum));
      assert.equal(snapshots.at(-1).modelContent.frame,frame);assert.equal(snapshots.at(-1).modelContent.clip_id,clip.id);
      const raw=JSON.parse(elements.raw.textContent);assert.deepEqual(raw.balls,JSON.parse(clip.source_rows[frame].balls));
      const actual=elements.pitch.children.filter(c=>c.attrs['data-tooltip']);
      const objects=['homePlayers','awayPlayers','balls'].flatMap(k=>JSON.parse(clip.source_rows[frame][k])||[]).filter(o=>Number.isFinite(o.x)&&Number.isFinite(o.y)&&o.x!==-200&&o.y!==-200);
      const source=new Set(objects.map(o=>o.x+'|'+o.y));assert.equal(actual.length,source.size);
      const height=Number(elements.pitch.attrs.height);
      for(const g of actual){const hit=g.children.at(-1);const x=Number(hit.attrs.cx),y=Number(hit.attrs.cy);assert(x-8>=0 && x+8<=width && y-8>=0 && y+8<=height);const wx=minX+(x-pad)/scale,wy=maxY-(y-pad)/scale;assert(objects.some(o=>Math.abs(o.x-wx)<1e-10&&Math.abs(o.y-wy)<1e-10));markChecks++;}
      frameChecks++;
    }
  }
  elements.clip.value=data.clips[0].id;elements.clip.emit('change');elements.guess.value='Unklar';elements.guess.emit('change');elements.observation.value='Ballhöhe und Gegnerbewegung geprüft.';elements.observation.emit('input');elements.observation.emit('blur');
  elements.reveal.emit('click');assert(!elements.answers.hidden);assert(elements.answers.children[0].textContent.includes(data.clips[0].answer.truth));
  elements.clip.value=data.clips[1].id;elements.clip.emit('change');assert(elements.answers.hidden);elements.clip.value=data.clips[0].id;elements.clip.emit('change');assert(!elements.answers.hidden);assert.equal(elements.observation.value,'Ballhöhe und Gegnerbewegung geprüft.');
  elements.reveal.emit('click');assert(elements.answers.hidden);elements.next.emit('click');assert.equal(elements.frame.value,'1');elements.previous.emit('click');assert.equal(elements.frame.value,'0');
  timers.clear();delays.length=0;elements.play.emit('click');let pulses=0;while(timers.size){const [id,fn]=timers.entries().next().value;timers.delete(id);fn();assert(++pulses<=16);}assert.equal(elements.frame.value,'15');assert.equal(pulses,15);assert.equal(elements.play.textContent,'Abspielen');
  assert.deepEqual(delays,data.clips[0].source_rows.slice(1).map((r,i)=>r.videoTimeMs-data.clips[0].source_rows[i].videoTimeMs));
  media.matches=true;media.listener();assert(elements.play.disabled);
  const count=snapshots.length;const restored=snapshots.at(-1);globalEvents['openai:set_globals']({detail:{globals:{widgetState:restored}}});assert.equal(snapshots.length,count);assert.equal(elements.frame.value,'15');
  elements.discuss.emit('click');assert.equal(messages.length,1);assert(messages[0].prompt.includes(data.clips[0].id));assert(messages[0].prompt.includes('Ballhöhe und Gegnerbewegung geprüft.'));
  reports.push({width,frames_verified:frameChecks,coordinate_groups_verified:markChecks,labels_hidden_initially:true,native_timing_playback_once_verified:true,state_restore_verified:true,observations_persist_across_clips:true,source_overlap_groups_accessible:true,reduced_motion_honored:true});
}
const proof={passed:true,viewer_sha256:crypto.createHash('sha256').update(html).digest('hex'),validator_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex'),checks:reports,validation_scope:'Offline DOM/host simulation and geometry arithmetic at320/736/1024px. No browser screenshot or real host message delivery claimed.',network_calls:0};
fs.writeFileSync(path.join(root,'reports/GNN/DIAGNOSE_2026-11-09/inspection-runtime-check-20261109.json'),JSON.stringify(proof,null,2));console.log(JSON.stringify(proof,null,2));
