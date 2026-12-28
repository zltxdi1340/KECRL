const $=s=>document.querySelector(s), app=$('#app');
const tabs={logic:'三种量怎么算',mars:'Mars · 水域',crafter:'Crafter · 木镐',alf:'ALFWorld · 放置',wood:'Mars · 取矿',advice:'Mars · 记录转交'};
const dir={right:'右',up:'上',down:'下',left:'左'}, names={practice:'练习',check:'复验',walk:'移动',probe:'探查',reuse:'调用',care:'照料',contact:'接触',propulsion:'划水',grass:'草地',sand:'沙地',water:'水域',tree:'树木',stone:'石料',coal:'煤',iron:'铁',diamond:'钻石'};
const mat=k=>names[k]||k;
const plain=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const rect=(x,y,w,h,c,r=5,extra='')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'" '+extra+'/>';
const circ=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>';
const textAt=(x,y,t,sz=16,c='#eef8ff',align='middle',w=600)=>'<text font-size="'+sz+'" x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+align+'" font-weight="'+w+'">'+plain(t)+'</text>';
const path=(d,c,stroke='none',width=2)=>'<path d="'+d+'" fill="'+c+'" stroke="'+stroke+'" stroke-width="'+width+'" stroke-linejoin="round" stroke-linecap="round"/>';
const group=(x,y,s,content)=>'<g transform="translate('+x+' '+y+') scale('+s+')">'+content+'</g>';
const svg=(w,h,g,label)=>'<svg role="img" aria-label="'+plain(label)+'" viewBox="0 0 '+w+' '+h+'">'+g+'</svg>';
const bot=(x,y,scale=1)=>group(x,y,scale,rect(-12,5,24,11,'#f0ac53',5)+rect(-15,-12,30,22,'#fffaf0',8)+rect(-11,-7,22,12,'#14344a',5)+circ(-5,-1,2,'#6cf8d3')+circ(5,-1,2,'#6cf8d3')+path('M0 -11V-17','none','#fff',2)+circ(0,-18,3,'#ffbf59'));
const btn=(t,what,v='',active=false,extra='')=>'<button type="button" data-do="'+what+'" data-v="'+v+'" '+(active?'aria-pressed="true" class="on" ':'')+extra+'>'+t+'</button>';
const header=(id,t,s)=>'<div class="top"><div><div class="kicker">'+id+'</div><h1>'+t+'</h1></div><span class="stamp">'+s+'</span></div>';
const note=(a,b)=>'<div class="note"><h3>'+a+'</h3><p>'+b+'</p></div>';
const box=(body,t='rule')=>'<div class="'+t+'">'+body+'</div>';
const tag=(t,w=false)=>'<span class="tag '+(w?'warn':'')+'">'+t+'</span>';
const row=(a,b,cl='between')=>'<div class="'+cl+'">'+a+b+'</div>';
const more=(title,body)=>'<details><summary>'+title+'</summary>'+body+'</details>';
const scene=(title,meta,pic,legend)=>'<div class="scene">'+row('<h3>'+title+'</h3>',tag(meta))+pic+'<div class="caption">'+legend+'</div></div>';
const topCard=(a,b)=>row('<h2>'+a+'</h2>',tag(b));
const pair=(a,b)=>'<div class="board"><div class="panel">'+a+'</div><div class="card">'+b+'</div></div>';
const timeline=(a)=>'<div class="inset">'+a+'</div>';
const clip=(x,m)=>Math.max(0,Math.min(m,x));
const num=(n,d=4)=>Number(n).toLocaleString('en-US',{useGrouping:false,minimumFractionDigits:d,maximumFractionDigits:d}).replace('-','−');
const findStep=n=>db.mars.findIndex(r=>r.start===n);
let page='mars', i=findStep(155), max=0, timer=null, after=false, arm='Full', trial=0, historyArm='full', root=2, donor=0, graphOpen=false;
function controls(end,label){
 max=end;
 return '<div class="controls">'+btn('◀','prev','',false,'aria-label="上一项" '+(i===0?'disabled':''))+btn(timer?'Ⅱ 暂停':i===max?'↻ 重播':'▶ 播放','play','',false,'class="primary"')+btn('▶','next','',false,'aria-label="下一项" '+(i===max?'disabled':''))+'<input type="range" min="0" max="'+max+'" value="'+i+'" aria-label="跳到指定事件" id="progress"><span class="small">'+label+'</span></div>';
}
const chips=(arr,key='jump',value=i)=>'<div class="choices chips">'+arr.map(([v,t])=>btn(t,key,v,v===value)).join('')+'</div>';
const bar=(label,score,width,chosen=false,format=null)=>'<div class="entry '+(chosen?'chosen':score<0?'negative':'')+'"><span>'+(chosen?'● ':'')+label+'</span><div class="track"><i style="width:'+Math.min(100,100*Math.abs(score)/width)+'%"></i></div><span class="num">'+(format||num(score))+'</span></div>';
const wood=rect(-19,-10,36,23,'#bc7843',7)+rect(-20,-14,37,22,'#df9750',7)+circ(14,-3,11,'#ffd38c')+circ(14,-3,7,'#ae663c')+circ(14,-3,5,'#efb468')+path('M-15 -8h15 M-17 0h10','none','#864c32',2);
const stone=path('M-21 5L-13 -10 4 -16 17 -9 22 7 7 15 -12 14Z','#a8bfcb')+path('M-21 5L-4 4 4 -16 17 -9 22 7 7 15 -12 14Z','#7191a3')+path('M-4 4L7 15 22 7 14 4Z','#557485');
const pick=path('M-12 17L12 -11','none','#bd7440',8)+path('M-11 15L10 -10','none','#f5b972',4)+path('M-11 -20Q15 -20 21 10L6 -5 -1 -11Z','#eee1ba','#e9ab58',3);
const workbench=rect(-21,-5,8,24,'#b4703e',1)+rect(13,-5,8,24,'#b4703e',1)+rect(-22,5,44,5,'#d4894c',1)+rect(-26,-12,52,11,'#edad68',2)+path('M-26 -12L-15 -20H18L26 -12Z','#ffd59b')+path('M-11 -19L-18 -12 M5 -19L4 -12 M15 -19L18 -12','none','#be8146');
const tree=rect(-4,3,8,15,'#815134',2)+circ(-6,0,10,'#14564a')+circ(6,-1,11,'#0f574c')+circ(-1,-9,11,'#27775c')+circ(-4,-11,7,'#54ad77');
const furnace=rect(-20,-16,40,34,'#99aebe')+rect(-15,-10,30,15,'#34496b')+rect(-13,9,26,4,'#653c39')+path('M-6 5Q-12 -2 -2 -7L1 -2 6 -6Q12 -1 6 5Z','#ffb854');
const icons={wood,stone,pick,workbench,tree,furnace,grass:path('M-12 9L-18 -8 -7 0 -3 -16 4 -1 15 -9 9 10Z','#60bd86')};
function drawMap(r){
 const o=after?r.after:r.before, tile=new Map(o.tiles.map(([x,y,z])=>[[x,y].join(),z])), [ax,ay]=o.pos, [px,py]=r.before.pos;
 const d=r.d, target=d.dst?d.dst.slice(-2):null, side=48, cx=x=>294+(x-px)*side,cy=y=>166+(y-py)*side;
 let g='';
 for(let y=py-3;y<=py+3;y++)for(let x=px-5;x<=px+5;x++){
  const z=tile.get([x,y].join()), seen=Math.abs(ax-x)+Math.abs(ay-y)<=1, marked=target&&target[0]===x&&target[1]===y;
  const fill=({grass:'#478b77',water:'#287fa7',sand:'#d3ad6c',tree:'#518b6d',occupied:'#716780'})[z]||'#18364b';
  let inner=rect(-23,-23,46,46,fill,6);
  if(!z)inner+=circ(0,0,1.6,'#335267');
  if(z==='water')inner+=path('M-15 -5q5 6 10 0t10 0t10 0M-10 5q5 6 10 0t10 0','none','#82d6f7',2.2);
  if(z==='grass')inner+=path('M-9 -4l3 5 3 -7M6 7l2 3 2 -5','none','#74bf99');
  if(z==='sand')inner+=circ(-7,4,2,'#916c3d')+circ(8,-5,2.5,'#ebce8a')+circ(2,3,2,'#966838');
  if(z==='tree')inner+=tree;
  if(z==='occupied')inner+=textAt(0,6,'占',14);
  if(!seen&&z)inner+=rect(-23,-23,46,46,'#0b223d72',6);
  if(seen||marked)inner+=rect(-22,-22,44,44,'none',6,'stroke="'+(marked?'#ffcf73':'#94e6d6')+'" stroke-width="'+(marked?3.8:1.4)+'"');
  g+=group(cx(x),cy(y),1,inner);
 }
 if(after&&(ax!==px||ay!==py))g+=circ(cx(px),cy(py),9,'#ffc166')+circ(cx(px),cy(py),5,'#14344a');
 if(target&&(!after||ax!==target[0]||ay!==target[1])){
  const x=cx(target[0]),y=cy(target[1]);
  g+=rect(x-20,y-11,40,22,'#ffe1a1',5)+textAt(x,y+5,after?'目标':dir[d.direction]+' '+(d.tile==='water'?'水':''),14,'#452f0e');
 }
 g+=bot(cx(ax),cy(ay),1);
 g+=rect(31,9,166,31,'#0c2239',6)+textAt(43,30,'坐标 '+ax+', '+ay+'　生命 '+o.hp,15,'#dbecf2','start');
 g+=rect(383,9,176,31,'#0c2239',6)+textAt(471,30,(after?'执行后':'决策前')+'　朝'+dir[o.facing],15);
 return svg(588,335,g,'局部记忆地图。当前位置 '+o.pos+'，朝'+dir[o.facing]+'。'+(target?'目标 '+target:'执行生存照料'));
}
const milestonelist=[[138,'接触失败'],[155,'① 练习'],[159,'② 首次成功'],[161,'③ 复验'],[164,'④ 登记'],[167,'⑤ 调用'],[172,'⑥ 改走路'],[177,'⑦ 直接探查']];
function mars(){
 let r=db.mars[i], d=r.d, k=d.kind, picked=d.score, result=r.result, n=r.start, a=r.actual.map(x=>({paddle_b:'划 B',paddle_a:'划 A',do:'直接交互',place_stone:'放石',place_table:'放工作台'})[x]||'移向'+dir[x.slice(5)]).join(' → ');
 let status=n<159?'未合格':n===159?'候选冻结':n===161?'复验 1 / 2':'可调用';
 let beforeStatus=n<=159?'尚无划水 Module':n===161?'A → B 已冻结，等待复验':n===164?'已通过一个新地点':'A → B 已登记，可调用';
 const why={
  155:'划水有机会打开多处水域。计入尝试和复验成本后，向左练习得分 0.1015，高于向右走的 0.0700。',
  157:'B → B 失败后只剩三个程序。预期成功机会下降，预计尝试成本也下降。重新比较后仍选练习。',
  159:'第三个组合 A → B 使智能体进入目标水格。先冻结这段程序，等另两个地点也成功才能登记。',
  161:'换到下方水格，重新执行同一程序。复验有固定优先分 2，同分时随机择一。',
  164:'在左侧另一个地点通过第二次复验。到第 166 步结束时，这个程序才进入可调用的技能库。',
  167:'用同一个程序，向下与向右都得 0.1067，本次随机选了向下。向左只有 0.0498。此前的练习费已经发生，不再扣一次。',
  172:'划水仍然可用。向左划水只得 0.0574，向右和向下走都是 0.3000，这次选了向右走。',
  173:'位置与相邻机会改变，划水又回到候选首位。中间没有重新训练。',
  177:'向下直接探查沙地得 0.3200，向上调用划水得 0。掌握一项能力后仍可以把交互留给别的问题。'
 }[n]||({care:'公共照料规则先处理当前生存需要，这一轮不进行一般候选排序。',practice:'接触族尝试先改变目标再进入水格。没有进入目标，继续寻找可行程序。',walk:'普通移动也参与竞争。走到新位置后，重新读入相邻格与当前状态。'})[k];
 let feedback=k==='practice'?(result.success?'进入目标水格，先保留候选':'未进入水格，记录失败'):k==='check'?(result.registered?'复验 2 / 2，通过并登记':'复验 1 / 2，通过'):k==='reuse'?'成功进入水格，保留原程序':k==='probe'?'取得本次交互后的库存与位置观察':k==='care'?'执行照料，消耗实际步数':'位置更新为 ('+r.after.pos.join(', ')+')';
 let title=mat(k)+(d.direction?' · 向'+dir[d.direction]:'')+(d.family?' · '+mat(d.family):'');
 let menu=r.menu.slice().sort((a,b)=>b[3]-a[3]);
 let list=menu.map(([kind,direction,family,score])=>bar(mat(kind)+' '+dir[direction]+(family?' '+mat(family):''),score,menu[0][3],kind===k&&direction===d.direction&&(d.family||null)===family)).join('');
 let exact='';
 if(k==='practice'){
  const info=.6*d.q*d.gain, access=.4*d.q*d.capacity, cost=.045*d.cost;
  exact='<b>本轮发展分 ≈ '+num(picked)+'</b><br>取证 +'+num(info)+'　通行 +'+num(access)+'<br>成本 −'+num(cost)+'　即时观察 +'+num(d.embedded);
  exact+=more('为什么这样算？','<p>取证与通行两项都已乘上试出程序的预计概率 '+num(d.q,3)+'。取证项另乘 0.6 × '+num(d.gain,4)+'，通行项乘 0.4 × '+num(d.capacity,4)+'。后者给新位置本身一些价值，智能体看不到远处的具体内容。</p><p>每步折算 0.045 分。考虑提前成功与后续复验，预计消耗 '+num(d.cost,2)+' 步。计划最多试 '+d.depth+' 个程序，本轮只试一个，之后重算。分项独立四舍五入。</p>');
 }
 if(k==='reuse'){
  const v=d.values.find(x=>x.direction===d.direction);
  exact='本处需求 '+num(v.need,3)+'，含转向共 '+d.actions.length+' 步。调用分 = 0.32 × '+num(v.need,3)+' ÷ '+d.actions.length+' = <b>'+num(d.score)+'</b>。';
 }
 if(k==='probe')exact='可观察字段的支持度 '+num(d.observable,2)+'，转向项 '+num(d.turn,2)+'。探查分 = 0.32 × 两项之和 ÷ '+d.actions.length+' = '+num(d.score)+'。';
 let stage=scene('第 '+n+(r.end===n?'':'–'+r.end)+' 步　'+title,'第 1 生 · 流 0',drawMap(r),'<span>亮框为当前视野　暗色为记忆　点阵为未知</span><span>金框为目标</span>');
 stage+=controls(db.mars.length-1,'决策 '+(i+1)+' / '+db.mars.length);
 stage+=timeline(row('<b>地图时点</b>',chips([[0,'执行前'],[1,'执行后']],'phase',+after))+box('<b>'+a+'</b>　'+feedback+'。','res'));
 let card=topCard('决策器在比较什么',k==='care'?'照料优先':menu.length+' 个候选')+'<p class="small sp">出发前　'+beforeStatus+'</p>';
 card+=box(why)+ (menu.length?'<div class="menu">'+list+'</div><div class="small">● 实际选择　条长表示分数绝对值，负分与零分不参与选择。</div>':'');
 card+=(exact?box(exact,'formula'):'')+'<div class="between split"><span class="small">执行后　推进技能</span>'+tag(status,n<159)+'</div>';
 return header('§ 5.3　 /　 MARS　 ·　 v30','学会划水之后，每次都该下水吗？','冻结比较中的一条轨迹 · 扩展动作')+
 chips(milestonelist.map(([n,t])=>[findStep(n),t]))+pair(stage,card)+
 '<div class="flow"><div><b>知识库 · 有哪些问题</b>依据已见材料、局部位置和响应记录，估计哪里值得再看。</div><div class="focus"><b>决策器 · 现在做什么</b>先看生存与预算，再比较可行动作。只执行一项，就地重算。 <a href="#logic" style="color:#a1f3dc">拆开算一遍 ↗</a></div><div><b>技能库 · 有哪些做法</b>模板生成待试实例，策略执行。候选通过复验后才能作为 Module 调用。</div></div>'+
 note('独立测试怎么判','48 条配对流，15 种策略。预测误差曲线面积越小越好。修订控制器为 0.068546，原控制器为 0.074806。固定新版探查器后，改练习评分的改善量为 −0.001453，区间 [−0.005207, 0.002435]。这条轨迹解释如何选，不能证明新练习评分带来了平均优势。')+
 more('核对本轮原始指令与资格记录','<code>'+plain(r.actual.join(' → '))+'</code><p>第 '+n+' 步开始，实际消耗 '+r.actual.length+' 步。'+(result.registered?'本次登记 <code>'+plain(result.registered)+'</code>。':'本次没有新登记。')+'取自在线日志第 1 生的第 137–177 步。地图只使用截至对应时刻的相邻格观测。A、B 是预定义的两种划水原语，搜索的是它们的组合。</p>');
}


function logic(){
 max=0;
 const slider=(id,label,val,to,step=1)=>'<label for="'+id+'">'+label+' <output id="'+id+'-label"></output></label><input id="'+id+'" type="range" min="0" max="'+to+'" value="'+val+'" step="'+step+'">';
 return header('§ 3　 /　 DECISION DESK','还想知道什么？值得练吗？此刻要用吗？','交互算例 · 滑块不改原始实验')+
 '<div class="card">'+row('<h2>决策器每轮只选一项行动</h2>',row(btn(graphOpen?'收起框架图':'看决策框架图','graph','',graphOpen),btn('恢复示例','reset')))+
 '<p class="status">先处理必要照料，再用当前位置、剩余预算、知识库与技能库生成可行候选。可行的资格检查有固定优先分 2。其余候选中选正分最高的一项，同分随机，无正分则等待。执行后，环境反馈更新可观察证据，程序表现另记入技能库。</p>'+(graphOpen?'<div class="diagram">'+$('#architecture').innerHTML+'</div>':'')+'</div>'+
 '<div class="trio sp" id="lab"><section class="card"><div class="kicker">01　 /　预测还有多少变化空间</div><h2>认知需求　E</h2><p class="sp">例如，对某种材料操作后，背包里的木材会增加吗？假设每两次观测一正一负，拖动已观察次数。</p>'+
 slider('seen','观测次数 n',0,30,2)+'<div id="need"></div><p>概率同为 0.5。样本越多，下一条证据越难改变当前判断。这项量描述一个结果字段。</p><div class="formula">p = (1 + h) / (2 + n)<br>E = 36p(1−p) / (n+3)²</div></section>'+
 '<section class="card"><div class="kicker">02　 /　还没有合格的程序</div><h2>发展价值　V<sub>p</sub></h2><p class="sp">采用第 155 步的候选，考虑学会后可以到达的多处位置。拖动预算，看看能负担几次尝试和两次复验。</p>'+
 slider('budget','假设还剩多少步',24,30)+'<div id="vp"></div><p>预期取证机会 G = 0.695，额外通行机会 A = 2.333。保留当时估计，当前程序不附带即时探查。一次只试一个。</p><div class="formula">max<sub>d</sub> [q(d) × (0.6G + 0.4A)<br> − 0.045 × C(d)] + I</div></section>'+
 '<section class="card"><div class="kicker">03　 /　已经有合格的程序</div><h2>使用价值　V<sub>u</sub></h2><p class="sp">第 167 步向下划水。只看眼前这处，固定两个未知邻格和三步动作，改变已见位置的剩余需求。</p>'+
 slider('local','眼前已见需求 b',1,1,.01)+'<div id="vu"></div><p>仍有未知格时，历史估计提供 0.311 的需求下限。此前练习费已发生。若没有未知格且已见需求为零，调用分也归零。</p><div class="formula">0.32 × max(b, 1[有未知格] × f)<br>÷ 本次动作长度</div></section></div>'+
 note('三个量如何连接','第一栏会影响后两栏所估计的机会。后两栏回答不同状态下的选择题，同一技能的练习分与调用分不相加。三栏分别固定不同条件，滑块彼此独立。<a href="#mars">回看第 155 步的真实排名 ↗</a>')+
 '<div class="two sp"><div class="card"><h3>那直接与材料交互怎么算？</h3><p class="status">v30 另算探查分 0.32 × (D + T) / 动作长度。D 根据未满库存、以往命中和观察次数，估计还看得到多少变化。T 计入转向能获得的移动观察。第 177 步向下探查得 0.32，直接胜过了划水。</p></div><div class="card"><h3>最后如何知道真的学到了？</h3><p class="status">独立地图上比较预测与真实结果的平方误差，再看五个检查时点的误差曲线。E、发展分和调用分都是事前估计。对环境的理解有没有改善，交给这套外部测试判断。</p></div></div>'+
 more('从 SPT 到 Module，谁负责什么','<p><b>SPT</b> 定义一族解法，例如两步推进。<b>SPI</b> 规定在水格练习的目标、允许程序与成功条件。<b>Policy</b> 实际执行 A → B。<b>Module</b> 是独立复验合格后冻结登记的实现。决策器在这些状态之上分配交互机会。</p><p>练习示例中剩余 4 个程序，估计可行概率 0.5。计划深度 d 必须满足 3d + 6 ≤ 剩余预算。q(d) = 0.5d/4，C(d) = 3∑<sub>j=0…d−1</sub>(1−0.5j/4) + 6q(d)。G 聚合多处可能新增的观察，A 按未知邻格数量折算。它们使用局部记忆，不读取河对岸的真值。</p>');
}
function lab(){
 const n=+$('#seen').value, budget=+$('#budget').value,b=+$('#local').value;
 for(const k of ['seen','budget','local'])$('#'+k+'-label').textContent=$('#'+k).value;
 const reading=(x,t,val)=>'<div class="big teal">'+x+'</div><div class="track sp"><i style="width:'+clip(val*100,100)+'%;background:#098474"></i></div><p class="metric">'+t+'</p>';
 $('#need').innerHTML=reading(num(9/(n+3)**2),'其中正结果 '+(n/2)+' 次，p = 0.50。',9/(n+3)**2);
 const d=db.mars[findStep(155)].d;
 let best=-Infinity,depth=0;
 for(let k=1;k<=4&&3*k+6<=budget;k++){
  const q=d.q*k/4, c=3*(k-d.q*k*(k-1)/8)+6*q, value=q*(.6*d.gain+.4*d.capacity)-.045*c;
  if(value>best){best=value;depth=k;}
 }
 $('#vp').innerHTML=depth?reading(num(best),'可行计划中得分最高的深度为 '+depth+'。'+(best>.07?'超过当时向右走的 0.0700。':'未超过当时向右走的 0.0700。'),best/.11):reading('不可选','至少需留出 9 步，含 6 步复验。',0);
 let v=db.mars[findStep(167)].d.values.find(x=>x.direction==='down');
 $('#vu').innerHTML=reading(num(.32*Math.max(v.frontier,b)/3),'只重算向下调用，需求取 '+num(Math.max(v.frontier,b),3)+'。',Math.max(v.frontier,b));
}
function crafter(){
 let r=db.crafter[i], b=r.before, a=r.after, good=!!a[2], label=['一份木材也能造吗','拿走全部木材','附近没有工作台'][i];
 let g=rect(20,24,540,221,'#17364b',17)+textAt(45,58,'操作前',17,'#bcd7e5','start')+textAt(529,58,'操作后',17,'#bcd7e5','end');
 function supplies(x,state){
  return [wood,stone,pick].map((icon,j)=>group(x,96+j*55,.79,icon)+textAt(x+28,102+j*55,['木材','石料','木镐'][j]+' × '+state[j],17,state[j]?'#f8f9f4':'#a4b6bf','start')).join('');
 }
 g+=supplies(64,b)+supplies(414,a)+group(284,122,2.1,workbench);
 if(!b[3]) g+=path('M226 71L339 168','none','#ff9c7c',8);
 g+=textAt(284,189,b[3]?'工作台在附近':'附近无工作台',16)+textAt(284,221,good?'✓ 木镐增加':'× 木镐未增加',18,good?'#7defcf':'#ffc075');
 g+=path('M173 125H209L201 117M209 125L201 133 M351 125H387L379 117M387 125L379 133','none','#7defcf',3);
 const desc=['旧规则要求至少两份木材。这次只有一份，工作台就在附近，木材由 1 变成 0，木镐由 0 变成 1。这个结果已经推翻“两份必需”。','工作台仍在，石料不变。验证器在去掉木材的窗口内未能启动制造。结合启动时有木材的时序检查，支持把木材作为启动条件。','保留一份木材，单独改变附近是否有工作台。当前记录里没有产出木镐。单独验证这一条件，可以把工具条件和材料数量区分开。'][i];
 let plot=scene('木镐制造　/　'+label,'独立确认',svg(580,265,g,label),'<span>同一执行接口 · 同一份石料</span><span>'+r.attempt+'　'+r.steps+' 步</span>');
 let left=plot+controls(2,'样例 '+(i+1)+' / 3')+timeline(chips([[0,'木材 1 · 有台'],[1,'木材 0 · 有台'],[2,'木材 1 · 无台']])+'<p class="small">三次单独的确认请求，可任意切换。每张图展示相关请求中两份相符记录的共同状态变化。</p>');
 let right=topCard('知识库如何改错','固定执行器')+box(desc)+
 '<h3 class="split">规划器还能坚持原条件吗？</h3><div class="res">原假设　木材 ≥ 2 才能制作木镐<br>反例　只有一份也成功了</div><p class="status">先撤回过强的阈值，再独立检查替代条件。完整确认流程支持在这个环境中把木材门槛改成 1。没有训练新动作。</p>'+
 '<h3 class="split">30 条配对流 · 90 个配方槽</h3>'+bar('经验更新',60,90,false,'60 / 90')+bar('机制验证',90,90,true,'90 / 90');
 return header('§ 5.1　 /　 CRAFTER　 ·　 v2','只有一份木材，为什么也能做出木镐？','正式确认样例 · 根 2026120301')+
 pair(left,right)+note('这一例证明什么','一条有效反例就能否定过强的必要条件。替代机制还要单独验证。30 条流里，机制验证纠正了 30 处错误，经验更新为 0 处。各根差值相同，按预注册规则仅报告点估计。')+
 more('查看这一条的原始判定','<code>'+plain(JSON.stringify(r.predicate))+'　→　'+r.outcome+'</code><p>图中给出干预窗口的前后状态。“未增加”只描述当前窗口。完整验证还包括对照与时间角色检查。</p>');
}


const places={toilet:'马桶',countertop:'台面',toiletpaperhanger:'卷纸架',bathtubbasin:'浴缸',towelholder:'毛巾架',handtowelholder:'手巾架',garbagecan:'垃圾桶',cabinet:'柜子',drawer:'抽屉',shelf:'架子',cart:'推车',sinkbasin:'洗手池',sidetable:'边桌'};
const loc=s=>places[s.split(' ')[0]]+' '+s.split(' ')[1];
const objs={soapbottle:'洗手液瓶',spraybottle:'喷瓶',toiletpaper:'卷纸',dishsponge:'海绵'};
const locIcon={
 countertop:rect(-30,-7,60,12,'#d1e4df',3)+rect(-25,5,50,22,'#759caa',2)+rect(-25,5,24,22,'#9bb7bf',2)+circ(4,16,2,'#fff')+circ(-6,16,2,'#fff'),
 toilet:rect(-22,-24,17,26,'#d9edfa',4)+rect(-24,-26,21,5,'#a2c6d5',3)+path('M-17 0H23Q20 13 9 16L10 25H-14L-12 13Z','#e4f0f6')+rect(-22,-5,47,9,'#9dc5d7',4),
 toiletpaperhanger:path('M-23 -14H18V0','none','#9dbcd0',4)+rect(-14,-11,35,25,'#faf5ed')+rect(-13,0,27,23,'#e4e6dd',1)+circ(17,2,12,'#f5efe7')+circ(17,2,6,'#6f8d9e'),
 garbagecan:rect(-17,-13,34,39,'#79a1b2')+rect(-21,-19,42,7,'#bdd4dc')+rect(-8,-23,16,4,'#bdd4dc')+path('M-7 -3V16 M5 -3V16','none','#324e65',3),
 bathtubbasin:path('M-31 -6H31L24 18H-23Z','#cbe2ec')+rect(-34,-10,68,8,'#85abba')+path('M-26 -8V-19H-15V-15','none','#98b4c2',5)+rect(-23,16,7,7,'#93c5d6')+rect(15,16,7,7,'#93c5d6'),
 cart:rect(-23,-10,45,25,'#85aba9')+path('M-22 10L-28 -19H-37','none','#eef3fb',3)+circ(-13,20,6,'#92abb7')+circ(12,20,6,'#92abb7')
};
function objectIcon(k){
 if(k==='dishsponge')return rect(-14,-9,28,18,'#ffb656')+rect(-14,4,28,6,'#34b08c',2)+circ(6,-4,2,'#db8c3c');
 if(k==='toiletpaper')return rect(-14,-14,28,28,'#fffbed',7)+circ(7,-1,7,'#aaa899')+circ(7,-1,4,'#496074');
 return rect(-10,-7,21,22,'#ffba57')+rect(-5,-13,11,6,'#ed9862',2)+rect(-4,-17,16,4,'#ffead1',2)+rect(-7,0,14,7,'#fff1d4',2)+(k==='spraybottle'?path('M7 -14L12 -8','none','#fff',3):'');
}
function alf(){
 const t=db.alf[trial], run=t.arms[arm], commands=run.commands, total=commands.length;
 const src=commands.find(x=>x.startsWith('take ')), obj=src.split(' ')[1], item=objs[obj], from=src.split(' from ')[1], to=trial<4?'countertop 1':'toilet 1', held=commands.indexOf(src)+1;
 const subset=commands.slice(0,i), now=subset.at(-1), pos=subset.filter(x=>x.startsWith('go to ')).at(-1)?.slice(6), done=run.ok&&i===total;
 const o=i<held?0:done?2:1, at=pos===from?0:pos===to?2:1, knowledge=trial>=4||['Full','K-only'].includes(arm),skill=['Full','S-only'].includes(arm);
 const floor=t.id, label=done?'放置成功':i===total?'60 步超时':!i?'开始':o===1?'已拿到物品':'搜索中';
 const place=(k,idx)=>group([100,300,500][idx],162,1.35,locIcon[k.split(' ')[0]]||workbench);
 let g=path('M96 208H506','none','#43677c',3);
 const stations=[from,'carry',to];
 for(let j=0;j<3;j++){
  const x=100+200*j;
  g+=rect(x-83,35,166,204,j===at&&pos?'#20495b':'#19384d',12,j===o?'stroke="#f8c170" stroke-width="2"':'')+
   textAt(x,62,['初始位置','手持','目标位置'][j],15,'#aac9d7')+textAt(x,225,j===1?(o===1?item:'空手'):loc(stations[j]),19);
  if(j!==1)g+=place(stations[j],j);
  else g+=path('M267 151l12 30q21 20 44 0l12 -30 M282 156l9 12 M318 156l-9 12','none','#8cadbb',7);
  if(o===j)g+=group(x,107,1.6,objectIcon(obj));
 }
 g+=bot(100+at*200,260,1)+textAt(300,304,pos?'所在位置　'+loc(pos):'尚未发出移动指令',17,'#8ce7cf');
 const title=item+' → '+loc(to);
 const stage=scene(title,'楼层 '+floor+' · '+arm,svg(600,320,g,'物品位置示意。'+label),'<span>金框为物品位置 · 三栏表示物品转移</span><strong>'+label+'</strong>');
 let left=stage+controls(total,'指令 '+i+' / '+total)+timeline(chips([[0,'起点'],[held,'拿到物品'],[Math.min(held+1,total),'下一步'],[total,'看结局']])+box(plain(now||'准备执行　'+title),'formula'));
 const buttons=Object.keys({Static:0,'K-only':1,'S-only':2,Full:3}).map(a=>btn(a,'arm',a,a===arm)).join('');
 let card=topCard('把两道条件分开看','同一条流')+'<div class="choices sp">'+buttons+'</div><p class="small">K 开启规划条件纠错，S 更新共享技能先验。在结局切换组别可直接比较成败，途中切换则对齐指令序号。</p>'+
 box('<b>规划条件　'+(knowledge?'允许放置':'阻止放置')+'</b><br>'+(trial>=4?'马桶分支不涉及错误的台面开启条件。':knowledge?'纠错后，规划器允许直接放到台面。':'旧条件要求先打开台面，挡住了最终放置。'),knowledge?'rule':'res')+
 box('<b>技能资格　'+(skill?'该流已登记':'该流未登记')+'</b><br>'+(skill?'来源任务更新了共享先验，新放置实例通过独立资格检查。':'本例没有更新先验，新实例未通过登记。其他流中仍有部分实例能通过。'),skill?'rule':'res')+
 '<div class="split"><h3>40 条流的终局成功率</h3><p class="small">每组 40 × 8 = 320 局，含所有超时。</p>'+
 ['Static','K-only','S-only','Full'].map((a,j)=>{let n=[28,56,156,312][j];return bar(a+' · '+n+' 局',n,320,arm===a,num(100*n/320,2)+'%')}).join('')+'</div>';
 const scenes=db.alf.map((s,j)=>[j,'#'+(j+1)+'  '+objs[s.arms.Full.commands.find(x=>x.startsWith('take ')).split(' ')[1]]]);
 return header('§ 5.2　 /　 ALFWORLD　 ·　 v6','找到物品，为什么还会放不上去？','正式评分样例 · 流 2026122101')+
 chips(scenes,'trial',trial)+pair(left,card)+
 note('两道条件同时满足','更新先验后，放置登记从 7/40 条流增至 39/40。台面分支还需要消除错误规划条件。固定八个场景中，交互为 (97.50 − 17.50) − (48.75 − 8.75) = <b>40.00 个百分点</b>，区间 [33.52, 46.48]。原 v5 任务流交互为 0。')+
 more('关于轨迹与场景','<p>CounterTop 指台面，Toilet 指马桶，都是物品放置目标。场景为原文本指令的示意，三栏不表示房间布局。中间栏下的机器人在目标与起点以外也表示搜索中，位置文字给出实际去向。计分按整局任务是否完成。</p><ol>'+commands.map(s=>'<li><code>'+plain(s)+'</code></li>').join('')+'</ol>');
}


function extraction(){
 const labels=['无镐失败','分歧前','第一次分歧','放工作台','制木镐','第一次取石','再次取石'];
 const stage=['空手面对天然石料，操作后库存仍为零。它提供一个失败参照。','两条记录前 1,305 步的动作相同。两边都已有一份木材，都能对树使用原始动作。','左边调用合格的取木程序，木材从 1 到 2。右边直接操作树仍然可行，得分 0.0270，尝试放熔炉得 0.0538，所以先试熔炉。右边第 1,311 步也拿到了第二份木材。','两边都消耗两份木材放工作台。对齐的是事件，发生时刻相差 5 步。','两边都在资格检查期间制出木镐。到这里，两边都已经有可能取得石料。','右边第 1,390 步先取得石料，左边第 1,465 步取得。首次获取速度与跨生命复现是两个问题。','左边在下一生再次取得石料，右边的两次成功发生在同一生。前者满足跨生命重复的定义。这个观察本身不能证明无镐必定失败。'][i];
 function branch(r,j){
  const name=['全部技术可调用','只关闭取木调用'][j], icon={do:r.facing==='stone'?stone:tree,make_wood_pickaxe:pick,place_table:workbench,place_furnace:furnace,move_up:icons.grass}[r.action];
  const req={move_up:'向上移动',do:r.facing==='stone'?'与石料交互':'与树交互',make_wood_pickaxe:'制作木镐',place_table:'放置工作台',place_furnace:'尝试放熔炉'}[r.action];
  let g=rect(15,14,490,113,'#193b50',15)+bot(92,74,1.7)+path('M156 71H273L263 62M273 71L263 80','none','#8cdece',3)+group(389,69,1.9,icon);
  g+=textAt(214,49,req,18)+textAt(216,102,'分数 '+num(r.score),16,'#89e4d0');
  g+=textAt(34,158,'库存变化',16,'#b4cddb','start');
  for(let k=0;k<3;k++){
   let key=['wood','pick','stone'][k], before=r[key], after=r[key+'_after'], x=90+170*k;
   g+=rect(x-72,172,144,88,Number(before)!==Number(after)?'#245b5e':'#173649',12)+group(x-31,204,.85,icons[key])+textAt(x+25,210,['木材','木镐','石料'][k],17)+textAt(x,245,before+' → '+after,21,before===after?'#b8cedc':'#89f1c6');
  }
  return '<div class="panel">'+scene(name,'第 '+Number(r.step).toLocaleString('en-US')+' 步',svg(520,274,g,name+'，'+req),'<span>'+({probe:'直接探查',walk:'移动',tech_use:'调用技术',tech_check:'独立检查',tech_try:'尝试技术'})[r.source]+'　·　'+(i===0?'共同前缀':'分叉后第 '+(Number(r.life)+1)+' 生')+'</span><strong>'+r.action+'</strong>')+
  timeline(row('<b>持木镐取石成功的生命数</b>',tag(i<5?'0 / 2':i===6&&!j?'2 / 2':'1 / 2',i===6&&!!j)))+'</div>';
 }
 return header('§ 5.4　 /　 MARS　 ·　 v35–36','两边都能取木，为什么后续看到的证据不同？','开发诊断 · v36 配对流 3')+
 chips(labels.map((t,j)=>[j,t]))+ '<div class="two">'+db.wood[i].map(branch).join('')+'</div>'+
 '<div class="panel sp">'+controls(labels.length-1,'事件 '+(i+1)+' / '+labels.length)+timeline('<h3>'+labels[i]+'</h3><p class="status">'+stage+'</p><p class="small sp">回放选取关键事件，按事件而非时间对齐。前缀相同，相邻展示事件之间还可能发生其他操作。</p>')+'</div>'+
 '<div class="two sp"><div class="card"><h3>v36　另 32 条流的新增重复对照</h3>'+
 ['全部关闭','仅关闭取木','仅开放取木','全部开放','材料记忆'].map((s,j)=>bar(s,[7,8,25,30,47][j],47,j===3,String([7,8,25,30,47][j])+' 项')).join('')+'<p class="small sp">同一条流中同一矿物至多计一项。材料记忆优先重试曾经有产出的材料。</p></div>'+
 '<div class="card"><h3>v35　40 条流的预测比较</h3><p class="status">先记录无镐失败，再在两个不同生命中仅持同类镐成功。打开全部技术调用后，新增重复对照从 7 项增至 32 项。</p>'+box('保留工具条件的预测误差从 0.168 降至 0.155。图中的单条轨迹来自 v36，两批样本分开报告。')+'</div></div>';
}
const toolNames=['空手','木镐','石镐','铁镐'], policies={full:'全开',no_reuse:'全关',wood:'仅取木',other:'仅关闭取木',memory:'材料记忆'};
function qual(rec,k){
 let [tools,q]=rec[k], pass=q.includes('4'), index=pass?q.indexOf('4'):4;
 return {steps:8+16*index,pass,index,q,tools};
}
function transfer(r,j){
 const v=r[historyArm][j], old=qual(r,'mask'), changed=qual(r,v?'tool'+v[0]:'mask'), delta=old.steps-changed.steps;
 return {v,old,changed,delta,cl:!v?'empty':delta>0?'early':changed.pass&&!old.pass?'pass':'hint'};
}
function sequence(label,o){
 let detail=[...o.q].map((n,k)=>'<div class="'+(k===o.index&&o.pass?'ok':k>o.index?'off':'')+'">'+(8+16*k)+' 步<b>'+n+' / 4</b>'+toolNames[o.tools[k]]+'</div>').join('');
 return '<div class="split">'+row('<b>'+label+'</b>',tag(o.steps+' 步 · '+(o.pass?'合格':'未通过'),!o.pass))+'<div class="scores">'+detail+'</div></div>';
}
function advice(){
 max=0;
 let count=0, adv=0, gain=0, fast=0, late=0;
 const worlds=[...new Set(db.advice.map(r=>r.world))];
 const matrix=worlds.map((w,k)=>{
  let dots=db.advice.filter(r=>r.world===w).sort((a,b)=>['coal','iron','diamond'].indexOf(a.goal)-['coal','iron','diamond'].indexOf(b.goal)).map((r,index)=>{
   let line='<span>'+mat(r.goal)+(index%4+1)+'</span>';
   r[historyArm].forEach((v,j)=>{
    let a=transfer(r,j);
    count++;adv+=Number(!!v);gain+=a.delta;fast+=Number(a.delta>0);late+=Number(a.cl==='pass');
    let label='接收者 '+r.root+' · 供体 '+j+' · '+(v?toolNames[v[0]]:'无建议')+' · 节省 '+a.delta+' 步';
    line+='<button class="'+a.cl+(root===r.root&&j===donor?' selected':'')+'" data-do="cell" data-v="'+r.root+'-'+j+'" aria-label="'+label+'" title="'+label+'"></button>';
   });
   return line;
  }).join('');
  return '<div class="world"><h3>'+['默认','NPC','地形','地形 + NPC'][k]+'　<span class="small">12 × 12</span></h3><div class="dots">'+dots+'</div></div>';
 }).join('');
 const r=db.advice.find(x=>x.root===root), t=transfer(r,donor), v=t.v;
 const badge=(x)=>'<span class="stamp">'+x+'</span>';
 const how=v?'这条历史中，用'+toolNames[v[0]]+'面对'+mat(r.goal)+'，有效尝试 '+v[1]+' 次，全部成功。只传装备建议。':'这条历史对该目标没有满足条件的建议，接收者继续自己的搜索顺序。';
 const card=topCard('选一个格子看接收者','目标 · '+mat(r.goal))+
 '<div class="row sp">'+badge(r.world)+badge('接收者 '+r.root)+badge('供体 '+donor)+'</div>'+
 box(how)+sequence('不提供记录',t.old)+sequence('采用探索历史',t.changed)+sequence('专门探查后读记录',qual(r,'foK'))+
 '<p class="small sp">各格给出检查时的装备和通过的方向数。第一次四向全过即合格。72 步也可能代表始终未通过，灰色为合格后继续记下的检查。</p>'+
 box('<b>这组配对省 '+t.delta+' 步。</b> '+(t.cl==='pass'?'最后一轮才合格，所以步数不变。':'')+'受控学习者只接收建议，实验台负责提供装备与目标方位。','res')+
 '<div class="choices chips sp" style="margin-top:12px">'+btn('找提前合格','sample','early')+btn('找最后合格','sample','pass')+btn('找无建议','sample','empty')+'</div>';
 const panel='<div class="card">'+row('<h2>576 个同世界配对</h2>',tag('点击任一色块'))+
 '<div class="legend">'+[['empty','无建议'],['hint','有建议，未提前'],['early','提前合格'],['pass','最后才合格']].map(([c,x])=>'<span><i class="'+c+'"></i>'+x+'</span>').join('')+'</div>'+
 '<div class="matrix">'+matrix+'</div><p class="small sp">每行固定一位接收者，每列对应同世界的供体 0–11。行名中的编号是同矿物内的次序。48 位接收者各出现 12 次。</p></div>';
 const comparison=['mask','foK','poolK'].map((k,j)=>{
  let v=db.advice.map(r=>qual(r,k));
  return '<tr><td>'+['同一先验 · 屏蔽','同一先验 · 可读','联合训练 · 可读'][j]+'</td><td>'+num(v.reduce((s,x)=>s+x.steps,0)/v.length,2)+'</td><td>'+v.filter(o=>o.index===0).length+'/48</td><td>'+v.filter(o=>o.pass).length+'/48</td></tr>';
 }).join('');
 return header('§ 5.5–5.6　 /　 MARS　 ·　 v39–40','一条探索记录，能让谁更早学会？','受控诊断 + 事后配对')+
 chips(Object.entries(policies),'history',historyArm)+
 '<div class="board">'+panel+'<div class="card">'+card+'</div></div>'+
 note('平均节省 '+num(gain/count,2)+' 步','当前历史为「'+policies[historyArm]+'」。'+adv+' / '+count+' 个配对收到建议，收到建议时平均省 '+num(gain/adv,2)+' 步。共有 '+fast+' 个配对提前合格，另有 '+late+' 个到最后才通过。总节省 '+gain+' 步除以全部 '+count+' 个配对，未扣历史采集成本。')+
 '<div class="two sp"><div class="card"><h3>v39 · 如果两边都已专门探查</h3><table class="table"><thead><tr><th>初始化与读权限</th><th>平均步数</th><th>练习前</th><th>曾合格</th></tr></thead><tbody>'+comparison+'</tbody></table><p class="small sp">专门探查另耗 32 步。比较前两行，配对平均早 14.67 步。同预算下，普通联合训练的起点更好。</p></div>'+
 '<div class="card"><h3>v40 · 历史如何产生建议</h3><p class="status">同一工具与矿物至少两次成功、没有失败才提建议。多个工具合格时用预设顺序。无建议的配对也要计入分母。全开历史里，20 次提前合格全部针对煤。</p><p class="small sp">供体用原生动作。无建议和专门探查两行是固定对照。转交通过已记录的装备分支查表完成，没有重训接收者。</p></div></div>';
}


const renderers={mars,logic,crafter,alf,wood:extraction,advice};
function render(){
 const old=document.activeElement;
 const focus=old?.dataset?.do;
 const v=old?.dataset?.v, range=old?.id==='progress';
 app.innerHTML=renderers[page]();
 if(page==='logic')lab();
 if(focus||range){
  const next=range?$('#progress'):Array.from(app.querySelectorAll('[data-do]')).find(b=>b.dataset.do===focus&&b.dataset.v===v);
  if(next&&!next.disabled)next.focus({preventScroll:true});
 }
}
function stop(){
 if(timer!==null)clearInterval(timer);
 timer=null;
}
function go(n){
 stop();i=clip(n,max);render();
}
function play(){
 if(!max)return;
 if(timer){stop();render();return;}
 if(i===max)i=0;
 timer=setInterval(()=>{
  i=clip(i+1,max);
  if(i===max)stop();
  render();
 },({mars:2400,crafter:4000,wood:3400,alf:900})[page]);
 render();
}
function change(){
 stop();
 const k=location.hash.slice(1);
 page=Object.hasOwn(tabs,k)?k:'mars';
 i=page==='mars'?findStep(155):page==='wood'?2:0;
 after=false;
 if(page==='alf'){arm='Full';trial=0;}
 document.title='KECRL · '+tabs[page];
 $('.tabs').innerHTML=Object.entries(tabs).map(([key,title])=>'<a href="#'+key+'" '+(key===page?'class="active" aria-current="page"':'')+'>'+title+'</a>').join('');
 render(); window.scrollTo(0,0);
}
app.addEventListener('click',e=>{
 const b=e.target.closest('button[data-do]');if(!b)return;
 const {do:k,v}=b.dataset;
 if(k==='play'){play();return;}
 stop();
 if(k==='graph'){graphOpen=!graphOpen;const params=['seen','budget','local'].map(id=>$('#'+id).value);render();['seen','budget','local'].forEach((id,j)=>$('#'+id).value=params[j]);lab();return;}
 if(k==='jump')i=+v;
 if(k==='next'||k==='prev')i=clip(i+(k==='next'?1:-1),max);
 if(k==='phase')after=!!+v;
 if(k==='arm'){const wasEnd=i===max;arm=v;const last=db.alf[trial].arms[arm].commands.length;i=wasEnd?last:clip(i,last);}
 if(k==='trial'){trial=+v;i=0;}
 if(k==='history')historyArm=v;
 if(k==='cell')[root,donor]=v.split('-').map(Number);
 if(k==='sample'){
  const choices=db.advice.flatMap(r=>r[historyArm].map((x,j)=>[r,j])).filter(([r,j])=>transfer(r,j).cl===v);
  if(choices.length){
   let offset=choices.findIndex(([r,j])=>r.root===root&&j===donor);
   const [r,j]=choices[(offset+1)%choices.length];root=r.root;donor=j;
  }
 }
 render();
});
app.addEventListener('input',e=>{
 if(e.target.id==='progress'){
  stop();i=+e.target.value;
  // Keep the active slider under the pointer throughout a drag.
  let slider=e.target;
  const container=document.createElement('div');
  container.innerHTML=renderers[page]();
  const replace=container.querySelector('#progress');
  const curr=slider.closest('.controls');
  const fresh=replace.closest('.controls');
  const host=curr.parentElement, source=fresh.parentElement;
  const oldSections=Array.from(app.children), newSections=Array.from(container.children);
  const anchored=host.parentElement===app?host:host.parentElement;
  oldSections.forEach((s,n)=>{if(s!==anchored)s.replaceWith(newSections[n]);});
  if(anchored!==host)host.nextElementSibling.replaceWith(source.nextElementSibling);
  if(curr.previousElementSibling)curr.previousElementSibling.replaceWith(fresh.previousElementSibling);
  curr.nextElementSibling.replaceWith(fresh.nextElementSibling);
  Array.from(curr.children).forEach((el,n)=>{if(el!==slider)el.replaceWith(fresh.children[n].cloneNode(true));});
 }else if(page==='logic')lab();
});
window.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&timer){stop();render();return;}
 if(!max||e.metaKey||e.altKey||e.ctrlKey||e.target.tagName==='INPUT')return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();go(i+(e.key==='ArrowLeft'?-1:1));}
 if(e.key===' '&& !['BUTTON','SUMMARY','A'].includes(e.target.tagName)){e.preventDefault();play();}
});
window.addEventListener('hashchange',change);
document.addEventListener('visibilitychange',()=>{if(document.hidden&&timer){stop();render();}});
$('#pins').innerHTML=Object.entries(db.pins).map(([k,v])=>'<p class="sp"><code>'+plain(k)+'<br>'+v+'</code></p>').join('');
change();
