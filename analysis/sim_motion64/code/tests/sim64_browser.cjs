/* Local, offline acceptance tests of the exported exp64 HTML. No browser profile or network required. */
const fs=require("node:fs"),path=require("node:path"),{pathToFileURL}=require("node:url"),assert=require("node:assert/strict"), crypto=require("node:crypto");
let pw;
try {pw=require('playwright')} catch(e) {pw=require(path.join(process.env.USERPROFILE,'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'))}
const run=path.resolve(process.argv[2]),dir=path.join(run,'interactive'),file=path.join(dir,'index.html');
const executablePath=[process.env.PW_CHROME,'C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(s=>s&&fs.existsSync(s));
(async()=>{
 const browser=await pw.chromium.launch({headless:true,executablePath});
 let result={html_sha256:crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'),browser:browser.version(),offline:true,models:{},checks:[],network:[],errors:[]};
 try {
  const ctx=await browser.newContext({offline:true,viewport:{width:1440,height:930},deviceScaleFactor:1});
  const page=await ctx.newPage();
  const at=id=>page.locator('#'+id), state=async key=>Number(await at('plot').getAttribute('data-'+key));
  const screenshot=name=>page.screenshot({path:path.join(dir,name+'.png'),fullPage:false});
  page.on('pageerror',e=>result.errors.push(String(e)));
  page.on('request',r=>{if(!r.url().startsWith('file:'))result.network.push(r.url())});
  await page.goto(pathToFileURL(file).href,{waitUntil:'load'});
  assert.deepEqual(result.errors,[]);
  assert.equal(await state('count'),43);
  const meta=await page.evaluate(()=>JSON.parse(document.getElementById('data').textContent));
  const keys=Object.keys(meta.models);
  assert.equal(keys.length,await at('model').locator('option').count());
  assert.equal(meta.truth.reduce((a,b)=>a+b),17);
  for(let i=0;i<43;i++)for(let j=0;j<3;j++){
   let raw=meta.raw[i][j];
   assert(Math.abs(meta.xyz[i][j]*(meta.hi[j]-meta.lo[j])+meta.lo[j]-raw)<1e-12);
   assert(Math.abs(meta.z[i][j]*meta.sd[j]+meta.mu[j]-raw)<1e-12);
  }
  result.checks.push('43 points, axis order, inverse unit and z transforms');
  await screenshot('desktop');
  for(const k of keys){
    const m=meta.models[k], n=m.pred.filter((y,i)=>y!==meta.truth[i]).length;
    await at('model').selectOption(k);
    assert.equal(await state('triangles'),m.surface.f.length/3);
    assert.equal(await state('rings'),n);
    assert.equal(await at('view').isDisabled(),!m.oof.length);
    assert(m.pred.every((y,i)=>y===(m.strict?Number(m.score[i]>m.t):Number(m.score[i]>=m.t))));
    result.models[k]={faces:m.surface.f.length/3,fitErrors:n,repeats:m.oof.length};
  }
  result.checks.push('model selection, thresholds and refit error rings for every model');
  await at('model').selectOption('optimal');assert.equal(await state('rings'),7);
  await at('error').uncheck();assert.equal(await state('rings'),0);await at('error').check();
  await at('surface').uncheck();assert.equal(await state('triangles'),0);await at('surface').check();assert(await state('triangles')>0);
  for(const s of ['A','B','all']){
    await page.locator('[data-s="'+s+'"]').click();
    assert.equal(await state('count'),{A:18,B:25,all:43}[s]);
    assert.equal(await at('episode').locator('option').count(),await state('count'));
  }
  result.checks.push('scene filtering 18/25/43, hide/show boundary, error highlighting');
  await at('episode').selectOption(String(meta.id.indexOf(52)));assert.match(await at('truth').innerText(),/성공/);
  assert((await at('values').innerText()).includes(meta.raw[meta.id.indexOf(52)][2].toFixed(6)));
  await at('normalized').check();await at('hull').check();await at('neighbor').check();await at('numbers').check();
  await screenshot('geometry_qa');
  await at('normalized').uncheck();await at('hull').uncheck();await at('neighbor').uncheck();await at('numbers').uncheck();
  await at('model').selectOption('soft_svm');await at('sv').check();assert.match(await at('note').innerText(),/지지/);await at('sv').uncheck();
  result.checks.push('episode values, standardized labels, hulls, nearest opposite, numbers, support vectors');
  const box=await at('plot').boundingBox(),cx=box.x+box.width/2,cy=box.y+box.height/2;
  let az=await state('azimuth');
  await page.mouse.move(cx,cy);await page.mouse.down();await page.mouse.move(cx+85,cy+30,{steps:4});await page.mouse.up();
  assert.notEqual(await state('azimuth'),az);
  await page.mouse.wheel(0,-100);await page.waitForFunction(()=>Number(document.querySelector('#plot').dataset.zoom)>1);
  await at('plus').click();assert(await state('zoom')>1.15);await at('minus').click();await at('reset').click();
  assert.equal(await state('zoom'),1);assert.equal(await state('azimuth'),42);
  // Project episode 53 independently and verify pointer hit-testing and selection.
  const i=meta.id.indexOf(53), p=meta.xyz[i].map(z=>z-.5),r=Math.min(box.width*.52,box.height*.516),a=42*Math.PI/180,b=31*Math.PI/180;
  const px=cx+r*(Math.cos(a)*p[0]+Math.sin(a)*p[1]);
  const py=box.y+box.height*.48-r*(Math.sin(b)*(-Math.sin(a)*p[0]+Math.cos(a)*p[1])+Math.cos(b)*p[2]);
  await page.mouse.move(px,py);assert.match(await at('tip').innerText(),/53/);await page.mouse.click(px,py);
  assert.equal(await at('episode').inputValue(),String(i));
  result.checks.push('drag, wheel, zoom buttons, reset, independent pointer projection, hover and click');
  if(meta.models.rbf_B){
   await at('model').selectOption('rbf_B');
   const m=meta.models.rbf_B;
   assert(m.surface.f.length>0);
   for(let j=0;j<10;j++){
     await at('votes').locator('button').nth(j).click();
     assert.equal(await state('rings'),m.oof[j].filter((r,i)=>r[2]!==meta.truth[i]).length);
     assert((await at('scores').innerText()).includes(m.oof[j][i][0].toFixed(4)));
     assert((await at('scores').innerText()).includes(m.oof[j][i][1].toFixed(4)));
   }
   await at('episode').selectOption(String(meta.id.indexOf(38)));
   await at('neighbor').check();await at('view').selectOption('0');
   await screenshot('nonlinear_qa');
   result.checks.push('RBF nonlinear surface and all 10 external OOF repetitions, scores and thresholds');
  }
  await page.setViewportSize({width:390,height:844});await page.waitForFunction(()=>document.querySelector('canvas').clientWidth<390);
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  await screenshot('mobile_qa');
  assert.deepEqual(result.errors,[]);assert.deepEqual(result.network,[]);
  result.checks.push('mobile viewport, no external requests, no uncaught page errors');
  result.ok=true;
  console.log('PASS',keys.length,'layers,',result.checks.length,'check groups');
 } finally {
  await browser.close();
  fs.writeFileSync(path.join(dir,'browser_qa.json'),JSON.stringify(result,null,2));
 }
})().catch(e=>{console.error(e);process.exitCode=1});
