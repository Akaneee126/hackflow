// Run with node --test tests/voice.test.cjs
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const html=fs.readFileSync(__dirname+'/../static/index.html','utf8');
const code=html.slice(html.indexOf('function listen()'),html.indexOf('async function calRefresh'));
function fixture(){
  const elements={mic:{classList:{add(){},remove(){}},setAttribute(){}},voiceState:{},cmd:{}};
  const sent=[];
  const env={byId:id=>elements[id],send:()=>sent.push(elements.cmd.value),recognition:null,pending:false,
    setTimeout,clearTimeout,window:{SpeechRecognition:class{
      start(){env.rec=this;this.onstart();}
      stop(){this.onend();}
      abort(){this.onerror({error:'aborted'});this.onend();}
    }}};
  vm.runInNewContext(code,env);
  env.listen();
  return {env,elements,sent,rec:env.rec};
}
test('interim text never triggers action and duplicate finals send once',()=>{
  const {rec,sent,env}=fixture();
  const result=Object.assign([{transcript:'把水递给我'}],{isFinal:false});
  const event={resultIndex:0,results:[result]};
  rec.onresult(event);
  assert.equal(sent.length,0);
  result.isFinal=true;
  rec.onresult(event);
  rec.onresult(event);
  assert.equal(sent.length,0);
  env.recognition.submit();
  assert.deepEqual(sent,['把水递给我']);
});
for(const error of ['not-allowed','network','audio-capture','aborted']){
  test(error+' resets mic without sending',()=>{
    const {rec,env,elements,sent}=fixture();
    rec.onerror({error});
    rec.onend();
    assert.equal(sent.length,0);
    assert.equal(env.recognition,null);
    assert.equal(elements.mic.textContent,'🎤 开始');
    assert.ok(elements.voiceState.textContent.length>3);
  });
}

const words=(transcript,isFinal=true)=>({results:[Object.assign([{transcript}],{isFinal})]});
test('pause and silence restart without sending',async()=>{
  const {rec,env,sent}=fixture();
  assert.equal(rec.continuous,true);
  rec.onresult(words('拿'));
  rec.onerror({error:'no-speech'});
  rec.onend();
  await new Promise(resolve=>setTimeout(resolve,350));
  assert.notEqual(env.rec,rec);
  env.rec.onresult(words('一瓶水'));
  assert.equal(sent.length,0);
  env.recognition.submit();
  assert.deepEqual(sent,['拿一瓶水']);
});
test('discard ignores late events',()=>{
  const {rec,env,sent}=fixture();
  rec.onresult(words('拿水'));
  env.discardVoice();
  rec.onend();
  assert.equal(env.recognition,null);
  assert.equal(sent.length,0);
});
test('unconfirmed final phrase stays editable',()=>{
  const {rec,env,sent,elements}=fixture();
  rec.onresult(words('拿水',false));
  rec.onend();
  assert.equal(elements.cmd.value,'拿水');
  assert.equal(sent.length,0);
});

test('auto send waits through unfinished phrase and resumes after answer',async()=>{
  const {rec,env,sent}=fixture();
  rec.onresult(words('帮我拿一瓶'));
  await new Promise(r=>setTimeout(r,1600));
  assert.equal(sent.length,0);
  rec.onresult(words('帮我拿一瓶水'));
  await new Promise(r=>setTimeout(r,1600));
  assert.deepEqual(sent,['帮我拿一瓶水']);
  await new Promise(r=>setTimeout(r,400));
  assert.notEqual(env.rec,rec);
  env.rec.onresult(words('结束对话'));
  env.recognition.submit();
  assert.equal(env.recognition,null);
  assert.equal(sent.length,1);
});
test('click to exit drops unsent words',()=>{
  const {rec,env,sent}=fixture();
  rec.onresult(words('给我水'));
  env.listen();
  assert.equal(env.recognition,null);
  assert.equal(sent.length,0);
});
