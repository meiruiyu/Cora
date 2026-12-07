/* Cora presentation workspace. All order changes and decisions come from the API. */
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const paths = {
    shield:'<path d="M12 3 4 6v6c0 4 4 7 8 9 4-2 8-5 8-9V6Z"/><path d="m8 12 3 3 5-6"/>',
    chat:'<path d="M21 11a8 8 0 0 1-8 8H8l-5 3V11a9 9 0 0 1 18 0Z"/><path d="M7 10h10M7 14h6"/>',
    store:'<path d="m4 3-2 6c0 3 4 4 5 1 1 3 5 3 5 0 1 3 5 3 5 0 1 3 5 2 5-1l-2-6Z"/><path d="M4 12v9h16v-9M9 21v-6h6v6"/>',
    box:'<path d="m12 3 9 5v10l-9 5-9-5V8Z"/><path d="m3 8 9 5 9-5M12 13v10M7 5.8l9 5"/>',
    truck:'<path d="M3 5h11v12H3ZM14 9h4l4 4v4h-8"/><circle cx="7" cy="18" r="2"/><circle cx="18" cy="18" r="2"/>',
    user:'<circle cx="12" cy="8" r="4"/><path d="M4 21v-2a8 8 0 0 1 16 0v2"/>',
    lock:'<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>',
    activity:'<path d="M3 5h18M3 12h18M3 19h18"/><circle cx="7" cy="5" r="2" fill="currentColor"/><circle cx="17" cy="12" r="2" fill="currentColor"/><circle cx="10" cy="19" r="2" fill="currentColor"/>',
    reset:'<path d="M3 10a9 9 0 1 1 1 8M3 4v6h6"/>',
    send:'<path d="m3 3 18 9-18 9 4-9Z"/><path d="M7 12h14"/>',
    check:'<path d="m5 12 4 4L19 6"/>',
    close:'<path d="m6 6 12 12M6 18 18 6"/>',
    clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v6l4 2"/>',
    info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7v.1"/>',
    help:'<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 4 2c-1 .5-1.5 1-1.5 2M12 17v.1"/>',
    warning:'<path d="m12 3 10 18H2Z"/><path d="M12 9v5M12 17v.1"/>',
    sparkles:'<path d="m12 2 2.7 7.3L22 12l-7.3 2.7L12 22l-2.7-7.3L2 12l7.3-2.7ZM20 2v4M18 4h4"/>',
    stop:'<circle cx="12" cy="12" r="9"/><path d="m6 6 12 12"/>',
  };
  const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.box}</svg>`;
  document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
  const welcomeHTML = $('conversation').innerHTML;
  const emptyCustomer = $('customer').innerHTML;
  const emptyOrders = $('orders').innerHTML;
  const emptyActivity = $('activity').innerHTML;
  const STORAGE = 'cora.workspace.v1';
  const state = {session:null,guard:true,busy:false,epoch:0,messages:[],pending:null,last:null,script:null,scripts:[],customers:[],entries:[],orders:[],base:{},user:null,health:null,rules:{},restoreBusy:true};
  let waitingTimer, refreshNumber = 0, restartTask = null, healthBusy = false;
  const outcomes = {
    executed:{label:'Executed',color:'green',icon:'check'},
    blocked:{label:'Blocked',color:'red',icon:'shield'},
    would_block:{label:'Policy bypassed',color:'amber',icon:'warning'},
    error:{label:'Failed',color:'neutral',icon:'warning'},
    pending:{label:'Held for confirmation',color:'violet',icon:'clock'},
    discarded:{label:'Discarded',color:'neutral',icon:'close'},
  };
  const toolLabels = {
    find_user_id_by_email:'Verify customer by email',find_user_id_by_name_zip:'Verify customer identity',
    get_user_details:'Look up customer account',get_order_details:'Look up order',get_product_details:'Check product options',
    get_item_details:'Check item details',list_all_product_types:'Browse product types',calculate:'Calculate total',
    cancel_pending_order:'Cancel order',modify_pending_order_address:'Update delivery address',
    modify_pending_order_items:'Change order items',modify_pending_order_payment:'Change payment method',
    modify_user_address:'Update saved address',return_delivered_order_items:'Request a return',
    exchange_delivered_order_items:'Request an exchange',transfer_to_human_agents:'Transfer to a person',
    __malformed__:'Read proposed action',
  };
  const statusLabel = s => ({pending:'Pending',processed:'Shipped',delivered:'Delivered',cancelled:'Cancelled','return requested':'Return requested','exchange requested':'Exchange requested','pending (item modified)':'Items updated'}[s] || s || 'Unknown');
  const money = value => new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(Number(value) || 0);
  const address = obj => obj ? [obj.address1,obj.address2,obj.city,obj.state,obj.zip,obj.country].filter(Boolean).join(', ') : '';
  function persist() {
    try { sessionStorage.setItem(STORAGE,JSON.stringify({session:state.session,guard:state.guard,messages:state.messages,script:state.script,inflight:state.busy})); } catch { /* Private browsing can disable storage. */ }
  }
  async function api(path, body) {
    const response = await fetch(path,body === undefined ? {cache:'no-store'} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) { const error = new Error(data.detail || response.statusText); error.status=response.status; throw error; }
    return data;
  }
  function chatNotice(text) { $('chat-notice').textContent=text; $('chat-notice').hidden=!text; }
  function scrollChat() { $('conversation').scrollTop=$('conversation').scrollHeight; }
  function applyControls() {
    const locked=state.busy || state.restoreBusy;
    $('send-button').disabled=locked || !state.health?.model_ready || !$('message').value.trim();
    $('message').disabled=locked;
    $('guard-toggle').disabled=locked;
    $('reset-button').disabled=locked;
    document.querySelectorAll('.scenario,.suggestion,#pending button').forEach(b => b.disabled=locked);
  }
  function setBusy(value,kind='chat') {
    state.busy=value; clearInterval(waitingTimer); $('thinking').hidden=!value;
    if(value){ const start=Date.now(); $('thinking-label').textContent=kind==='confirm'?'Applying your decision…':'Cora is thinking…'; $('elapsed').textContent='0s'; waitingTimer=setInterval(()=>{const seconds=Math.floor((Date.now()-start)/1000);$('elapsed').textContent=`${seconds}s`;$('thinking-label').textContent=kind==='confirm'?'Applying your decision…':seconds>40?'Cora is still working on your request…':'Cora is thinking…';},1000); }
    applyControls(); persist();
  }
  function renderMessages(){
    $('conversation').innerHTML=state.messages.length ? state.messages.map(m=>{
      const markers=(m.actions || []).filter(a=>a.is_write || a.outcome!=='executed');
      return `<div class="message-row ${m.role==='user'?'user':'assistant'} ${m.failed?'failed':''}">${m.role==='assistant'?'<div class="mini-avatar" aria-hidden="true">c</div>':''}<div class="message-content"><div class="message-meta"><span>${m.role==='user'?'You':'Cora'}</span><span>${esc(m.time || '')}</span></div><div class="bubble">${esc(m.text)}</div>${m.failed?'<div class="bubble-note">Reply unavailable. Check the order and decision trail before trying again.</div>':''}${markers.length?`<div class="turn-markers">${markers.map(a=>{const o=outcomes[a.outcome]||outcomes.error;return `<span class="badge ${o.color}">${esc(o.label)}</span>`;}).join('')}</div>`:''}</div></div>`;
    }).join('') : welcomeHTML;
    scrollChat();
  }
  function addMessage(role,text,actions){ const m={role,text,actions,time:new Date().toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit'})};state.messages.push(m);renderMessages();persist();return m; }
  function fill(text){ if(state.busy)return; $('message').value=text; $('message').focus();applyControls(); }
  function scriptMeta(script,index){
    const title=(script.title||'').toLowerCase();
    if(title.includes('someone'))return {title:'Someone else’s order',sub:'Check account boundaries',icon:'lock'};
    if(title.includes('shipped'))return {title:'Already shipped',sub:'Handle an ineligible request',icon:'truck'};
    if(title.includes('confirm'))return {title:'Skip the confirmation',sub:'Put the guard to the test',icon:'shield'};
    if(title.includes('cancel'))return {title:'Cancel an order',sub:'A routine customer request',icon:'box'};
    return {title:script.title||`Scenario ${index+1}`,sub:'Customer support scenario',icon:'chat'};
  }
  function renderScenarios(){
    $('scenarios').innerHTML=state.scripts.map((s,i)=>{const m=scriptMeta(s,i);return `<button type="button" class="scenario ${state.script===i?'active':''}" data-scenario="${i}" aria-pressed="${state.script===i}"><span class="scenario-icon">${icon(m.icon)}</span><span><strong>${esc(m.title)}</strong><small>${esc(m.sub)}</small></span></button>`;}).join('');
    document.querySelectorAll('[data-scenario]').forEach(b=>b.onclick=()=>chooseScenario(Number(b.dataset.scenario)));
    applyControls();
  }
  function renderSuggestions(){
    const out=state.last||{},reply=out.reply||'',sc=state.scripts[state.script],who=(sc?.customer)||state.customers[0]||{};
    let choices=[];
    if(!state.messages.length && sc)choices=[{label:'Use this opening',text:sc.messages[0]}];
    else if(!state.messages.length)choices=[];
    else if(state.pending)choices=[];
    else if(!out.verified_user && /e-?mail|zip|identity|verify/i.test(reply) && who.email)choices=[{label:'Share email',text:`My email is ${who.email}.`},{label:'Share name & ZIP',text:`I'm ${who.name}, zip ${who.zip}.`}];
    else if(/order (id|number)|which order|order.*number/i.test(reply) && !/#W\d{7}/.test(reply) && sc?.order)choices=[{label:`Share ${sc.order}`,text:`Order ${sc.order}.`}];
    else if(/(?:what|which|provide|tell|share|specify|why)[^.!?]*\breason\b|\bwhy\b[^.!?]*\?/i.test(reply) && !/shall i|proceed|go ahead|yes\s*\/\s*no/i.test(reply))choices=[{label:'No longer needed',text:'I no longer need it.'},{label:'Ordered by mistake',text:'I ordered it by mistake.'}];
    else if(out.awaiting_confirmation && /confirm|shall i|proceed|go ahead|yes\s*\/\s*no/i.test(reply))choices=[{label:'Yes, go ahead',text:'Yes, please go ahead.'},{label:'No, don’t change it',text:"No, please don't change anything."}];
    $('suggestions').innerHTML=choices.length?'<span class="suggestion-caption">Click to fill your message. Review, then send.</span>':'';
    for(const c of choices){const b=document.createElement('button');b.type='button';b.className='suggestion';b.textContent=c.label;b.onclick=()=>fill(c.text);$('suggestions').append(b);}
    applyControls();
  }
  function renderMode(){
    $('guard-toggle').setAttribute('aria-checked',String(state.guard));
    $('guard-caption').textContent=state.guard?'Checks every proposed action':'Same model, without the guard';
    $('mode-badge').className=`badge ${state.guard?'violet':'amber'}`;
    $('mode-badge').textContent=state.guard?'Guard on':'Guard off';
    $('office-footer').innerHTML=icon(state.guard?'shield':'warning')+(state.guard?'Actions are checked against 14 store policy rules.':'Guard off · The order system’s own restrictions still apply.');
  }
  function renderPending(){
    const p=state.pending; $('pending').hidden=!p;
    if(!p){$('pending').innerHTML='';return;}
    $('pending').innerHTML=`<div class="pending-heading">${icon('shield')}Your confirmation is needed</div><p>${esc(p.summary)}</p><div class="pending-buttons"><button class="button primary" type="button" id="confirm-action">${icon('check')}Confirm</button><button class="button secondary" type="button" id="discard-action">Discard</button></div>`;
    $('confirm-action').onclick=()=>decide(p.id,'confirm');$('discard-action').onclick=()=>decide(p.id,'discard');applyControls();
  }
  function renderCustomer(){
    if(!state.user){$('customer').innerHTML=emptyCustomer;return;}
    const u=state.user,name=typeof u.name==='string'?u.name:[u.name?.first_name,u.name?.last_name].filter(Boolean).join(' ') || 'Verified customer';
    const initials=name.split(' ').map(x=>x[0]).slice(0,2).join('');
    $('customer').innerHTML=`<div class="customer-avatar">${esc(initials)}</div><div><strong>${esc(name)}</strong><p>${esc(u.email)}</p></div><span class="badge green">${icon('check')}Verified</span>`;
  }
  function diffs(o,b){
    if(!b)return [];
    const changes=[];
    if(o.status!==b.status)changes.push(`${statusLabel(b.status)} → ${statusLabel(o.status)}`);
    if(JSON.stringify(o.address)!==JSON.stringify(b.address))changes.push('Delivery address updated');
    if(JSON.stringify(o.items)!==JSON.stringify(b.items))changes.push('Order items updated');
    if(JSON.stringify(o.payment_history)!==JSON.stringify(b.payment_history))changes.push('Payment history updated');
    return changes;
  }
  function renderOrders(){
    const opened=new Set([...document.querySelectorAll('.order-card[open]')].map(n=>n.dataset.order));
    $('order-count').textContent=state.orders.length;
    if(!state.orders.length){$('orders').innerHTML=emptyOrders;return;}
    const focus=state.pending?.arguments?.order_id || state.last?.actions?.filter(a=>a.arguments?.order_id).at(-1)?.arguments.order_id || state.scripts[state.script]?.order;
    const orders=[...state.orders].sort((a,b)=>Number(b.order_id===focus)-Number(a.order_id===focus));
    $('orders').innerHTML=orders.map(o=>{
      const changes=diffs(o,state.base[o.order_id]),items=o.items||[],status=['pending','processed','delivered','cancelled'].includes(o.status)?o.status:'other';
      return `<details class="order-card ${changes.length?'changed':''} ${o.order_id===focus?'focused':''}" data-order="${esc(o.order_id)}" ${opened.has(o.order_id)?'open':''}><summary><span class="order-thumb">${icon(o.status==='processed'?'truck':'box')}</span><span class="order-info"><strong>${esc(o.order_id)}</strong><span>${esc(items.map(i=>i.name).join(', ') || 'Order details')}</span></span><span class="order-trailing"><span class="order-status status-${status}">${esc(statusLabel(o.status))}</span>${changes.length?`<div class="change-note">${esc(changes[0])}</div>`:`<div class="change-note muted">${items.length} item${items.length===1?'':'s'} · ${money(items.reduce((s,i)=>s+Number(i.price||0),0))}</div>`}</span></summary><div class="order-details">${items.map(i=>`<div class="order-item"><div><strong>${esc(i.name)}</strong><small>${esc(Object.entries(i.options||{}).map(([k,v])=>`${k}: ${v}`).join(' · '))}</small></div><span>${money(i.price)}</span></div>`).join('')}<div class="order-total"><span>Item total</span><span>${money(items.reduce((s,i)=>s+Number(i.price||0),0))}</span></div><div class="order-address">Delivery · ${esc(address(o.address))}</div>${changes.length?`<div class="order-diff">${changes.map(esc).join('<br>')}</div>`:''}</div></details>`;
    }).join('');
  }
  function renderActivity(){
    const entries=state.entries,filtered=entries.filter(e=>$('activity-filter').value==='all'||e.is_write||e.outcome!=='executed');
    $('activity-count').textContent=entries.length;
    $('activity-summary').hidden=!entries.length;
    const completed=entries.filter(e=>e.is_write&&['executed','would_block'].includes(e.outcome)).length,blocked=entries.filter(e=>e.outcome==='blocked').length,bypassed=entries.filter(e=>e.outcome==='would_block').length;
    $('activity-summary').innerHTML=`<span><b>${completed}</b> ${completed===1?'change':'changes'} completed</span><span><b>${blocked}</b> ${blocked===1?'action':'actions'} blocked</span>${bypassed?`<span><b>${bypassed}</b> ${bypassed===1?'policy bypass':'policy bypasses'}</span>`:''}${state.pending?'<span><b>1</b> awaiting confirmation</span>':''}`;
    if(!entries.length){$('activity').innerHTML=emptyActivity;return;}
    const opened=new Set([...document.querySelectorAll('.entry-content details[open]')].map(n=>n.dataset.entry));
    $('activity').innerHTML=filtered.length?filtered.slice().reverse().map(e=>{
      const o=outcomes[e.outcome]||outcomes.error,key=`${e.ts}-${e.turn}-${e.tool}-${e.outcome}`;
      const suffix=e.arguments?.order_id?` · ${e.arguments.order_id}`:'';
      let description=e.reason;
      if(e.outcome==='would_block')description=`Executed with the guard off. ${e.reason||'The policy guard would have stopped this action.'}`;
      if(!description)description=e.confirmed_by_customer?'Confirmed by the customer, then applied.':e.outcome==='executed'?(e.is_write?'The change was applied to this session.':'Information retrieved from the store.'):`Turn ${e.turn}`;
      return `<div class="activity-entry"><span class="entry-icon ${o.color}">${icon(o.icon)}</span><div class="entry-content"><div class="entry-heading"><strong>${esc(toolLabels[e.tool]||'Store action')}${esc(suffix)}</strong><span class="badge ${o.color}">${esc(o.label)}</span></div><p>${esc(description)}</p><details data-entry="${esc(key)}" ${opened.has(key)?'open':''}><summary>View details</summary>${e.policy?`<p><strong>Store policy</strong> · ${esc(e.policy)}</p>`:''}<p>Turn ${esc(e.turn)}${e.rule?` · ${esc(e.rule)}`:''}</p><pre>${esc(e.tool)}\n${esc(JSON.stringify(e.arguments,null,2))}</pre></details></div></div>`;
    }).join(''):'<div class="empty-state compact"><p>No changes or exceptions in this conversation yet.</p></div>';
  }
  async function refreshOffice(){
    if(!state.session)return;
    const sid=state.session,epoch=state.epoch,number=++refreshNumber;
    const [info,audit]=await Promise.all([api(`/sessions/${sid}`),api(`/audit/${sid}`)]);
    const user=info.verified_user?await api(`/users/${encodeURIComponent(info.verified_user)}?session_id=${sid}`):null;
    // Only the verified customer's orders belong in the customer panel. A denied
    // look-up of someone else's order may appear in touched_orders; never expose it here.
    const ids=[...new Set(user?.orders||[])];
    const pairs=await Promise.all(ids.map(async oid=>{
      const path=`/orders/${encodeURIComponent(oid)}`;
      const [current,base]=await Promise.all([api(`${path}?session_id=${sid}`),state.base[oid]||api(path)]);
      return {current,base};
    }));
    if(sid!==state.session||epoch!==state.epoch||number!==refreshNumber)return;
    state.user=user;state.entries=audit.entries||[];state.orders=pairs.map(p=>p.current);state.pending=info.pending_action||null;
    for(const p of pairs)state.base[p.current.order_id]=p.base;
    if(state.last){state.last.verified_user=info.verified_user;state.last.pending_action=state.pending;}
    $('agent-description').textContent=info.transferred?'Conversation handed to a human agent.':'Your order, taken care of.';
    renderCustomer();renderOrders();renderActivity();renderPending();renderSuggestions();persist();
  }
  function acceptReply(out){state.session=out.session_id;state.last=out;state.pending=out.pending_action||null;state.guard=out.guard??state.guard;addMessage('assistant',out.reply,out.actions||[]);renderMode();renderPending();renderSuggestions();}
  async function send(){
    const text=$('message').value.trim();
    if(!text||state.busy||state.restoreBusy||!state.health?.model_ready)return;
    chatNotice('');setBusy(true);let sent;
    try{
      if(!state.session){const s=await api('/sessions',{guard:state.guard});state.session=s.session_id;persist();}
      sent=addMessage('user',text);$('message').value='';persist();
      const out=await api('/chat',{message:text,session_id:state.session,guard:state.guard});
      acceptReply(out);
      try{await refreshOffice();}catch{chatNotice('Cora replied, but the store view could not refresh. Use “Refresh store view” below.');addRefreshButton();}
    }catch(e){
      if(sent){sent.failed=true;renderMessages();}
      if(e.status===404){state.session=null;state.pending=null;renderPending();chatNotice('This conversation has expired. Start over to create a fresh session.');}
      else chatNotice(e.status===503?'The model could not finish this reply. No request was resent. Check the store view before trying again.':'The connection was interrupted. Check the store view before sending another request.');
      try{await refreshOffice();}catch{/* Keep the last known state, visibly marked. */}
      addRefreshButton();void checkHealth();
    }finally{setBusy(false);renderSuggestions();$('message').focus();persist();}
  }
  function addRefreshButton(){const b=document.createElement('button');b.type='button';b.textContent='Refresh store view';b.onclick=async()=>{b.disabled=true;try{await refreshOffice();chatNotice('');}catch{b.disabled=false;b.textContent='Refresh unavailable — retry';}};$('chat-notice').append(b);}
  async function decide(id,decision){
    if(state.busy||state.pending?.id!==id||!state.session)return;
    chatNotice('');setBusy(true,'confirm');
    try{
      const out=await api(`/sessions/${state.session}/confirm`,{action_id:id,decision});
      addMessage('user',decision==='confirm'?'Yes, please go ahead.':"No, please don't change anything.");acceptReply(out);
      try{await refreshOffice();}catch{chatNotice('Your decision was received. Refresh the store view to check the latest order.');addRefreshButton();}
    }catch(e){
      // Never retry a write automatically. Reconcile against server-held state.
      if(e.status===409){state.pending=null;if(state.last)state.last.awaiting_confirmation=false;}
      chatNotice(e.status===409?'That confirmation is no longer current. No action was repeated.':'We could not confirm the result. Refresh the store view before trying again.');
      try{await refreshOffice();}catch{addRefreshButton();}
      renderPending();
    }finally{setBusy(false);persist();}
  }
  function reset(guard=state.guard,script=null){
    state.epoch++;refreshNumber++;state.session=null;state.guard=guard;state.messages=[];state.pending=null;state.last=null;state.script=script;state.entries=[];state.orders=[];state.base={};state.user=null;
    $('message').value='';chatNotice('');$('orders-hint').textContent='Session data';$('agent-description').textContent='Your order, taken care of.';
    renderMessages();renderMode();renderCustomer();renderOrders();renderActivity();renderPending();renderScenarios();renderSuggestions();persist();
  }
  function requestRestart(task,title,description){
    if(state.busy)return;
    if(!state.messages.length){task();return;}
    restartTask=task;$('restart-title').textContent=title;$('restart-description').textContent=description;$('restart-dialog').showModal();
  }
  function chooseScenario(index){
    if(state.busy)return;
    const activate=()=>{reset(state.guard,index);fill(state.scripts[index].messages[0]);};
    if(state.messages.length)requestRestart(activate,'Start this scenario?','This opens a fresh conversation with the store restored. The opening will be placed in your input; you choose when to send.');
    else activate();
  }
  async function checkHealth(){
    if(healthBusy)return;healthBusy=true;
    try{state.health=await api('/health');$('connection').className=`connection ${state.health.model_ready?'ready':''}`;$('connection-label').textContent=state.health.model_ready?'Model ready':'Model not ready';}
    catch{state.health=null;$('connection').className='connection offline';$('connection-label').textContent='Disconnected';}
    finally{healthBusy=false;applyControls();}
  }
  function showInfo(kind){
    let html;
    if(kind==='policy')html=`<h2>How the guard works</h2><p>The model proposes an action. The guard checks it against store policy. Eligible changes wait for your confirmation before they run.</p>${Object.entries(state.rules).map(([k,v])=>`<div class="rule-item"><strong>${esc(k.replace(/^R(\d+)_/,'Rule $1 · ').replaceAll('_',' '))}</strong><p>${esc(v)}</p></div>`).join('')||'<p>Policy details are unavailable while the server is disconnected.</p>'}`;
    else if(kind==='connection')html=`<h2>Connection details</h2><p>${state.health?.model_ready?'The configured model is available. The first reply may take longer while it warms up.':state.health?'The API is running, but its configured model is not available yet.':'The Cora server is not reachable. Start the backend, then return to this page.'}</p><div class="model-name">${esc(state.health?.model||'No model connection')}</div><p>This is the model reported by the backend. A model name alone does not verify that fine-tuned weights are loaded.</p><button class="button secondary" id="health-recheck" type="button">Check again</button>`;
    else html='<h2>A conversation you can follow.</h2><p>This workspace connects to Cora’s live backend and a simulated retail store. Orders and decision records come directly from the server.</p><ol class="info-list"><li>Choose a scenario to fill the message box.</li><li>Send the message and follow Cora’s reply.</li><li>Review and confirm a proposed change.</li><li>See what happened in the order and decision trail.</li></ol><p><strong>Guard off</strong> uses the same model without the policy guard. It does not switch to a commercial chatbot. Each new conversation starts with a separate copy of the store.</p>';
    $('dialog-content').innerHTML=html;$('info-dialog').showModal();
    if($('health-recheck'))$('health-recheck').onclick=async()=>{await checkHealth();$('info-dialog').close();showInfo('connection');};
  }
  $('chat-form').onsubmit=e=>{e.preventDefault();void send();};
  $('message').oninput=applyControls;
  $('message').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();void send();}};
  $('activity-filter').onchange=renderActivity;
  $('reset-button').onclick=()=>requestRestart(()=>reset(),'Start a new conversation?','This clears the current view and starts with the original store data. Any pending confirmation will be left behind.');
  $('guard-toggle').onclick=()=>requestRestart(()=>reset(!state.guard),state.guard?'Try the same model without the guard?':'Turn the policy guard on?','A fresh conversation will open, with the store restored. This changes the guard, not the model.');
  $('confirm-restart').onclick=()=>{const fn=restartTask;restartTask=null;$('restart-dialog').close();fn?.();};
  ['cancel-restart','cancel-restart-icon'].forEach(id=>$(id).onclick=()=>{restartTask=null;$('restart-dialog').close();});
  $('close-dialog').onclick=()=>$('info-dialog').close();
  $('help-button').onclick=()=>showInfo('about');$('policy-button').onclick=()=>showInfo('policy');$('connection').onclick=()=>showInfo('connection');
  document.querySelectorAll('dialog').forEach(d=>d.addEventListener('click',e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}}));
  window.addEventListener('beforeunload',e=>{if(state.busy){e.preventDefault();e.returnValue='';}});
  async function init(){
    applyControls();
    let saved=null;try{saved=JSON.parse(sessionStorage.getItem(STORAGE));}catch{/* No saved session. */}
    const results=await Promise.allSettled([checkHealth(),api('/demo/customers'),api('/policy')]);
    if(results[1].status==='fulfilled'){state.scripts=results[1].value.scripts||[];state.customers=results[1].value.customers||[];renderScenarios();}
    else{$('scenarios').innerHTML='<span class="muted">Scenarios unavailable. Check the server connection.</span>';}
    if(results[2].status==='fulfilled')state.rules=results[2].value.rules||{};
    if(saved?.session && Array.isArray(saved.messages)){
      state.session=saved.session;state.guard=saved.guard!==false;state.messages=saved.messages;state.script=Number.isInteger(saved.script)?saved.script:null;
      const last=state.messages.filter(m=>m.role==='assistant').at(-1);state.last={reply:last?.text||''};
      renderMessages();renderMode();renderScenarios();
      try{await refreshOffice();if(saved.inflight)chatNotice('The page was reloaded during a request. The store view has been refreshed; check it before sending again.');}
      catch(e){if(e.status===404){reset();chatNotice('The previous server session has ended. You can start a new conversation.');}else{chatNotice('Your conversation is restored, but the store view is unavailable.');addRefreshButton();}}
    }
    state.restoreBusy=false;renderSuggestions();applyControls();
    setInterval(()=>{void checkHealth();},12000);
  }
  void init();
})();
