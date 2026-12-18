/* Local Tabler presentation. All financial calculations stay in the Python services. */
'use strict';
const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const number = (value, digits = 0) => value == null ? '—' : new Intl.NumberFormat('vi-VN', {maximumFractionDigits:digits}).format(value);
const money = (value, digits = 0) => value == null ? '—' : new Intl.NumberFormat('vi-VN', {style:'currency',currency:'USD',maximumFractionDigits:digits,minimumFractionDigits:digits}).format(value);
const percent = (value, digits = 1) => value == null ? '—' : number(value * 100, digits) + '%';
const date = value => value ? new Intl.DateTimeFormat('vi-VN', {dateStyle:'short',timeStyle:'short',timeZone:'Asia/Bangkok'}).format(new Date(value.endsWith?.('Z') || /[+-]\d\d:\d\d$/.test(value) ? value : value + 'Z')) : '—';
const icons = {
  dashboard:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  chart:'<path d="M3 3v18h18M7 16l4-5 4 2 5-7"/>',
  users:'<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2m20 0v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/><circle cx="9" cy="7" r="4"/>',
  wallet:'<path d="M20 8V5a2 2 0 0 0-2-2H5a3 3 0 0 0 0 6h15v12H5a3 3 0 0 1-3-3V6m18 7h-5v4h5"/>',
  history:'<path d="M3 11a9 9 0 1 1 2.6 7M3 4v7h7m2-4v5l3 2"/>',
  database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
  panel:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16m5-11-3 3 3 3"/>',
  sliders:'<path d="M4 5h16M4 12h16M4 19h16m-9-17v6m6 1v6m-8 1v6"/>',
  moon:'<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  x:'<path d="m6 6 12 12M6 18 18 6"/>',
  down:'<path d="m6 9 6 6 6-6"/>',
  arrow:'<path d="M5 12h14m-5-5 5 5-5 5"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  save:'<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h12l4 4v12a2 2 0 0 1-2 2Z"/><path d="M7 3v6h10V3M7 21v-8h10v8"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v1"/>',
  target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  trend:'<path d="m3 17 6-6 4 4 8-10m-6 0h6v6"/>',
  check:'<path d="m5 12 4 4L19 6"/>',
  upload:'<path d="M12 17V3m-5 5 5-5 5 5M4 16v5h16v-5"/>',
  file:'<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Zm0 0v6h6M8 13h8m-8 4h6"/>',
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name] || icons.info}</svg>`;
const paintIcons = (root = document) => $$('[data-icon]', root).forEach(el => el.innerHTML = icon(el.dataset.icon));
const colors = {A0:'#93a4b9',A1:'#2d8b8b',A2:'#628bbb',A3:'#8ec4c9'};
const valuesVI = {'Yes':'Có','No':'Không','Male':'Nam','Female':'Nữ','Month-to-month':'Theo tháng','One year':'1 năm','Two year':'2 năm','Fiber optic':'Cáp quang','DSL':'DSL','No internet service':'Không dùng Internet','No phone service':'Không dùng điện thoại','Electronic check':'Séc điện tử','Mailed check':'Séc gửi thư','Bank transfer (automatic)':'Chuyển khoản tự động','Credit card (automatic)':'Thẻ tín dụng tự động'};
const vi = v => valuesVI[v] ?? v ?? '—';
const optimizationLabel = opt => opt?.status === 'within_gap' ? 'ILP · Sai số chứng nhận ' + percent(opt.mip_gap,3) : 'Đã chứng nhận tối ưu';
const objectiveLabel = mode => mode === 'retention' ? 'Giữ thêm nhiều khách nhất (kỳ vọng)' : 'Tối đa giá trị ròng kỳ vọng';
const routes = {overview:['Tổng quan','dashboard'],customers:['Khách hàng','users'],budget:['Ngân sách & chiến dịch','wallet'],campaigns:['Chiến dịch đã lưu','history'],data:['Dữ liệu & thiết lập','database']};
const defaultCustomerFilter = () => ({page:1,page_size:10,search:'',action:'all',risk:'all',contract:'all',internet:'all',tech_support:'all',payment:'all',approval:'all',sort:'rank',scope:'budgeted'});
const state = {overview:null,page:'overview',scope:'budgeted',charts:[],render:0,newCampaign:null,customer:defaultCustomerFilter(),campaignPage:1,selectedCampaign:null};
let toastTimer;
function toast(message) { const el=$('#toast'); el.textContent=message; el.hidden=false; clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.hidden=true,5000); }
async function api(path, options={}) {
  const response=await fetch('/api'+path,{...options,headers:{...(options.body && !(options.body instanceof FormData)?{'Content-Type':'application/json'}:{}),...options.headers}});
  if(!response.ok){let message='Không thể hoàn tất yêu cầu. Hãy thử lại.';try{message=(await response.json()).detail||message;}catch{}throw new Error(message);}
  return response.json();
}
function post(path,body) { return api(path,{method:'POST',body:JSON.stringify(body)}); }
async function download(path,filename,method='GET') {
  const response=await fetch('/api'+path,{method});
  if(!response.ok){let m='Không thể tải tệp.';try{m=(await response.json()).detail||m;}catch{}throw new Error(m);}
  const url=URL.createObjectURL(await response.blob());const a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function busy(button,work) { if(button.disabled)return;button.disabled=true;button.setAttribute('aria-busy','true');try{return await work();}catch(e){toast(e.message);}finally{button.disabled=button.dataset.finished==='true';button.removeAttribute('aria-busy');} }
function badge(code,name) { return `<span class="tag action-${esc(code)}" translate="no">${esc(code)}${name?' · '+esc(name):''}</span>`; }
function empty(title,description) {return `<div class="empty-state">${icon('users')}<h3>${esc(title)}</h3><p>${esc(description)}</p></div>`;}
function header(title,subtitle,actions='') {return `<div class="page-header-local"><div><div class="eyebrow">KHÔNG GIAN LÀM VIỆC / ${esc(routes[state.page][0].toUpperCase())}</div><h1 class="page-title">${esc(title)}</h1><p class="page-subtitle">${esc(subtitle)}</p></div>${actions?`<div class="page-actions">${actions}</div>`:''}</div>`;}
function button(label,ico,attrs='',primary=false) {return `<button class="btn ${primary?'btn-primary':'btn-outline-secondary'}" ${attrs}>${icon(ico)}${esc(label)}</button>`;}
function kpi(label,value,note,ico,tag='',positive=false) {return `<article class="card stat-card"><div class="card-body"><div class="stat-label">${esc(label)}<span class="stat-icon">${icon(ico)}</span></div><div class="stat-value ${positive?'positive':''}">${value}</div><div class="stat-footer"><span>${note}</span>${tag}</div></div></article>`;}
function card(title,description,body,extra='',cls='') {return `<section class="card ${cls}"><header class="card-header"><div><h2 class="card-title">${esc(title)}</h2>${description?`<p class="card-description">${esc(description)}</p>`:''}</div>${extra}</header>${body}</section>`;}
function context() { const o=state.overview,s=o.scenario;return `<div class="context-line"><span class="context-tag">${icon('database')}${esc(o.dataset)} · ${number(o.rows)} hồ sơ</span><span class="context-tag">Biên lợi nhuận ${percent(s.margin,0)}</span><span class="context-tag">Kỳ hạn ${s.horizon_months} tháng</span><span class="context-tag emphasis">Mô phỏng · USD</span>${o.is_test_data?'<span class="tag tag-amber">Dữ liệu kiểm thử</span>':''}</div>`;}
function openFormulasDialog() {
  $('#formulas-body').innerHTML = `<div class="formula-grid">
    <div class="formula"><strong>Giá trị thay thế (V)</strong>V = Cước tháng × Kỳ hạn × Biên lợi nhuận<small>Giá trị mô phỏng từ doanh thu; chưa phải CLV đo lường thực tế.</small></div>
    <div class="formula"><strong>Chi phí kỳ vọng (C)</strong>C = Chi phí liên hệ + u × Chi phí ưu đãi<small>u là tỷ lệ chấp nhận ưu đãi (0–1).</small></div>
    <div class="formula"><strong>Lợi ích & giá trị ròng kỳ vọng</strong>r = u × e · B = p × r × V<br>ΔEV = B − C · ROI = ΔEV / C<small>p là xác suất rời bỏ; e là mức giảm rủi ro tương đối khi chấp nhận. ROI không xác định nếu C = 0.</small></div>
    <div class="formula"><strong>Rủi ro sau can thiệp & hòa vốn</strong>p sau = p × (1 − r)<br>p hòa vốn = C / (r × V)<small>Chỉ xét khách chưa rời bỏ và thời gian sử dụng > 0. Các tham số can thiệp là giả định.</small></div>
  </div>
  <p class="form-hint mt-3 mb-0">A0 là không can thiệp. Phân bổ ngân sách dùng quy hoạch nguyên tuyến tính (ILP), mỗi khách tối đa một gói; tìm nghiệm tối ưu toàn cục theo mục tiêu đang chọn trong giới hạn ngân sách.</p>`;
  $('#formulas-dialog').showModal();
}
function chart(id,traces,layout={}) {
  const el=document.getElementById(id);if(!el)return;
  const style=getComputedStyle(document.documentElement),dark=document.documentElement.dataset.bsTheme==='dark';
  const base={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{family:'Inter, sans-serif',size:11,color:style.getPropertyValue('--o-muted').trim()},margin:{l:48,r:25,t:20,b:45},showlegend:false,hoverlabel:{font:{family:'Inter',size:12},bgcolor:dark?'#27384c':'#ffffff',bordercolor:style.getPropertyValue('--o-border').trim()},xaxis:{gridcolor:style.getPropertyValue('--o-chart-grid').trim(),zeroline:false,automargin:true},yaxis:{gridcolor:style.getPropertyValue('--o-chart-grid').trim(),zeroline:false,automargin:true},...layout};
  base.xaxis={gridcolor:style.getPropertyValue('--o-chart-grid').trim(),zeroline:false,automargin:true,...layout.xaxis};
  base.yaxis={gridcolor:style.getPropertyValue('--o-chart-grid').trim(),zeroline:false,automargin:true,...layout.yaxis};
  el.setAttribute('role','img'); el.setAttribute('aria-label',el.dataset.label||'Biểu đồ; số liệu chi tiết được trình bày trong bảng và chú thích.');
  Plotly.react(el,traces,base,{displayModeBar:false,responsive:true,locale:'vi',scrollZoom:false});state.charts=state.charts.filter(c=>c.el!==el);state.charts.push({el,traces,layout});
}
function clearCharts(){state.charts.forEach(c=>Plotly.purge(c.el));state.charts=[];}
function redrawCharts(){const list=state.charts.slice();state.charts=[];list.filter(c=>c.el.isConnected).forEach(c=>chart(c.el.id,c.traces,c.layout));}
function resizeCharts(){state.charts.forEach(c=>{if(c.el.isConnected&&c.el.getClientRects().length)Plotly.Plots.resize(c.el);});}
function packageTable(rows,total) {return `<div class="table-responsive"><table class="table"><caption class="visually-hidden">Phân bổ khách hàng và hiệu quả kỳ vọng theo từng gói can thiệp</caption><thead><tr><th>Gói được chọn</th><th class="num">Khách hàng</th><th class="num">Tỷ trọng</th><th class="num">Chi phí</th><th class="num">Lợi ích gộp</th><th class="num">Giá trị ròng</th></tr></thead><tbody>${rows.map(r=>`<tr><td><div class="package-name">${badge(r.code)}<span>${esc(r.name)}</span></div></td><td class="num">${number(r.count)}</td><td class="num">${percent(total?r.count/total:0)}</td><td class="num">${money(r.cost)}</td><td class="num">${money(r.benefit)}</td><td class="num ${r.net < 0 ? 'negative' : 'positive'}">${money(r.net)}</td></tr>`).join('')}</tbody></table></div>`;}
function customerTable(items,history=false) {
  if(!items.length)return empty('Chưa có khách hàng phù hợp','Thử đổi bộ lọc hoặc điều chỉnh kịch bản kinh tế.');
  return `<div class="table-responsive"><table class="table"><caption class="visually-hidden">Danh sách khách hàng${history?' của chiến dịch đã lưu':''}</caption><thead><tr><th>Khách hàng</th><th>Gói được chọn</th>${history?'':'<th class="num">Rủi ro rời bỏ</th>'}<th class="num">Chi phí</th><th class="num">Lợi ích gộp</th><th class="num">Giá trị ròng</th>${history?'':'<th></th>'}</tr></thead><tbody>${items.map(r=>{const id=r.customerID||r.customer_id;const rankNote=r.rank?`#${r.rank} · `:'';return `<tr><td><div class="customer-name-cell"><span class="customer-avatar" aria-hidden="true">${esc(id.slice(0,2))}</span><div>${history?`<strong translate="no">${esc(id)}</strong>`:`<button class="btn btn-link customer-id" translate="no" data-customer="${esc(id)}">${esc(id)}</button>`}${r.Contract?`<span class="row-note">${rankNote}${esc(vi(r.Contract))} · ${r.tenure} tháng · ${money(r.MonthlyCharges,2)}/th</span>`:''}</div></div></td><td><div class="d-flex align-items-center flex-wrap gap-1">${badge(r.action_code)}${r.approved?'<span class="tag tag-teal">Đã duyệt</span>':''}</div><span class="row-note">${esc(r.action_name)}</span></td>${history?'':`<td class="num"><div class="risk-value"><span class="risk-track" aria-hidden="true"><span style="width:${Math.min(100,Math.max(0,r.churn_prob*100))}%"></span></span>${percent(r.churn_prob)}</div></td>`}<td class="num">${money(r.cost,2)}</td><td class="num">${money(r.benefit,2)}</td><td class="num ${r.net_value < 0 ? 'negative' : 'positive'}">${money(r.net_value,2)}</td>${history?'':`<td><button class="btn btn-icon btn-ghost-secondary" data-customer="${esc(id)}" aria-label="Mở hồ sơ ${esc(id)}" title="Mở hồ sơ">${icon('arrow')}</button></td>`}</tr>`;}).join('')}</tbody></table></div>`;
}
function pagination(data,prefix='customer',sizes=true){const start=data.total?(data.page-1)*(data.page_size||10)+1:0,end=Math.min(data.total,data.page*(data.page_size||10));return `<footer class="card-footer pagination-footer"><span role="status">Hiển thị ${number(start)}–${number(end)} / ${number(data.total)} khách hàng</span><div class="pagination-controls">${sizes?`<label class="visually-hidden" for="page-size">Số khách mỗi trang</label><select class="form-select" id="page-size" name="page_size">${[10,25,50].map(n=>`<option value="${n}" ${n===data.page_size?'selected':''}>${n} khách / trang</option>`).join('')}</select>`:''}<button class="btn btn-outline-secondary" data-${prefix}-page="${data.page-1}" ${data.page<=1?'disabled':''} aria-label="Trang trước">‹</button><span>${data.page} / ${data.pages}</span><button class="btn btn-outline-secondary" data-${prefix}-page="${data.page+1}" ${data.page>=data.pages?'disabled':''} aria-label="Trang sau">›</button></div></footer>`;}
function segmentChips(){
  const f=state.customer,items=[];
  if(f.internet!=='all')items.push(['internet','Internet: '+vi(f.internet)]);
  if(f.tech_support!=='all')items.push(['tech_support','Hỗ trợ kỹ thuật: '+vi(f.tech_support)]);
  if(f.payment!=='all')items.push(['payment','Thanh toán: '+vi(f.payment)]);
  if(!items.length)return '';
  return `<div class="segment-chips">${items.map(([k,label])=>`<button type="button" class="tag tag-blue segment-chip" data-clear-filter="${k}">${esc(label)} ×</button>`).join('')}
    <button type="button" class="btn btn-link btn-sm" data-clear-segment>Xóa lọc phân khúc</button></div>`;
}
function customerFilters(){
  const f=state.customer;
  return `<div class="card-body filters filters-extended">
    <div><label class="form-label" for="customer-search">Tìm khách hàng</label><input class="form-control" id="customer-search" name="search" spellcheck="false" type="search" placeholder="Nhập mã khách hàng…" value="${esc(f.search)}" autocomplete="off"></div>
    <div><label class="form-label" for="filter-action">Trạng thái / gói</label><select class="form-select" id="filter-action" name="action">${[['all','Tất cả khách đủ điều kiện'],['interventions','Được chọn giữ chân'],['A0','Chưa được chọn (A0)'],...['A1','A2','A3'].map(x=>[x,x+' · '+state.overview.action_names[x]])].map(([k,v])=>`<option value="${k}" ${f.action===k?'selected':''}>${esc(v)}</option>`).join('')}</select></div>
    <div><label class="form-label" for="filter-risk">Rủi ro rời bỏ</label><select class="form-select" id="filter-risk" name="risk">${[['all','Tất cả mức rủi ro'],['high','Cao: trên 70%'],['medium','Trung bình: 40–70%'],['low','Thấp: dưới 40%']].map(([k,v])=>`<option value="${k}" ${f.risk===k?'selected':''}>${v}</option>`).join('')}</select></div>
    <div><label class="form-label" for="filter-contract">Hợp đồng</label><select class="form-select" id="filter-contract" name="contract">${['all','Month-to-month','One year','Two year'].map(k=>`<option value="${k}" ${f.contract===k?'selected':''}>${k==='all'?'Tất cả hợp đồng':vi(k)}</option>`).join('')}</select></div>
    <div><label class="form-label" for="filter-approval">Duyệt trong phiên</label><select class="form-select" id="filter-approval" name="approval">${[['all','Tất cả trạng thái'],['approved','Đã duyệt'],['pending','Chưa duyệt']].map(([k,v])=>`<option value="${k}" ${f.approval===k?'selected':''}>${v}</option>`).join('')}</select></div>
    <div><label class="form-label" for="filter-sort">Sắp xếp theo</label><select class="form-select" id="filter-sort" name="sort">${[['rank','Ưu tiên kế hoạch'],['risk_desc','Rủi ro cao nhất'],['net_desc','Giá trị ròng cao nhất'],['charges_desc','Cước tháng cao nhất'],['tenure_asc','Gắn bó ít nhất']].map(([k,v])=>`<option value="${k}" ${f.sort===k?'selected':''}>${v}</option>`).join('')}</select></div>
  </div>${segmentChips()}`;
}
let listRequest=0;
function syncCustomerURL(){if(state.page==='customers')history.replaceState(null,'','#/customers?'+new URLSearchParams(state.customer));}
async function loadCustomers(token=state.render){
  syncCustomerURL();const request=++listRequest;
  try{
    const data=await api('/customers?'+new URLSearchParams(state.customer));
    if(token!==state.render||request!==listRequest)return;
    state.customer.page=data.page;
    $('#customer-results').innerHTML=customerTable(data.items)+pagination(data);
    $('#list-count').textContent=`${number(data.total)} khách phù hợp · ${data.page_size} khách mỗi trang${data.approval_count?` · ${number(data.approval_count)} đã duyệt trong phiên`:''}`;
    $('#customer-list-error').hidden=true;
  }
  catch(e){if(token===state.render && request===listRequest){$('#customer-list-error').textContent=e.message;$('#customer-list-error').hidden=false;}}
}
const statusVI = status => ({DRAFT:'Bản nháp',SIMULATED:'Đã mô phỏng',EXPORTED:'Đã xuất CSV',PENDING:'Đang chờ',RUNNING:'Đang chạy',SUCCEEDED:'Hoàn tất',COMPLETED:'Hoàn tất',FAILED:'Thất bại',SUCCESS:'Hoàn tất',RETRYING:'Chờ thử lại',RETRY:'Chờ thử lại'})[status]||status;
async function campaignDetail(id,page=1,token=state.render){
  const d=await api(`/campaigns/${encodeURIComponent(id)}?page=${page}`);if(token!==state.render)return;state.selectedCampaign=id;state.campaignPage=d.page;
  const s=d.summary,a=d.assumptions||{},pc=d.package_counts||{};
  $('#campaign-detail').innerHTML=card(d.name,`${objectiveLabel(d.objective)} · Bản lưu ${date(d.created_at)} · Ngân sách ${money(d.budget)} · ${statusVI(d.status)}`,
    `<div class="card-body">
      <div class="context-line mb-2">
        <span class="context-tag">${number(s.n_intervened??d.total)} khách được chọn</span>
        <span class="context-tag">Chi phí ${money(s.total_cost)}</span>
        <span class="context-tag emphasis">Giá trị ròng ${money(s.total_net_value)}</span>
        ${s.expected_retained!=null?`<span class="context-tag">Giữ thêm KV ${number(s.expected_retained,2)} khách</span>`:''}
      </div>
      <div class="context-line mb-0">
        ${a.margin!=null?`<span class="context-tag">Biên LN ${percent(a.margin,1)}</span>`:''}
        ${a.horizon_months!=null?`<span class="context-tag">Kỳ hạn ${a.horizon_months} tháng</span>`:''}
        <span class="context-tag">Cơ cấu: A1 (${number(pc.A1||0)}) · A2 (${number(pc.A2||0)}) · A3 (${number(pc.A3||0)})</span>
        <span class="context-tag">Đã duyệt khi lưu: ${number(a.approved_count||0)} khách</span>
      </div>
    </div>
    <details class="compact-details" open><summary>Danh sách phân bổ đã lưu<span class="chevron">${icon('down')}</span></summary>${customerTable(d.items,true)}${pagination(d,'history',false)}</details>`,
    button('Xuất CSV chiến dịch','download',`data-export-campaign="${esc(id)}"`));
}
function renderJobs(jobs){const el=$('#jobs-list');if(!el)return;el.innerHTML=jobs.length?`<div class="table-responsive"><table class="table"><thead><tr><th>Mã tác vụ</th><th>Loại</th><th>Trạng thái</th><th>Thời gian</th><th>Kết quả / lỗi</th></tr></thead><tbody>${jobs.map(j=>`<tr><td>${esc(j.job_id.slice(0,8))}</td><td>${j.job_type==='SCORING'?'Dự báo':esc(j.job_type)}</td><td><span class="tag ${j.status==='FAILED'?'tag-red':'tag-teal'}">${esc(statusVI(j.status))}</span></td><td>${date(j.created_at)}</td><td>${esc(j.error_reason||j.result?.n_rows||j.result?.row_count||j.result?.total_stored||'—')}</td></tr>`).join('')}</tbody></table></div>`:'<div class="card-footer">Chưa có tác vụ được ghi nhận.</div>';}
function scenarioDialog(){
  const s=state.overview.scenario;
  const field=(key,label,value,min,max,step='any',hint='',mode='decimal')=>`<div><label class="form-label" for="setting-${key}">${label}</label><input class="form-control" type="number" id="setting-${key}" name="${key}" value="${value}" min="${min}" max="${max}" step="${step}" inputmode="${mode}" autocomplete="off" required>${hint?`<div class="form-hint mt-1">${hint}</div>`:''}</div>`;
  $('#scenario-fields').innerHTML=`<div class="mb-3"><label class="form-label" for="setting-objective">Mục tiêu tối ưu ILP</label><select class="form-select" id="setting-objective" name="objective">${['profit','retention'].map(mode=>`<option value="${mode}" ${s.objective===mode?'selected':''}>${objectiveLabel(mode)}</option>`).join('')}</select><p class="form-hint mt-2">Giữ khách: tối đa tổng mức giảm rủi ro, không phải số người nhận gói. Tổng giá trị ròng kế hoạch phải không âm; từng khách có thể âm.</p></div><div class="settings-row">${field('margin','Biên lợi nhuận (%)',s.margin*100,.01,100,.01)}${field('horizon_months','Kỳ hạn (tháng)',s.horizon_months,1,120,1,'','numeric')}${field('budget','Ngân sách (USD)',s.budget,0,1000000000,.01)}</div><p class="form-hint mt-3">Thay đổi tại đây sẽ tính lại toàn bộ đề xuất và phân bổ ngân sách. Các chiến dịch đã lưu không thay đổi.</p>${s.actions.map(a=>`<details class="action-setting"><summary>${badge(a.code)} ${esc(state.overview.action_names[a.code])}</summary><div class="action-fields">${field(a.code+'_contact_cost','Chi phí liên hệ (USD)',a.contact_cost,0,100000,.01)}${field(a.code+'_offer_cost','Chi phí ưu đãi (USD)',a.offer_cost,0,100000,.01)}${field(a.code+'_acceptance_rate','Tỷ lệ chấp nhận u (%)',a.acceptance_rate*100,0,100,.01)}${field(a.code+'_efficacy','Giảm rủi ro e (%)',a.efficacy*100,0,100,.01)}</div></details>`).join('')}<p class="form-hint mt-3 mb-0">Tỷ lệ chấp nhận và hiệu quả gói là giả định mô phỏng.</p>`;
  $('#scenario-error').hidden=true;$('#scenario-dialog').showModal();
}
let saveRequest=null;
function saveDialog(){const o=state.overview,t=o.budgeted;saveRequest={request_id:crypto.randomUUID(),version:o.version};$('#campaign-name').value='';$('#campaign-name').placeholder=`VD: Giữ chân · ${money(o.scenario.budget)}…`;$('#campaign-error').hidden=true;$('#campaign-confirmation').innerHTML=`<div class="callout mb-3"><strong>${number(t.selected)} khách được chọn giữ chân</strong><br>${objectiveLabel(o.scenario.objective)} · Giữ thêm kỳ vọng ${number(t.expected_retained,2)} khách<br>Ngân sách ${money(o.scenario.budget)} · Chi phí ${money(t.cost,2)}<br>Giá trị ròng kỳ vọng ${money(t.net,2)}<br>Đã duyệt trong phiên hiện tại: ${number(o.approved_count||0)} khách</div>`;$('#campaign-dialog').showModal();}
function updateChrome(){
  if (state.overview?.public_demo) {
    document.body.classList.add('classroom-demo');
    $('.sidebar-note .nav-copy').textContent=state.overview.is_test_data?'Demo · Dữ liệu mẫu':'Demo · CSV của bạn';
  }
  const navPage=state.page==='campaigns'?'budget':state.page;
  $('#primary-nav').innerHTML=Object.entries(routes).filter(([key])=>!['data','campaigns'].includes(key)).map(([key,[label,ico]])=>
    `<a class="nav-link ${navPage===key?'active':''}" href="#/${key}" title="${label}" aria-label="${label}" ${navPage===key?'aria-current="page"':''}>
      <span class="nav-link-icon">${icon(ico)}</span><span class="nav-copy">${label}</span></a>`).join('');
  $('#topbar-section').textContent=routes[navPage][0];
  $('.sidebar-bottom .nav-link').classList.toggle('active',state.page==='data');
  $('#dataset-chip').textContent=state.overview?`${number(state.overview.rows)} hồ sơ · ${state.overview.dataset}`:'Đang nạp dữ liệu…';
  document.title=routes[state.page][0]+' · demo-08 · Giữ chân khách hàng';paintIcons();
}
function closeMobile(){document.documentElement.classList.remove('nav-open');$('#sidebar-backdrop').hidden=true;updateNavButton();}
function updateNavButton(){const mobile=matchMedia('(max-width:900px)').matches,expanded=mobile?document.documentElement.classList.contains('nav-open'):document.documentElement.dataset.nav!=='collapsed';$('#sidebar').inert=mobile&&!expanded;const label=expanded?'Thu gọn menu':'Mở rộng menu';$('#nav-toggle').setAttribute('aria-expanded',String(expanded));$('#nav-toggle').setAttribute('aria-label',label);$('#nav-toggle').title=label;}
function updateThemeButton(){const dark=document.documentElement.dataset.bsTheme==='dark',label=dark?'Chuyển sang chế độ sáng':'Chuyển sang chế độ tối';$('#theme-toggle').innerHTML=icon(dark?'sun':'moon');$('#theme-toggle').setAttribute('aria-label',label);$('#theme-toggle').title=label;document.querySelector('meta[name="theme-color"]').content=dark?'#131c29':'#f5f8f7';}
async function route(){
  const [path,query='']=(location.hash||'#/overview').replace(/^#\//,'').split('?');state.page=routes[path]?path:'overview';const token=++state.render;if($('#profile-dialog').open)$('#profile-dialog').close();clearCharts();closeMobile();updateChrome();
  if(path==='customers'){
    state.customer=defaultCustomerFilter();
    if(query){
      const q=new URLSearchParams(query);
      for(const k of ['search','action','risk','contract','internet','tech_support','payment','approval','sort'])if(q.has(k))state.customer[k]=q.get(k);
      state.customer.page=Math.max(1,Number(q.get('page'))||1);
      state.customer.page_size=[10,25,50].includes(Number(q.get('page_size')))?Number(q.get('page_size')):10;
    }
  }
  const main=$('#main-content');main.setAttribute('aria-busy','true');main.innerHTML=`<div class="loading-shell"><div class="spinner-border" role="status" aria-label="Đang tải"></div><p>Đang nạp ${esc(routes[state.page][0].toLowerCase())}…</p></div>`;
  try{
    if(!state.overview)state.overview=await api('/overview');if(token!==state.render)return;updateChrome();
    if(state.page==='overview')overview();else if(state.page==='customers')await customers(token);else if(state.page==='budget')await budget(token);else if(state.page==='campaigns')await campaigns(token);else await dataPage(token);
    if(token!==state.render)return;paintIcons(main);window.scrollTo({top:0,behavior:'instant'});main.focus({preventScroll:true});
  }catch(e){if(token===state.render)main.innerHTML=header('Chưa thể nạp màn hình','Kiểm tra dữ liệu và mô hình của dự án.')+`<div class="card"><div class="card-body"><p role="alert">${esc(e.message)}</p>${button('Thử lại','history','data-retry')}</div></div>`;}
  finally{if(token===state.render)main.removeAttribute('aria-busy');}
}
document.addEventListener('click',async event=>{
  const el=event.target.closest('button,a');if(!el)return;
  if(el.classList.contains('skip-link')){event.preventDefault();$('#main-content').focus();return;}
  if(el.matches('[data-close-dialog]')){el.closest('dialog').close();return;}
  if(el.id==='nav-toggle'){const root=document.documentElement;if(matchMedia('(max-width:900px)').matches){root.classList.toggle('nav-open');$('#sidebar-backdrop').hidden=!root.classList.contains('nav-open');}else{root.dataset.nav=root.dataset.nav==='collapsed'?'expanded':'collapsed';try{localStorage.setItem('retention-nav',root.dataset.nav);}catch{}requestAnimationFrame(resizeCharts);}updateNavButton();}
  if(el.id==='sidebar-backdrop')closeMobile();
  if(el.id==='choose-dataset')$('#dataset-file').click();
  if(el.id==='theme-toggle'){const root=document.documentElement;root.dataset.bsTheme=root.dataset.bsTheme==='dark'?'light':'dark';root.style.colorScheme=root.dataset.bsTheme;try{localStorage.setItem('retention-theme',root.dataset.bsTheme);}catch{}updateThemeButton();redrawCharts();}
  if(el.id==='help-open')openFormulasDialog();
  if(el.id==='scenario-open'||el.hasAttribute('data-open-scenario')){if(state.overview)scenarioDialog();}
  if(el.dataset.go)location.hash='#/'+el.dataset.go;
  if(el.hasAttribute('data-retry'))route();
  if(el.dataset.customer)profile(el.dataset.customer);
  if(el.hasAttribute('data-customer-page')){state.customer.page=Number(el.dataset.customerPage);await loadCustomers();}
  if(el.dataset.clearFilter){state.customer[el.dataset.clearFilter]='all';state.customer.page=1;await customers(state.render);}
  if(el.hasAttribute('data-clear-segment')){state.customer.internet='all';state.customer.tech_support='all';state.customer.payment='all';state.customer.page=1;await customers(state.render);}
  if(el.id==='export-customers')await busy(el,()=>download('/customers/export?'+new URLSearchParams(Object.fromEntries(Object.entries(state.customer).filter(([k])=>!['page','page_size'].includes(k)))),'khach-hang-giu-chan.csv'));
  if(el.hasAttribute('data-report')){const scope=el.dataset.report||'budgeted';await busy(el,()=>download('/report?scope='+scope,scope==='unrestricted'?'bao-cao-tham-khao-khong-gioi-han.md':'bao-cao-giu-chan.md'));}
  if(el.dataset.applyObjective)await busy(el,async()=>{state.overview=await post('/scenario',{...state.overview.scenario,objective:el.dataset.applyObjective});toast('Đã đổi mục tiêu và tính lại kết quả.');await route();});
  if(el.hasAttribute('data-save-campaign'))saveDialog();
  if(el.dataset.campaign)await busy(el,()=>campaignDetail(el.dataset.campaign));
  if(el.hasAttribute('data-history-page'))await busy(el,()=>campaignDetail(state.selectedCampaign,Number(el.dataset.historyPage)));
  if(el.dataset.exportCampaign)await busy(el,async()=>{await download('/campaigns/'+el.dataset.exportCampaign+'/export','chien-dich-'+el.dataset.exportCampaign.slice(0,8)+'.csv','POST');toast('Đã tạo tệp CSV của chiến dịch.');await campaigns(state.render);});
  if(el.dataset.approve)await busy(el,async()=>{
    const r=await post('/customers/'+encodeURIComponent(el.dataset.approve)+'/approve',{version:el.dataset.version,action_code:el.dataset.action});
    state.overview=await api('/overview');
    if(state.page==='customers')await loadCustomers();
    toast('Đã ghi nhận duyệt gói '+r.action_code+' trong phiên làm việc.');
    profile(el.dataset.approve);
  });
  if(el.dataset.unapprove)await busy(el,async()=>{
    await api('/customers/'+encodeURIComponent(el.dataset.unapprove)+'/approve',{method:'DELETE'});
    state.overview=await api('/overview');
    if(state.page==='customers')await loadCustomers();
    toast('Đã bỏ trạng thái duyệt của khách hàng.');
    profile(el.dataset.unapprove);
  });
  if(el.hasAttribute('data-run-job'))await busy(el,async()=>{toast('Đang chạy dự báo và lưu kết quả…');const r=await post('/jobs?force='+el.dataset.runJob,{});renderJobs(await api('/jobs'));toast(r.existing?'Đã có tác vụ cho đúng tệp và mô hình này.':`Tác vụ: ${statusVI(r.job.status)}`);});
});
let searchTimer;
document.addEventListener('input',event=>{if(event.target.id==='customer-search'){state.customer.search=event.target.value;state.customer.page=1;clearTimeout(searchTimer);searchTimer=setTimeout(()=>{if(state.page==='customers')loadCustomers();},250);}});
document.addEventListener('change',async event=>{
  const el=event.target;
  if(el.id==='dataset-file'){const file=el.files[0];$('#chosen-file-name').textContent=file?file.name:'Chưa chọn tệp';$('#upload-form button[type=submit]').disabled=!file;$('#upload-error').hidden=true;}
  const key={'filter-action':'action','filter-risk':'risk','filter-contract':'contract','filter-approval':'approval','filter-sort':'sort','page-size':'page_size'}[el.id];
  if(key){state.customer[key]=key==='page_size'?Number(el.value):el.value;state.customer.page=1;await loadCustomers();}
});
document.addEventListener('toggle',event=>{if(event.target.id==='sensitivity-details'&&event.target.open)sensitivity();if(event.target.id==='objective-comparison'&&event.target.open)compareObjectives();},true);
$('#scenario-form').addEventListener('submit',async event=>{
  event.preventDefault();const form=event.target,submit=$('button[type=submit]',form),err=$('#scenario-error');if(submit.disabled)return;const orig=submit.textContent;submit.disabled=true;submit.textContent='Đang áp dụng…';err.hidden=true;
  try{const fields=new FormData(form),s={objective:fields.get('objective'),margin:Number(fields.get('margin'))/100,horizon_months:Number(fields.get('horizon_months')),budget:Number(fields.get('budget')),actions:state.overview.scenario.actions.map(a=>({code:a.code,...Object.fromEntries(['contact_cost','offer_cost','acceptance_rate','efficacy'].map(k=>[k,Number(fields.get(a.code+'_'+k))/(['acceptance_rate','efficacy'].includes(k)?100:1)]))}))};state.overview=await post('/scenario',s);$('#scenario-dialog').close();toast('Đã áp dụng kịch bản và tính lại kết quả.');await route();}catch(e){err.textContent=e.message;err.hidden=false;err.focus();}finally{submit.disabled=false;submit.textContent=orig;}
});
$('#campaign-form').addEventListener('submit',async event=>{
  event.preventDefault();const submit=$('button[type=submit]',event.target),err=$('#campaign-error');if(submit.disabled)return;const orig=submit.textContent;submit.disabled=true;submit.textContent='Đang lưu…';err.hidden=true;
  try{const result=await post('/campaigns',{...saveRequest,name:$('#campaign-name').value.trim()});state.newCampaign=result.id;state.selectedCampaign=result.id;$('#campaign-dialog').close();toast('Đã lưu 1 chiến dịch. Các chiến dịch trước vẫn được giữ trong lịch sử.');if(state.page==='campaigns')await route();else location.hash='#/campaigns';}catch(e){err.textContent=e.message;err.hidden=false;err.focus();}finally{submit.disabled=false;submit.textContent=orig;}
});
document.addEventListener('submit',async event=>{
  if(event.target.id!=='upload-form')return;
  event.preventDefault();
  const submit=$('button[type=submit]',event.target),err=$('#upload-error'),file=$('#dataset-file').files[0];
  if(!file||submit.disabled)return;
  const limit=state.overview.public_demo?1:8;
  if(file.size>limit*1024*1024){err.textContent=`Tệp quá lớn. Vui lòng chọn CSV không quá ${limit} MB.`;err.hidden=false;err.focus();return;}
  const orig=submit.innerHTML;submit.disabled=true;submit.textContent='Đang kiểm tra…';err.hidden=true;
  try{const body=new FormData();body.append('file',file);state.overview=await api('/dataset',{method:'POST',body});state.customer.page=1;toast('Đã kiểm tra và áp dụng dữ liệu mới.');await route();}catch(e){err.textContent=e.message;err.hidden=false;err.focus();}finally{submit.disabled=false;submit.innerHTML=orig;}
});
document.addEventListener('keydown',event=>{if(event.key==='Escape')closeMobile();});
new ResizeObserver(()=>requestAnimationFrame(resizeCharts)).observe($('.workspace'));
window.addEventListener('resize',()=>{if(!matchMedia('(max-width:900px)').matches)closeMobile();updateNavButton();});
$('#profile-dialog').addEventListener('close',disposeProfile);
window.addEventListener('hashchange',route);
paintIcons();updateThemeButton();updateNavButton();route();
