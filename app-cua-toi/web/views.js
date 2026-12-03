/* Main screens show the same budgeted plan. Extra analysis stays in disclosures. */
'use strict';
let importanceData = null;

function selectedCustomersURL() {
  return '#/customers?' + new URLSearchParams({page:1,page_size:10,search:'',action:'interventions',risk:'all',contract:'all',scope:'budgeted',folded:0});
}

function planCaption() {
  return `<div class="plan-caption">${icon('wallet')} ${objectiveLabel(state.overview.scenario.objective)} · Ngân sách ${money(state.overview.scenario.budget)}
    <a href="#/budget">Xem phân bổ ${icon('arrow')}</a></div>`;
}

function campaignTabs(active, count = '') {
  return `<nav class="tab-links" aria-label="Ngân sách và chiến dịch">
    <a href="#/budget" class="${active === 'budget' ? 'active' : ''}" ${active === 'budget' ? 'aria-current="page"' : ''}>Phân bổ ngân sách</a>
    <a href="#/campaigns" class="${active === 'campaigns' ? 'active' : ''}" ${active === 'campaigns' ? 'aria-current="page"' : ''}>Đã lưu ${count === '' ? '' : `<span class="tag tag-gray">${count}</span>`}</a>
  </nav>`;
}

function overview() {
  const o = state.overview, t = o.budgeted, rows = o.budget_breakdown;
  state.scope = 'budgeted';
  $('#main-content').innerHTML = header('Tổng quan giữ chân khách hàng',
    'Theo dõi khách được chọn, chi phí và giá trị kỳ vọng của kế hoạch hiện tại.',
    button('Tải báo cáo', 'download', 'data-report="budgeted"') + button('Xem kế hoạch', 'arrow', 'data-go="budget"', true)) +
    context() + planCaption() + `<div class="stats-grid">` +
    kpi('Khách đủ điều kiện', number(t.eligible), `Trong ${number(o.rows)} hồ sơ dữ liệu`, 'users', '<span class="tag tag-gray">Đang hoạt động</span>') +
    kpi('Được chọn giữ chân', number(t.selected), 'Đã phân bổ gói A1, A2 hoặc A3', 'target', `<span class="tag tag-blue">${percent(t.eligible ? t.selected/t.eligible : 0)} tệp</span>`) +
    kpi('Chi phí kỳ vọng', money(t.cost), `Bình quân ${money(t.selected ? t.cost/t.selected : 0,2)} / khách`, 'wallet') +
    kpi('Giá trị ròng kỳ vọng', money(t.net), `Lợi ích gộp ${money(t.benefit)}`, 'trend', `<span class="tag tag-teal">ROI ${percent(t.roi)}</span>`, true) + `</div>` +
    `<div class="chart-grid">` + card('Lợi ích và chi phí', 'Kết quả kỳ vọng của kế hoạch trong ngân sách.',
      `<div class="chart-shell"><div id="finance-chart" class="chart" data-label="Lợi ích gộp, chi phí và giá trị ròng kỳ vọng của kế hoạch hiện tại"></div></div>
      <dl class="chart-values"><div><dt>Lợi ích gộp</dt><dd>${money(t.benefit,2)}</dd></div>
        <div><dt>Chi phí</dt><dd>${money(t.cost,2)}</dd></div><div><dt>Giá trị ròng</dt><dd class="positive">${money(t.net,2)}</dd></div></dl>`, '<span class="tag tag-teal">Trong ngân sách</span>') +
    card('Phân bổ gói giữ chân', 'Mỗi khách được chọn tối đa một gói.',
      `<div class="chart-shell"><div id="allocation-chart" class="chart" data-label="Số khách được phân bổ theo từng gói; số liệu đầy đủ trong chú thích"></div></div>
      <div class="card-body pt-0"><ul class="package-legend">${rows.map(row => `<li><span class="legend-label"><span class="legend-dot" style="background:${colors[row.code]}"></span>
        ${badge(row.code)} ${esc(row.code === 'A0' ? 'Chưa chọn gói trả phí' : row.name)}</span><strong>${number(row.count)}</strong></li>`).join('')}</ul></div>`) + `</div>` +
    card('Kết quả theo gói', 'Cùng kế hoạch với danh sách khách hàng và CSV xuất ra.', packageTable(rows,t.eligible), '', 'section-gap') +
    `<details class="card compact-details section-gap" id="economics-details"><summary>${icon('chart')} Phân tích kinh tế mở rộng
      <span class="chevron">${icon('down')}</span></summary><div class="card-body">
      <h3 class="section-headline">So sánh hiệu quả các gói trong kế hoạch</h3><div id="package-economics-chart" class="chart"></div>
      <h3 class="section-headline mt-4">Đối chiếu trước và sau phân bổ ngân sách</h3>
      <p class="form-hint">Cột tham khảo chọn gói có giá trị ròng cao nhất cho từng khách khi chưa áp trần ngân sách. Chỉ kế hoạch hiện tại được dùng cho danh sách, phê duyệt và chiến dịch.</p>
      <div class="table-responsive"><table class="table"><caption class="visually-hidden">Đối chiếu phạm vi mô phỏng</caption>
        <thead><tr><th>Chỉ số</th><th class="num">Tham khảo trước phân bổ</th><th class="num">Kế hoạch hiện tại</th></tr></thead>
        <tbody>${[['Khách được đề xuất giữ chân','selected',number],['Chi phí kỳ vọng','cost',money],['Giá trị ròng kỳ vọng','net',money]].map(([label,key,format]) =>
          `<tr><td>${label}</td><td class="num">${format(o.unrestricted[key])}</td><td class="num">${format(t[key])}</td></tr>`).join('')}</tbody>
      </table></div><div class="mt-3">${button('Tải báo cáo tham khảo', 'download', 'data-report="unrestricted"')}</div>
    </div></details>` + formulas();
  chart('finance-chart', [{type:'bar',orientation:'h',y:['Lợi ích gộp','Chi phí','Giá trị ròng'],x:[t.benefit,-t.cost,t.net],
    marker:{color:['#628bbb','#93a4b9','#2d8b8b'],cornerradius:4},width:.52,
    customdata:[t.benefit,-t.cost,t.net].map(value => money(value,2)),hovertemplate:'%{y}: %{customdata}<extra></extra>'}],
  {margin:{l:105,r:25,t:20,b:42},xaxis:{title:{text:'USD',font:{size:10}},zeroline:true,zerolinecolor:'#93a4b9'},yaxis:{autorange:'reversed'}});
  if (t.eligible) chart('allocation-chart', [{type:'pie',hole:.78,values:rows.map(row => row.count),labels:rows.map(row => row.code),
    sort:false,direction:'clockwise',textinfo:'none',marker:{colors:rows.map(row => colors[row.code]),line:{width:2,color:'rgba(0,0,0,0)'}},
    customdata:rows.map(row => `${row.code === 'A0' ? 'Chưa chọn gói trả phí' : row.name} · ${number(row.count)} khách`),
    hovertemplate:'%{customdata}<br>%{percent}<extra></extra>'}],
  {margin:{l:20,r:20,t:15,b:15},annotations:[{text:`<b>${number(t.eligible)}</b><br><span style="font-size:10px">Khách đủ điều kiện</span>`,showarrow:false,x:.5,y:.5,font:{size:22}}]});
  else $('#allocation-chart').innerHTML = empty('Chưa có khách đủ điều kiện', 'Cần khách chưa rời bỏ và đã sử dụng dịch vụ hơn 0 tháng.');
}

async function customers(token) {
  // The operational list and its drawer always use the same budgeted plan.
  state.customer.scope = 'budgeted';
  $('#main-content').innerHTML = header('Danh sách khách hàng',
    'Tra cứu khách đủ điều kiện giữ chân, gồm cả khách đã và chưa được chọn trong kế hoạch.', button('Xuất danh sách đã lọc','download','id="export-customers"')) +
    context() + planCaption() + `<section class="card">${customerFilters()}
      <header class="card-header"><div><h2 class="card-title">Kết quả tra cứu khách hàng</h2>
        <p class="card-description" id="list-count">Đang nạp danh sách…</p></div>
        <button class="btn btn-outline-secondary" id="fold-list" aria-expanded="${!state.folded}" aria-controls="customer-results">
          ${icon('users')}${state.folded ? 'Mở danh sách' : 'Thu gọn danh sách'}</button></header>
      <div id="customer-results" ${state.folded ? 'hidden' : ''}></div>
      <div id="customer-list-error" class="form-error m-3" hidden role="alert"></div>
    </section><p class="form-hint mt-3">Lọc “Được chọn giữ chân” để xem khách có gói A1, A2 hoặc A3; “Chưa được chọn” là nhóm A0. Gói và số tiền luôn theo kế hoạch ngân sách hiện tại.</p>`;
  await loadCustomers(token);
}

async function analysis(token) {
  const d = await api('/analysis');
  if (token !== state.render) return;
  importanceData = d;
  const groupNames = {Contract:'hợp đồng',InternetService:'dịch vụ Internet',TechSupport:'hỗ trợ kỹ thuật',PaymentMethod:'thanh toán'};
  $('#main-content').innerHTML = header('Hiểu rủi ro rời bỏ', 'Xem nhóm khách có tỷ lệ rời bỏ cao và đối chiếu với mô hình dự báo.') + context() +
    `<div class="stats-grid">` + kpi('Tổng hồ sơ',number(d.rows),'Toàn bộ dữ liệu đã nạp','users') +
    kpi('Đã rời bỏ trong dữ liệu',number(d.observed_churn),'Theo nhãn rời bỏ đã ghi nhận','target') +
    kpi('Tỷ lệ rời bỏ quan sát',percent(d.observed_rate),'Thống kê từ tập dữ liệu hiện tại','chart') +
    kpi('Cước tháng bình quân',money(d.monthly_mean,2),`Thời gian sử dụng TB ${number(d.tenure_mean,1)} tháng`,'wallet') + `</div>
    <div class="info-strip section-gap">${icon('info')}<p>Các biểu đồ dưới đây mô tả những gì đã ghi nhận trong dữ liệu. Nhân viên cần kiểm tra từng hồ sơ trước khi kết luận lý do rời bỏ.</p></div>
    <div class="equal-grid">` + Object.entries(d.groups).map(([key,rows]) => card('Rời bỏ theo '+groupNames[key],
      'Tỷ lệ đã rời bỏ trong từng nhóm.', `<div class="chart-shell"><div id="analysis-${key}" class="chart"></div></div>
      <div class="card-footer">${rows.map(row => `${esc(vi(row.group))}: <strong>${percent(row.mean)}</strong> (${number(row.count)} hồ sơ)`).join(' · ')}</div>`)).join('') + `</div>
    <details class="card compact-details section-gap" id="model-details"><summary>${icon('chart')} Phân tích mô hình: yếu tố quan trọng
      <span class="chevron">${icon('down')}</span></summary><div class="card-body">
      <p class="form-hint">Phần này giúp tìm hiểu mô hình đang dựa nhiều vào yếu tố nào trên toàn bộ dữ liệu. Muốn xem lý do dự đoán của riêng một khách, hãy mở hồ sơ khách đó.</p>
      ${d.importance.length ? `<div id="importance-chart" class="chart chart-tall"></div><div class="table-responsive"><table class="table">
        <caption class="visually-hidden">Độ quan trọng của các đặc trưng</caption><thead><tr><th>Yếu tố</th><th class="num">Độ quan trọng</th></tr></thead>
        <tbody>${d.importance.map(row => `<tr><td>${esc(d.feature_labels[row.feature] || row.feature)}</td><td class="num">${number(row.importance,3)}</td></tr>`).join('')}</tbody>
      </table></div>` : '<p>Chưa có dữ liệu độ quan trọng cho mô hình này.</p>'}</div></details>`;
  Object.entries(d.groups).forEach(([key,rows]) => chart('analysis-'+key, [{type:'bar',x:rows.map(row => vi(row.group)),y:rows.map(row => row.mean*100),
    marker:{color:rows.map((_,index) => ['#2d8b8b','#628bbb','#8ec4c9','#93a4b9'][index%4]),cornerradius:4},
    text:rows.map(row => percent(row.mean)),textposition:'outside',cliponaxis:false,width:.4,
    customdata:rows.map(row => `${percent(row.mean)} · ${number(row.count)} hồ sơ`),hovertemplate:'%{x}<br>%{customdata}<extra></extra>'}],
  {margin:{l:45,r:20,t:30,b:key === 'PaymentMethod' ? 78 : 55},
    yaxis:{ticksuffix:'%',range:[0,Math.min(100,Math.max(10,...rows.map(row => row.mean*100))*1.23)]},xaxis:{tickfont:{size:10}}}));
}

async function budget(token) {
  const o = state.overview, t = o.budgeted, s = o.scenario;
  $('#main-content').innerHTML = header('Phân bổ ngân sách giữ chân',
    'Chọn khách và gói giữ chân trong giới hạn ngân sách đang áp dụng.', button('Lưu chiến dịch','save','data-save-campaign',true)) +
    context() + campaignTabs('budget') +
    card('Mục tiêu kế hoạch: ' + objectiveLabel(s.objective),
      'Hai chế độ đều dùng ILP, cùng ngân sách và giả định. Đổi mục tiêu trong Kịch bản kinh tế hoặc bảng so sánh bên dưới.',
      `<details class="compact-details" id="objective-comparison"><summary>${icon('chart')} So sánh hai chế độ ILP <span class="chevron">${icon('down')}</span></summary>
       <div id="objective-results" class="card-body">Mở để tính hai kế hoạch cùng điều kiện.</div></details>`,
      button('Đổi mục tiêu','sliders','data-open-scenario'), 'section-gap') + `<div class="stats-grid">` +
    kpi('Được chọn giữ chân',number(t.selected),`${number(t.eligible)} khách đủ điều kiện`,'users') +
    kpi('Chi phí kế hoạch',money(t.cost),'Tổng chi phí kỳ vọng','wallet') +
    kpi('Giá trị ròng kỳ vọng',money(t.net),`Lợi ích gộp ${money(t.benefit)}`,'trend','',true) +
    kpi('Giữ thêm kỳ vọng',number(t.expected_retained,2) + ' khách',`Σ(p trước − p sau) · ROI ${percent(t.roi)}`,'chart') + `</div><div class="budget-hero">` +
    card('Ngân sách đang áp dụng','Chi phí kỳ vọng của các gói được chọn.', `<div class="card-body">
      <div class="budget-amount">${money(t.cost)} <small>/ ${money(s.budget)}</small></div>
      <div class="budget-meter" role="meter" aria-label="Ngân sách đã phân bổ" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${s.budget ? Math.min(100,t.cost/s.budget*100).toFixed(1) : 0}">
        <span style="width:${s.budget ? Math.min(100,t.cost/s.budget*100) : 0}%"></span></div>
      <dl><div class="detail-row"><dt>Ngân sách còn lại</dt><dd>${money(Math.max(0,s.budget-t.cost),2)}</dd></div>
        <div class="detail-row"><dt>Tỷ lệ sử dụng</dt><dd>${percent(s.budget ? t.cost/s.budget : 0)}</dd></div></dl>
      ${button('Điều chỉnh kịch bản','sliders','data-open-scenario')}</div>`) +
    card('Phương án theo gói',`ILP (HiGHS) · ${objectiveLabel(s.objective)}. Mỗi khách tối đa một gói; A0 là chưa chọn gói trả phí.`,packageTable(o.budget_breakdown,t.eligible),
      `<span class="tag tag-teal">${optimizationLabel(o.optimization)}</span>`) + `</div>` +
    `<details class="card compact-details section-gap" id="budget-preview"><summary>${icon('users')} Xem nhanh khách được chọn giữ chân
      <span class="tag tag-teal">${number(t.selected)} khách</span><span class="chevron">${icon('down')}</span></summary>
      <div class="card-body"><p class="form-hint mb-0">${t.selected ? `Hiển thị ${Math.min(10,t.selected)} khách đầu tiên của kế hoạch. Tìm kiếm, lọc và xem toàn bộ danh sách tại trang Khách hàng.` : 'Chưa có khách được chọn trong kế hoạch hiện tại.'}</p></div>
      ${t.selected ? customerTable(o.priority) : ''}</details>
    <div class="budget-customer-link"><span>${number(t.selected)} khách được chọn trong kế hoạch hiện tại</span>
      <a class="btn btn-outline-secondary" href="${selectedCustomersURL()}">Xem toàn bộ khách được chọn ${icon('arrow')}</a></div>` +
    `<details class="card compact-details section-gap" id="sensitivity-details"><summary>${icon('chart')} Kiểm tra kế hoạch khi biên lợi nhuận thay đổi
      <span class="chevron">${icon('down')}</span></summary><div class="card-body">
      <p class="form-hint">Nếu lợi nhuận trên doanh thu thấp hơn dự kiến, kế hoạch giữ chân còn hiệu quả không?
        Bảng dưới tính lại phương án ở từng mức biên lợi nhuận, giữ nguyên ngân sách ${money(s.budget)}, kỳ hạn ${s.horizon_months} tháng và tham số gói.
        Đây là các kịch bản tham khảo, chưa thay đổi kế hoạch đang áp dụng.</p><div id="sensitivity-results"></div>
    </div></details>` + formulas();
}

async function compareObjectives() {
  const target = $('#objective-results');
  if (!target || target.dataset.loaded) return;
  target.dataset.loaded = 'true';
  target.innerHTML = '<p role="status">Đang giải hai kế hoạch ILP…</p>';
  try {
    const data = await api('/objectives/compare');
    if (!target.isConnected) return;
    if (data.version !== state.overview.version) throw new Error('Kịch bản đã đổi. Tải lại trang để so sánh cùng phiên bản.');
    target.innerHTML = `<p class="form-hint">“Được chăm sóc” là số người nhận gói. “Giữ thêm kỳ vọng” = tổng mức giảm xác suất rời bỏ, có thể là số thập phân; chưa phải kết quả thực tế.
      Chế độ giữ khách cho phép một số gói âm riêng lẻ nhưng tổng giá trị ròng kế hoạch không âm. Xem so sánh chưa thay đổi kế hoạch. Chế độ giữ khách chấp nhận MIP gap tối đa 0,1% để giới hạn thời gian giải; sai số thực tế ghi trong bảng.</p>
      <div class="table-responsive"><table class="table"><caption class="visually-hidden">Hai mục tiêu ILP cùng ngân sách và giả định</caption>
      <thead><tr><th>Chỉ số</th>${data.items.map(item=>`<th>${objectiveLabel(item.objective)} ${item.objective===data.active?'<span class="tag tag-teal">Đang áp dụng</span>':''}</th>`).join('')}</tr></thead>
      <tbody>${[['Chi phí kỳ vọng','cost',money],['Giá trị ròng kỳ vọng','net',money],['ROI kỳ vọng','roi',percent],['Khách được chăm sóc','selected',number],['Khách giữ thêm kỳ vọng','expected_retained',v=>number(v,3)]].map(([label,key,format])=>
        `<tr><th scope="row">${label}</th>${data.items.map(item=>`<td>${format(item[key])}</td>`).join('')}</tr>`).join('')}
      <tr><th scope="row">Chứng nhận bộ giải</th>${data.items.map(item=>`<td>${optimizationLabel(item.optimization)}</td>`).join('')}</tr>
      ${['A1','A2','A3'].map(code=>`<tr><th scope="row">Khách gói ${code}</th>${data.items.map(item=>`<td>${number(item.breakdown.find(row=>row.code===code).count)}</td>`).join('')}</tr>`).join('')}
      <tr><th scope="row">Chọn kế hoạch</th>${data.items.map(item=>`<td>${item.objective===data.active?'<span class="tag tag-teal">Đang dùng</span>':button('Áp dụng chế độ này','check',`data-apply-objective="${item.objective}"`)}</td>`).join('')}</tr>
      </tbody></table></div>`;
  } catch(error) {
    if (target.isConnected) { target.dataset.loaded = ''; target.innerHTML = `<p role="alert">${esc(error.message)}</p><p class="form-hint">Đóng rồi mở lại mục này để thử lại. Kế hoạch đang dùng chưa thay đổi.</p>`; }
  }
}

async function sensitivity() {
  const target = $('#sensitivity-results');
  if (!target || target.dataset.loaded) return;
  target.dataset.loaded = 'true';
  target.innerHTML = 'Đang tính các kịch bản tham khảo…';
  try {
    const response = await api('/sensitivity?scope=budgeted');
    if (!target.isConnected) return;
    const data = response.items;
    target.innerHTML = `<div id="sensitivity-chart" class="chart" data-label="Giá trị ròng và chi phí kế hoạch ở các biên lợi nhuận; số liệu trong bảng bên dưới"></div>
      <div class="table-responsive"><table class="table"><caption class="visually-hidden">Kết quả các kịch bản biên lợi nhuận cùng ngân sách</caption>
        <thead><tr><th>Biên lợi nhuận</th><th class="num">Khách được đề xuất giữ chân</th><th class="num">Chi phí kỳ vọng</th><th class="num">Lợi ích gộp</th><th class="num">Giá trị ròng</th></tr></thead>
        <tbody>${data.map(row => `<tr class="${Math.abs(row.margin-response.current_margin)<1e-9 ? 'selected-option' : ''}">
          <td>${percent(row.margin,1)} ${Math.abs(row.margin-response.current_margin)<1e-9 ? '<span class="tag tag-teal">Đang áp dụng</span>' : ''}</td>
          <td class="num">${number(row.n_intervened)}</td><td class="num">${money(row.total_cost)}</td>
          <td class="num">${money(row.total_benefit)}</td><td class="num positive">${money(row.total_net_value)}</td></tr>`).join('')}</tbody>
      </table></div><details class="mt-3"><summary class="form-hint">Xem cơ cấu gói ở từng kịch bản</summary><div id="sensitivity-mix-chart" class="chart mt-3"></div></details>`;
    chart('sensitivity-chart', [
      {name:'Giá trị ròng kỳ vọng',type:'scatter',mode:'lines+markers',x:data.map(row => row.margin*100),y:data.map(row => row.total_net_value),line:{color:'#2d8b8b',width:3},marker:{size:7},customdata:data.map(row => money(row.total_net_value,2)),hovertemplate:'Biên %{x}%<br>Giá trị ròng: %{customdata}<extra></extra>'},
      {name:'Chi phí kỳ vọng',type:'scatter',mode:'lines+markers',x:data.map(row => row.margin*100),y:data.map(row => row.total_cost),line:{color:'#93a4b9',width:2,dash:'dot'},marker:{size:5},customdata:data.map(row => money(row.total_cost,2)),hovertemplate:'Biên %{x}%<br>Chi phí: %{customdata}<extra></extra>'}],
    {showlegend:true,legend:{orientation:'h',y:1.18,x:0},margin:{l:60,r:20,t:45,b:50},xaxis:{title:{text:'Biên lợi nhuận (%)',font:{size:10}},ticksuffix:'%'},yaxis:{title:{text:'USD',font:{size:10}}}});
    target.dataset.mix = JSON.stringify(data);
  } catch (error) {
    target.textContent = error.message;
    delete target.dataset.loaded;
  }
}

async function campaigns(token) {
  const list = await api('/campaigns');
  if (token !== state.render) return;
  $('#main-content').innerHTML = header('Chiến dịch đã lưu', 'Mở lại bản phân bổ đã lưu, đối chiếu kết quả hoặc xuất danh sách khách hàng.',
    button('Lưu kế hoạch hiện tại','save','data-save-campaign',true)) + campaignTabs('campaigns',list.length) +
    card('Lịch sử chiến dịch', 'Các chiến dịch cũ được giữ nguyên khi bạn đổi dữ liệu hoặc kịch bản.', list.length ?
      `<div class="table-responsive"><table class="table"><caption class="visually-hidden">Các chiến dịch đã lưu trên máy</caption>
        <thead><tr><th>Chiến dịch</th><th>Ngày lưu</th><th class="num">Ngân sách</th><th>Trạng thái</th><th></th></tr></thead>
        <tbody>${list.map(item => `<tr class="${item.id === state.newCampaign ? 'campaign-highlight' : ''}">
          <td class="history-name"><button class="btn btn-link text-start" data-campaign="${esc(item.id)}">${esc(item.name)}</button>
            ${item.id === state.newCampaign ? '<span class="tag tag-teal ms-2">Vừa lưu</span>' : ''}<span class="row-note">${esc(item.dataset)}</span></td>
          <td class="text-nowrap">${date(item.created_at)}</td><td class="num">${money(item.budget)}</td>
          <td><span class="tag ${item.status === 'EXPORTED' ? 'tag-blue' : 'tag-teal'}">${esc(statusVI(item.status))}</span></td>
          <td><button class="btn btn-outline-secondary" data-campaign="${esc(item.id)}">Mở</button></td></tr>`).join('')}</tbody>
      </table></div>` : empty('Chưa có chiến dịch đã lưu', 'Mở tab Phân bổ ngân sách để chuẩn bị kế hoạch đầu tiên.'), '', 'section-gap') + '<div id="campaign-detail"></div>';
  const selected = state.selectedCampaign || state.newCampaign;
  if (selected && list.some(item => item.id === selected)) await campaignDetail(selected,1,token);
}

async function dataPage(token) {
  const o = state.overview;
  $('#main-content').innerHTML = header('Dữ liệu & thiết lập', 'Quản lý nguồn dữ liệu, kịch bản và các lần chạy dự báo trên máy.') +
    `<div class="equal-grid">` + card('Dữ liệu đang dùng','Thông tin nguồn đang được dùng cho kế hoạch hiện tại.',
    `<div class="card-body"><dl><div class="detail-row"><dt>Tệp dữ liệu</dt><dd>${esc(o.dataset)}</dd></div>
      <div class="detail-row"><dt>Tổng hồ sơ</dt><dd>${number(o.rows)}</dd></div>
      <div class="detail-row"><dt>Đủ điều kiện giữ chân</dt><dd>${number(o.budgeted.eligible)}</dd></div>
      <div class="detail-row"><dt>Mô hình đang dùng</dt><dd>${esc(o.model_version)}</dd></div></dl>
      <form id="upload-form"><label class="form-label" for="dataset-file">Thay dữ liệu bằng CSV mới</label>
        <input class="visually-hidden" tabindex="-1" id="dataset-file" name="file" type="file" accept=".csv,text/csv" required aria-describedby="file-hint">
        <div class="file-picker">${button('Chọn tệp CSV','file','type="button" id="choose-dataset"')}
          <span id="chosen-file-name" class="form-hint" role="status">Chưa chọn tệp</span></div>
        <p class="form-hint mt-2" id="file-hint">Tối đa 8 MB, cùng cấu trúc với dữ liệu hiện tại. App kiểm tra tệp, dùng mô hình hiện có dự báo rồi tính lại kế hoạch. Chiến dịch đã lưu vẫn được giữ.</p>
        ${button('Kiểm tra và áp dụng dữ liệu','upload','type="submit" disabled',true)}
        <div id="upload-error" class="form-error" role="alert" hidden></div></form></div>`) +
    card('Kịch bản đang áp dụng','Các tham số này được giữ khi bạn tắt và mở lại app.',
    `<div class="card-body"><dl><div class="detail-row"><dt>Biên lợi nhuận</dt><dd>${percent(o.scenario.margin)}</dd></div>
      <div class="detail-row"><dt>Kỳ hạn</dt><dd>${o.scenario.horizon_months} tháng</dd></div>
      <div class="detail-row"><dt>Ngân sách</dt><dd>${money(o.scenario.budget)}</dd></div>
      <div class="detail-row"><dt>Phiên bản giao diện</dt><dd>demo-06_04 · Ocean Depths (ILP)</dd></div></dl>
      ${button('Sửa kịch bản','sliders','data-open-scenario')}
      <p class="form-hint mt-3">Tỷ lệ chấp nhận và hiệu quả gói là giả định mô phỏng. Các chiến dịch đã lưu giữ nguyên kết quả của lần lưu đó.</p></div>`) + `</div>` +
    card('Lịch sử chạy dự báo','Lưu kết quả dự báo theo từng lần xử lý dữ liệu.',
    `<div class="card-body"><p class="form-hint">Cùng tệp và mô hình sẽ dùng lại lần chạy đã có. Chọn “Chạy lại” nếu cần một lần xử lý mới.</p>
      <div class="d-flex flex-wrap gap-2">${button('Chạy và lưu dự báo','chart','data-run-job="false"',true)}${button('Chạy lại','history','data-run-job="true"')}</div></div><div id="jobs-list"></div>`, '', 'section-gap') + formulas();
  const jobs = await api('/jobs');
  if (token === state.render) renderJobs(jobs);
}

document.addEventListener('toggle', event => {
  const target = event.target;
  if (!target.open) return;
  if (target.id === 'economics-details' && !target.dataset.drawn) {
    target.dataset.drawn = 'true';
    const rows = state.overview.budget_breakdown.filter(row => row.code !== 'A0');
    chart('package-economics-chart', ['cost','net'].map((key,index) => ({name:index ? 'Giá trị ròng kỳ vọng' : 'Chi phí kỳ vọng',type:'bar',
      x:rows.map(row => row.code),y:rows.map(row => row[key]),marker:{color:index ? '#2d8b8b' : '#93a4b9',cornerradius:3},
      customdata:rows.map(row => money(row[key],2)),hovertemplate:'%{x}: %{customdata}<extra></extra>'})),
    {barmode:'group',showlegend:true,legend:{orientation:'h',y:1.15,x:0},margin:{l:55,r:20,t:40,b:40},yaxis:{title:{text:'USD',font:{size:10}}}});
  } else if (target.id === 'model-details' && !target.dataset.drawn && importanceData?.importance.length) {
    target.dataset.drawn = 'true';
    const data = importanceData;
    chart('importance-chart', [{type:'bar',orientation:'h',x:data.importance.map(row => row.importance),
      y:data.importance.map(row => data.feature_labels[row.feature] || row.feature),marker:{color:'#2d8b8b'},hovertemplate:'%{y}: %{x:.3f}<extra></extra>'}],
    {margin:{l:175,r:25,t:10,b:45},yaxis:{autorange:'reversed'},xaxis:{title:{text:'Độ quan trọng',font:{size:10}}}});
  } else if (target.closest('#sensitivity-results') && !target.dataset.drawn && $('#sensitivity-results').dataset.mix) {
    target.dataset.drawn = 'true';
    const rows = JSON.parse($('#sensitivity-results').dataset.mix);
    chart('sensitivity-mix-chart', ['A1','A2','A3'].map(code => ({name:code,type:'bar',x:rows.map(row => percent(row.margin)),
      y:rows.map(row => row['n_'+code]),marker:{color:colors[code]},hovertemplate:'%{x}: %{y} khách<extra></extra>'})),
    {barmode:'stack',showlegend:true,legend:{orientation:'h',y:1.15,x:0},margin:{l:55,r:20,t:35,b:45},yaxis:{title:{text:'Khách được chọn',font:{size:10}}}});
  }
  requestAnimationFrame(resizeCharts);
}, true);
