/* One actionable recommendation, with execution script first and explanations on demand. */
'use strict';
let activeProfile = null;
let profileLoadId = 0;

function disposeProfile() {
  profileLoadId += 1;
  activeProfile = null;
  state.charts = state.charts.filter(item => {
    if (!item.el.closest('#profile-dialog')) return true;
    Plotly.purge(item.el);
    return false;
  });
}

function profileComparison(detail) {
  const chosen = detail.recommendation.action_code;
  const individual = detail.individual_recommendation;
  return `<details class="card compact-details profile-section" id="profile-comparison">
    <summary>${icon('chart')} So sánh các gói (tham khảo) <span class="chevron">${icon('down')}</span></summary>
    <div class="card-body pb-0">
      <p class="form-hint">${chosen === 'A0'
        ? 'Kế hoạch hiện tại chưa phân bổ gói trả phí cho khách này.'
        : `Gói ${esc(chosen)} là gói đang được chọn trong kế hoạch ngân sách.`}
        Khi xét riêng khách và chưa áp trần ngân sách, gói có giá trị ròng cao nhất là ${esc(individual.action_code)}.
        Bảng này dùng để đối chiếu, không tự thay đổi gói đang chọn.</p>
      <dl class="comparison-facts"><div><dt>Giá trị quy đổi trong kỳ hạn</dt><dd>${money(detail.recommendation.proxy_value,2)}</dd></div>
        <div><dt>Ngưỡng rủi ro hòa vốn của gói đang chọn</dt><dd>${percent(detail.recommendation.breakeven_prob)}</dd></div></dl>
    </div>
    <div class="table-responsive"><table class="table">
      <caption class="visually-hidden">So sánh các gói hợp lệ của khách hàng</caption>
      <thead><tr><th>Gói</th><th class="num">Chi phí</th><th class="num">Lợi ích gộp</th><th class="num">Giá trị ròng</th></tr></thead>
      <tbody>${detail.options.map(row => `<tr class="${row.action_code === chosen ? 'selected-option' : ''}">
        <td>${badge(row.action_code)} ${row.action_code === chosen ? '<span class="tag tag-teal ms-1">Đang chọn</span>' : ''}
          <span class="row-note">${esc(row.action_name)}</span></td>
        <td class="num">${money(row.cost, 2)}</td><td class="num">${money(row.benefit, 2)}</td>
        <td class="num ${row.net_value >= 0 ? 'positive' : 'negative'}">${money(row.net_value, 2)}</td></tr>`).join('')}</tbody>
    </table></div>
  </details>`;
}

function profileRisk(detail) {
  return `<details class="card compact-details profile-section" id="profile-risk-details">
    <summary>${icon('chart')} Phân tích rủi ro chi tiết (SHAP) <span class="chevron">${icon('down')}</span></summary>
    <div class="card-body"><p class="form-hint">Biểu đồ cho biết từng yếu tố góp phần tăng (+) hoặc giảm (−) điểm rủi ro của mô hình trên hồ sơ này.
      Giá trị đóng góp (SHAP) nằm trong không gian log-odds, không phải phần trăm xác suất và không khẳng định nguyên nhân thực tế.</p>
      ${detail.shap.length ? `<div id="profile-risk-chart" class="chart chart-tall" data-label="Đóng góp của các yếu tố vào dự đoán rời bỏ; giá trị dương tăng điểm rủi ro, giá trị âm giảm điểm rủi ro"></div>`
        : '<p>Chưa có dữ liệu đóng góp của mô hình cho hồ sơ này. Các nhận xét phía trên dựa vào thông tin dịch vụ đang có.</p>'}
    </div>
  </details>`;
}

function formatAttrValue(key, value) {
  if (['MonthlyCharges', 'TotalCharges'].includes(key)) return money(value, 2);
  if (key === 'SeniorCitizen') return value ? 'Có' : 'Không';
  if (key === 'tenure') return `${number(value)} tháng`;
  return vi(value);
}

function profileAttributes(detail) {
  const c = detail.customer, labels = detail.feature_labels;
  const groups = [
    ['Hợp đồng & thanh toán', ['Contract', 'tenure', 'MonthlyCharges', 'TotalCharges', 'PaymentMethod', 'PaperlessBilling']],
    ['Dịch vụ đang dùng', ['InternetService', 'TechSupport', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'StreamingTV', 'StreamingMovies', 'PhoneService', 'MultipleLines']],
    ['Thông tin cá nhân', ['gender', 'SeniorCitizen', 'Partner', 'Dependents']],
  ];
  return `<details class="card compact-details profile-section"><summary>Thông tin hồ sơ khách hàng <span class="chevron">${icon('down')}</span></summary>
    <div class="card-body profile-groups">${groups.map(([title, keys]) => `
      <div class="profile-group"><h4>${esc(title)}</h4>
        <dl class="profile-attributes">${keys.filter(k => k in c).map(key => `<div>
          <dt>${esc(labels[key] || key)}</dt>
          <dd>${esc(formatAttrValue(key, c[key]))}</dd></div>`).join('')}</dl>
      </div>`).join('')}</div>
  </details>`;
}

async function profile(id) {
  disposeProfile();
  const request = profileLoadId;
  const dialog = $('#profile-dialog');
  $('#profile-content').innerHTML = `<header class="dialog-header"><h2>Hồ sơ ${esc(id)}</h2>
    <button class="btn btn-icon" data-close-dialog aria-label="Đóng hồ sơ">${icon('x')}</button></header>
    <div class="loading-shell"><div class="spinner-border" role="status" aria-label="Đang nạp hồ sơ"></div><p>Đang đọc hồ sơ và gói được chọn…</p></div>`;
  if (!dialog.open) dialog.showModal();
  try {
    const d = await api('/customers/' + encodeURIComponent(id));
    if (!dialog.open || request !== profileLoadId) return;
    activeProfile = d;
    const r = d.recommendation, a = d.advisory;
    const approved = d.approval?.version === d.version && d.approval?.action_code === r.action_code;
    const drivers = a.risk_drivers_vi.slice(0, 3).map(text => text
      .replace(/\s*\(SHAP [^)]+\)/g, '')
      .replace('Đẩy rủi ro tăng:', 'Đi kèm rủi ro cao hơn:')
      .replace('Yếu tố giữ chân:', 'Đi kèm rủi ro thấp hơn:'));
    $('#profile-content').innerHTML = `<header class="dialog-header"><div>
      <div class="eyebrow">HỒ SƠ KHÁCH HÀNG</div><h2>${esc(id)}</h2></div>
      <button class="btn btn-icon btn-ghost-secondary" data-close-dialog aria-label="Đóng hồ sơ">${icon('x')}</button></header>
      <div class="dialog-body">
        <div class="plan-caption">${icon('wallet')} ${objectiveLabel(d.plan.objective)} · Ngân sách ${money(d.plan.budget)}</div>
        <dl class="profile-summary">
          <div><dt>Rủi ro rời bỏ</dt><dd>${percent(r.churn_prob)}</dd></div>
          <div><dt>Sau gói được chọn (kỳ vọng)</dt><dd>${percent(r.churn_prob_after)}</dd></div>
          <div><dt>Giá trị ròng kỳ vọng</dt><dd class="${r.net_value < 0 ? 'negative' : 'positive'}">${money(r.net_value, 2)}</dd></div>
        </dl>
        <section class="profile-section chosen-package" aria-labelledby="chosen-package-title">
          <div class="chosen-package-heading"><div><div class="eyebrow">GÓI ĐƯỢC CHỌN</div>
            <h3 id="chosen-package-title">${esc(r.action_name)}</h3></div>${badge(r.action_code)}</div>
          <p class="form-hint">${r.action_code === 'A0'
            ? 'Chưa phân bổ gói trả phí cho khách này. Tiếp tục chăm sóc tiêu chuẩn.'
            : 'Gói này khớp với danh sách phân bổ và CSV của kế hoạch hiện tại.'}</p>
          <dl><div class="detail-row"><dt>Chi phí kỳ vọng</dt><dd>${money(r.cost, 2)}</dd></div>
            <div class="detail-row"><dt>Lợi ích gộp kỳ vọng</dt><dd>${money(r.benefit, 2)}</dd></div>
            <div class="detail-row"><dt>Kênh chăm sóc</dt><dd>${esc(a.service_channel)}</dd></div></dl>
          ${r.action_code !== 'A0' ? `<div class="d-flex flex-wrap align-items-center gap-2 mt-2">
            ${approved
              ? `<span class="tag tag-teal">${icon('check')} Đã duyệt gói ${esc(r.action_code)} trong phiên</span>
                 <button type="button" class="btn btn-outline-secondary btn-sm" data-unapprove="${esc(id)}">Bỏ duyệt</button>`
              : button(`Duyệt gói ${r.action_code}`, 'check', `data-approve="${esc(id)}" data-action="${esc(r.action_code)}" data-version="${d.version}"`, true)}
          </div>` : ''}
          <p class="form-hint mt-2 mb-0">Duyệt đánh dấu trong phiên làm việc (hiển thị trên danh sách và được ghi lại khi Lưu chiến dịch); thao tác này không tự gửi ưu đãi cho khách hàng.</p>
        </section>
        ${r.net_value < 0 ? '<div class="callout profile-section">Gói này có giá trị ròng âm cho riêng khách, được chọn để tăng số khách giữ thêm kỳ vọng. Tổng kế hoạch vẫn không âm.</div>' : ''}
        <section class="profile-section card" id="outreach" aria-label="Liên hệ khách hàng"></section>
        <section class="profile-section"><h3>Nhận định từ hồ sơ</h3>
          <p class="profile-assessment">${esc(a.assessment_summary)}</p>
          <ul class="note-list">${drivers.map(text => `<li>${esc(text)}</li>`).join('')}</ul>
        </section>
        <details class="card compact-details profile-section" id="call-details"><summary>${icon('target')} Dịch vụ gợi ý & kịch bản cuộc gọi <span class="chevron">${icon('down')}</span></summary>
          <div class="card-body"><p class="form-hint">Bản nháp dựa trên gói ${esc(r.action_code)} đang chọn. Nhân viên điều chỉnh theo chính sách và trao đổi thực tế.</p>
            <div class="advisory-script mb-3">${esc(a.call_script)}</div>
            ${a.extended_services.map(item => `<div class="callout mb-2"><strong>${esc(item.title)}</strong><br>${esc(item.description)}
              <div class="form-hint">${esc(item.precondition)}</div></div>`).join('')}
          </div>
        </details>
        ${profileComparison(d)}
        ${profileRisk(d)}
        ${profileAttributes(d)}
      </div>`;
    mountOutreach($('#outreach'), id, d);
    paintIcons($('#profile-content'));
    $('#profile-content [data-close-dialog]').focus();
  } catch (error) {
    if (request !== profileLoadId || !dialog.open) return;
    $('#profile-content').innerHTML = `<header class="dialog-header"><h2>Chưa mở được hồ sơ</h2>
      <button class="btn btn-icon" data-close-dialog aria-label="Đóng hồ sơ">${icon('x')}</button></header>
      <div class="dialog-body"><p role="alert">${esc(error.message)}</p></div>`;
  }
}

function drawProfileDetail(target) {
  if (!activeProfile || !target.open || target.dataset.drawn) return;
  const d = activeProfile;
  if (target.id === 'profile-risk-details' && d.shap.length) {
    target.dataset.drawn = 'true';
    const rows = d.shap.slice(0, 8);
    const maxAbs = Math.max(0.1, ...rows.map(r => Math.abs(r.shap_value)));
    chart('profile-risk-chart', [{type:'bar',orientation:'h', x:rows.map(row => row.shap_value),
      y:rows.map(row => `${d.feature_labels[row.feature] || row.feature}: ${formatAttrValue(row.feature, row.value)}`),
      text:rows.map(row => `${row.shap_value > 0 ? '+' : ''}${number(row.shap_value, 3)}`),
      textposition:'outside',cliponaxis:false,
      marker:{color:rows.map(row => row.shap_value > 0 ? '#b97484' : '#2d8b8b'),cornerradius:3},
      hovertemplate:'%{y}<br>SHAP: %{x:+.4f}<extra></extra>'}],
    {margin:{l:220,r:55,t:10,b:50},yaxis:{autorange:'reversed'},
      xaxis:{title:{text:'Đóng góp vào điểm mô hình (log-odds)',font:{size:10}},zeroline:true,zerolinecolor:'#93a4b9',range:[-maxAbs*1.3,maxAbs*1.3]}});
  }
}

document.addEventListener('toggle', event => {
  if (event.target.id === 'profile-risk-details') {
    drawProfileDetail(event.target);
    if (event.target.open) requestAnimationFrame(resizeCharts);
  }
}, true);
