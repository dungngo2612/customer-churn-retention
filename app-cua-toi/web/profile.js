/* One actionable recommendation, with explanations available on demand. */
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
    <summary>${icon('chart')} So sánh các gói <span class="chevron">${icon('down')}</span></summary>
    <div class="card-body">
      <p class="form-hint">${chosen === 'A0'
        ? 'Kế hoạch hiện tại chưa phân bổ gói trả phí cho khách này.'
        : `Gói ${esc(chosen)} là gói đang được chọn trong kế hoạch ngân sách.`}
        Khi xét riêng khách và chưa áp trần ngân sách, gói có giá trị ròng cao nhất là ${esc(individual.action_code)}.
        Bảng này dùng để đối chiếu, không tự thay đổi gói đang chọn.</p>
      <dl class="comparison-facts"><div><dt>Giá trị quy đổi trong kỳ hạn</dt><dd>${money(detail.recommendation.proxy_value,2)}</dd></div>
        <div><dt>Ngưỡng rủi ro hòa vốn của gói đang chọn</dt><dd>${percent(detail.recommendation.breakeven_prob)}</dd></div></dl>
      <div id="profile-action-chart" class="chart" data-label="Giá trị ròng kỳ vọng của các gói hợp lệ; số liệu trong bảng ngay bên dưới"></div>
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
    <summary>${icon('chart')} Xem phân tích rủi ro chi tiết <span class="chevron">${icon('down')}</span></summary>
    <div class="card-body"><p class="form-hint">Biểu đồ cho biết từng yếu tố góp phần tăng hoặc giảm điểm rủi ro của mô hình trên hồ sơ này.
      Giá trị đóng góp (SHAP) không phải phần trăm xác suất và không khẳng định nguyên nhân thực tế.</p>
      ${detail.shap.length ? `<div id="profile-risk-chart" class="chart chart-tall" data-label="Đóng góp của các yếu tố vào dự đoán rời bỏ; giá trị dương tăng điểm rủi ro, giá trị âm giảm điểm rủi ro"></div>
      <div class="table-responsive"><table class="table"><caption class="visually-hidden">Đóng góp mô hình trên hồ sơ này</caption>
        <thead><tr><th>Yếu tố</th><th>Giá trị trong hồ sơ</th><th class="num">Đóng góp</th></tr></thead>
        <tbody>${detail.shap.slice(0, 10).map(row => `<tr><td>${esc(detail.feature_labels[row.feature] || row.feature)}</td>
          <td>${esc(vi(row.value))}</td><td class="num ${row.shap_value > 0 ? 'negative' : 'positive'}">${row.shap_value > 0 ? '+' : ''}${number(row.shap_value, 4)}</td></tr>`).join('')}</tbody>
      </table></div>` : '<p>Chưa có dữ liệu đóng góp của mô hình cho hồ sơ này. Các nhận xét phía trên dựa vào thông tin dịch vụ đang có.</p>'}
    </div>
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
    const r = d.recommendation, c = d.customer, a = d.advisory;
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
          ${r.action_code !== 'A0' ? button(approved ? `Đã duyệt gói ${r.action_code}` : `Duyệt gói ${r.action_code}`, 'check',
            `data-approve="${esc(id)}" data-action="${esc(r.action_code)}" data-version="${d.version}" ${approved ? 'disabled' : ''}`, true) : ''}
          <p class="form-hint mt-2 mb-0">Duyệt chỉ ghi nhận trong phiên làm việc, chưa gửi ưu đãi cho khách hàng. Lưu chiến dịch để giữ bản phân bổ.</p>
        </section>
        ${r.net_value < 0 ? '<div class="callout profile-section">Gói này có giá trị ròng âm cho riêng khách, được chọn để tăng số khách giữ thêm kỳ vọng. Tổng kế hoạch vẫn không âm.</div>' : ''}
        <section class="profile-section"><h3>Nhận định từ hồ sơ</h3>
          <p class="profile-assessment">${esc(a.assessment_summary)}</p>
          <ul class="note-list">${drivers.map(text => `<li>${esc(text)}</li>`).join('')}</ul>
        </section>
        <details class="card compact-details profile-section"><summary>Thông tin khách hàng <span class="chevron">${icon('down')}</span></summary>
          <dl class="profile-attributes">${Object.entries(c).map(([key, value]) => `<div>
            <dt>${esc(d.feature_labels[key] || ({customerID:'Mã khách hàng', Churn:'Đã rời bỏ'})[key] || key)}</dt>
            <dd>${esc(['MonthlyCharges', 'TotalCharges'].includes(key) ? money(value, 2) : key === 'SeniorCitizen' ? (value ? 'Có' : 'Không') : vi(value))}</dd></div>`).join('')}</dl>
        </details>
        ${profileComparison(d)}
        ${profileRisk(d)}
        <details class="card compact-details profile-section"><summary>Dịch vụ gợi ý <span class="chevron">${icon('down')}</span></summary>
          <div class="card-body"><p class="form-hint">Bản nháp dựa trên gói ${esc(r.action_code)} đang chọn. Nhân viên điều chỉnh theo chính sách và trao đổi thực tế.</p>
            ${a.extended_services.map(item => `<div class="callout mb-3"><strong>${esc(item.title)}</strong><br>${esc(item.description)}
              <div class="form-hint">${esc(item.precondition)}</div></div>`).join('')}
            <div class="advisory-script">${esc(a.call_script)}</div></div>
        </details>
      </div>`;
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
  if (target.id === 'profile-comparison') {
    target.dataset.drawn = 'true';
    chart('profile-action-chart', [{type:'bar', x:d.options.map(row => row.action_code), y:d.options.map(row => row.net_value),
      marker:{color:d.options.map(row => colors[row.action_code]), cornerradius:4}, width:.48,
      customdata:d.options.map(row => money(row.net_value, 2)), hovertemplate:'%{x}: %{customdata}<extra></extra>'}],
    {margin:{l:55,r:20,t:20,b:45}, yaxis:{title:{text:'Giá trị ròng kỳ vọng (USD)',font:{size:10}}}});
  } else if (target.id === 'profile-risk-details' && d.shap.length) {
    target.dataset.drawn = 'true';
    const rows = d.shap.slice(0, 8);
    chart('profile-risk-chart', [{type:'bar',orientation:'h', x:rows.map(row => row.shap_value),
      y:rows.map(row => d.feature_labels[row.feature] || row.feature),
      marker:{color:rows.map(row => row.shap_value > 0 ? '#b97484' : '#2d8b8b')},
      hovertemplate:'%{y}: %{x:.4f}<extra></extra>'}],
    {margin:{l:175,r:25,t:10,b:50},yaxis:{autorange:'reversed'},
      xaxis:{title:{text:'Đóng góp vào điểm mô hình',font:{size:10}},zeroline:true,zerolinecolor:'#93a4b9'}});
  }
}

document.addEventListener('toggle', event => {
  if (['profile-comparison', 'profile-risk-details'].includes(event.target.id)) {
    drawProfileDetail(event.target);
    if (event.target.open) requestAnimationFrame(resizeCharts);
  }
}, true);
