function mountOutreach(root, id, detail) {
  const code = detail.recommendation.action_code;
  const channels = {email:'Email', message:'Tin nhắn', phone:'Điện thoại'};
  const statuses = {waiting:'Đã liên hệ, chờ phản hồi', accepted:'Đồng ý nhận gói',
    declined:'Từ chối', callback:'Hẹn gọi lại', unreachable:'Không liên lạc được'};
  const [subject, offer] = {
    A0:['Hỗ trợ sử dụng dịch vụ','Quý khách cần hỗ trợ gì trong quá trình sử dụng dịch vụ?'],
    A1:['Hỗ trợ kỹ thuật và bảo mật','Chúng tôi có thể kiểm tra kết nối và tư vấn bảo mật trực tuyến cho Quý khách.'],
    A2:['Tư vấn hợp đồng và thanh toán','Chúng tôi có thể tư vấn kỳ hạn hợp đồng và hướng dẫn thanh toán tự động để Quý khách chủ động hơn khi đóng cước.'],
    A3:['Ưu đãi khi gia hạn dịch vụ','Quý khách có muốn tìm hiểu ưu đãi giảm cước khi chuyển sang hợp đồng dài hạn không?']
  }[code];
  const extra = Number(detail.customer.tenure) <= 6
    ? 'Chúng tôi cũng sẵn lòng giải đáp thắc mắc về hóa đơn trong những tháng đầu sử dụng.' : '';
  const drafts = {
    email:['Kính chào Quý khách,','Cảm ơn Quý khách đã sử dụng dịch vụ của chúng tôi.',
      offer, extra,'Quý khách vui lòng phản hồi email này nếu cần tư vấn thêm.','Trân trọng,\nBộ phận Chăm sóc khách hàng'].filter(Boolean).join('\n\n'),
    message:'Xin chào Quý khách! '+offer+' Vui lòng phản hồi nếu Quý khách cần hỗ trợ. Cảm ơn Quý khách!'
  };
  const endpoint = '/customers/'+encodeURIComponent(id)+'/contacts';
  const options = obj => Object.entries(obj).map(([k,v])=>`<option value="${k}">${v}</option>`).join('');
  const date = value => new Date(value).toLocaleString('vi-VN',{dateStyle:'short',timeStyle:'short'});
  root.innerHTML = `<div class="card-body">
    <div class="d-flex flex-wrap gap-2 align-items-center justify-content-between mb-3">
      <h3 class="m-0">Liên hệ khách hàng</h3><span class="tag tag-teal" id="contact-status">Đang tải…</span>
    </div>
    <div id="next-call" class="form-hint mb-2" hidden></div>
    <div class="d-flex gap-2 flex-wrap">
      <button type="button" class="btn btn-primary btn-sm" data-mode="email">Soạn email</button>
      <button type="button" class="btn btn-sm" data-mode="message">Soạn tin nhắn</button>
      <button type="button" class="btn btn-sm" data-mode="phone">Kịch bản gọi</button>
    </div>
    <div id="compose" class="mt-3" hidden>
      <div id="mail-fields">
        <label class="form-label" for="test-mail">Email nhận thử</label>
        <input class="form-control mb-2" id="test-mail" type="email" autocomplete="off" placeholder="Nhập email của bạn" maxlength="254" required>
        <label class="form-label" for="mail-title">Tiêu đề</label>
        <input class="form-control mb-2" id="mail-title" maxlength="150" value="${esc(subject)}" required>
      </div>
      <label class="form-label" for="draft">Nội dung gợi ý · ${code}</label>
      <textarea class="form-control" id="draft" maxlength="1600" required></textarea>
      <div class="d-flex flex-wrap gap-2 mt-2">
        <button type="button" class="btn btn-primary btn-sm" id="gmail-open">Mở Gmail</button>
        <button type="button" class="btn btn-sm" id="copy-text">Sao chép</button>
        <button type="button" class="btn btn-sm" id="preview-text">Xem trước</button>
        <button type="button" class="btn btn-sm" id="close-compose">Thu gọn</button>
      </div>
      <div id="draft-preview" class="callout mt-2" style="white-space:pre-wrap;overflow-wrap:anywhere" hidden></div>
      <p class="form-hint" id="draft-hint"></p>
      <div role="status" id="draft-result"></div>
    </div>
    <details class="mt-3" id="feedback"><summary class="fw-semibold">Ghi nhận phản hồi</summary>
      <form class="mt-3">
        <div class="row g-2">
          <div class="col-sm-4"><label class="form-label" for="channel">Kênh</label>
          <select id="channel" class="form-select">${options(channels)}</select></div>
          <div class="col-sm-8"><label class="form-label" for="outcome">Kết quả · ${code}</label>
          <select id="outcome" class="form-select" required><option value="">Chọn kết quả</option>${options(statuses)}</select></div>
        </div>
        <label class="form-label mt-2" id="followup" hidden>Thời gian gọi lại
          <input type="datetime-local" class="form-control" id="callback-time"></label>
        <label class="form-label mt-2" for="feedback-note">Ghi chú</label>
        <textarea id="feedback-note" class="form-control" rows="2" maxlength="500" placeholder="Nhu cầu, nội dung cần trao đổi tiếp…"></textarea>
        <button class="btn btn-primary btn-sm mt-2" type="submit">Lưu phản hồi</button>
        <p class="form-hint">Lưu trên máy theo hồ sơ và tệp dữ liệu. Lịch hẹn không tự gửi thông báo.</p>
      </form>
    </details>
    <div role="status" id="contact-result" class="mt-2"></div>
    <details class="mt-2" id="contact-log"><summary class="fw-semibold">Lịch sử liên hệ</summary><div></div></details>
  </div>`;
  const get = selector => root.querySelector(selector);
  const draft=get('#draft'), mail=get('#test-mail'), title=get('#mail-title'), preview=get('#draft-preview');
  const channel=get('#channel'), outcome=get('#outcome'), when=get('#callback-time'), result=get('#contact-result');
  let mode, revision=0, requestId;
  if (code==='A0') outcome.querySelector('[value="accepted"]').remove();
  function clearPreview() {
    preview.hidden=true;
    get('#draft-result').textContent='';
  }
  get('#compose').oninput=clearPreview;
  get('#close-compose').onclick=()=>{get('#compose').hidden=true;};
  root.querySelectorAll('[data-mode]').forEach(btn=>btn.onclick=()=>{
    if (mode) drafts[mode]=draft.value;
    if (channel.value!==btn.dataset.mode) requestId=null;
    channel.value=btn.dataset.mode;
    if (channel.value==='phone') {
      get('#compose').hidden=true;
      const script=document.querySelector('#call-details');
      script.open=true;
      script.querySelector('summary').focus();
      script.scrollIntoView({block:'nearest'});
      return;
    }
    mode=channel.value;
    clearPreview();
    get('#compose').hidden=false;
    get('#mail-fields').hidden=get('#gmail-open').hidden=mode!=='email';
    draft.rows=mode==='email'?8:4;
    draft.value=drafts[mode];
    get('#draft-hint').textContent=mode==='email'
      ? 'Dùng địa chỉ thử nghiệm. Gmail sẽ mở bản nháp để bạn kiểm tra và tự bấm Gửi. Web không lưu email.'
      : 'Sao chép nội dung và dán vào Zalo hoặc ứng dụng nhắn tin của bạn.';
    (mode==='email'?mail:draft).focus();
  });
  get('#preview-text').onclick=()=>{
    preview.textContent=(mode==='email'?title.value+'\n\n':'')+draft.value;
    preview.hidden=!preview.hidden;
  };
  get('#copy-text').onclick=async()=>{
    try {
      await navigator.clipboard.writeText(draft.value);
      get('#draft-result').textContent='Đã sao chép nội dung.';
    } catch {
      draft.select();
      get('#draft-result').textContent='Nhấn Ctrl+C để sao chép phần đã chọn.';
    }
  };
  get('#gmail-open').onclick=()=>{
    if (!mail.reportValidity() || !title.reportValidity() || !draft.reportValidity()) return;
    const query=new URLSearchParams({view:'cm',fs:'1',to:mail.value,su:title.value,body:draft.value});
    window.open('https://mail.google.com/mail/?'+query,'_blank','noopener,noreferrer');
    get('#draft-result').textContent='Nếu Gmail không mở, hãy cho phép cửa sổ bật lên hoặc sao chép nội dung.';
  };
  function render(entries) {
    const latest=entries[0];
    get('#contact-status').textContent=latest?latest.action_code+' · '+statuses[latest.status]:'Chưa liên hệ';
    get('#next-call').hidden=!latest?.callback;
    get('#next-call').textContent=latest?.callback?'Hẹn gọi lại lúc '+date(latest.callback):'';
    get('#contact-log summary').textContent='Lịch sử liên hệ ('+entries.length+')';
    get('#contact-log div').innerHTML=entries.map(row=>`<div class="callout mt-2" style="overflow-wrap:anywhere">
      <strong>${statuses[row.status]}</strong> · ${channels[row.channel]} · ${esc(row.action_code)}
      ${row.version!==detail.version?' · Kịch bản khác':''}
      <div class="form-hint">${date(row.created)}</div>
      ${row.callback?'<div>Hẹn gọi lại lúc '+date(row.callback)+'</div>':''}
      <div style="white-space:pre-wrap">${esc(row.note)}</div></div>`).join('') || '<p class="form-hint">Chưa có lần liên hệ nào.</p>';
  }
  api(endpoint+'?version='+encodeURIComponent(detail.version)).then(rows=>{
    if (!revision) render(rows);
  }).catch(e=>{if (!revision) get('#contact-status').textContent=e.message;});
  outcome.onchange=()=>{
    when.required=outcome.value==='callback';
    get('#followup').hidden=!when.required;
  };
  get('form').oninput=()=>{requestId=null;result.textContent='';};
  get('form').onsubmit=async e=>{
    e.preventDefault();
    const btn=get('[type=submit]');
    if (btn.disabled) return;
    btn.disabled=true;
    result.textContent='Đang lưu…';
    try {
      requestId ||= crypto.randomUUID();
      const rows=await post(endpoint,{version:detail.version,action_code:code,request_id:requestId,
        channel:channel.value,status:outcome.value,note:get('#feedback-note').value,
        callback:when.required?new Date(when.value).toISOString():null});
      revision++;
      render(rows);
      requestId=null;
      const lastChannel=channel.value;
      get('form').reset();
      channel.value=lastChannel;
      outcome.onchange();
      get('#feedback').open=false;
      get('#contact-log').open=true;
      result.textContent='Đã lưu phản hồi.';
    } catch(error) {result.textContent=error.message;}
    finally {btn.disabled=false;}
  };
}
