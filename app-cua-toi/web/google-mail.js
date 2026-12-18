// The send-only access token lives only in this page, never in browser storage.
const demoGmail = (() => {
  let clientId='', token='', deadline=0, remaining=0, loading, timer, epoch=0;
  const active=()=>!!token && Date.now()<deadline;
  function forget() {
    epoch++;
    token='';
    clientId='';
    clearTimeout(timer);
  }
  function library() {
    if (!loading) loading=new Promise((resolve,reject)=>{
      const script=document.createElement('script');
      script.src='https://accounts.google.com/gsi/client';
      script.onload=resolve;
      script.onerror=()=>{loading=null;reject(new Error('Không tải được Google. Kiểm tra kết nối rồi thử lại.'));};
      document.head.append(script);
    });
    return loading;
  }
  return (root, get, refresh)=>{
    get('#compose').insertAdjacentHTML('afterbegin',`
      <details id="gmail-admin" class="callout mb-3">
        <summary class="fw-semibold">Gửi email thật · Quản trị viên</summary>
        <div id="pin-entry">
          <label class="form-label mt-2" for="admin-pin">PIN quản trị</label>
          <input type="password" id="admin-pin" class="form-control" inputmode="numeric" autocomplete="off" maxlength="10">
          <div id="setup-id" hidden>
            <label class="form-label mt-2" for="google-client">Google Client ID · loại Web</label>
            <input class="form-control" id="google-client" placeholder="…apps.googleusercontent.com" autocomplete="off">
            <p>Chỉ cấu hình lần đầu. Không điền mật khẩu hoặc Client Secret.</p>
          </div>
          <button class="btn btn-sm mt-2" id="unlock-mail" type="button">Mở khóa</button>
        </div>
        <button type="button" class="btn btn-primary btn-sm mt-2" id="connect-mail" hidden>Kết nối Gmail</button>
        <button type="button" class="btn btn-sm mt-2" id="lock-mail" hidden>Khóa lại</button>
        <div class="mt-2" role="status" id="unlock-status"></div>
      </details>`);
    const info=get('#unlock-status'),pin=get('#admin-pin'),connect=get('#connect-mail');
    const sync=()=>{
      get('#pin-entry').hidden=!!clientId;
      get('#lock-mail').hidden=!clientId;
      connect.hidden=!clientId || active();
      if(active()) info.textContent='Đã kết nối Gmail · Còn '+remaining+'/10 thư toàn trang hôm nay. Đặt lại lúc 0h giờ Việt Nam.';
      refresh();
    };
    get('#unlock-mail').onclick=async e=>{
      const btn=e.currentTarget;
      btn.disabled=true;
      try {
        const payload={pin:pin.value,client_id:get('#google-client').value.trim()};
        pin.value='';
        const data=await post('/mail/unlock',payload);
        if (!data.client_id) {
          get('#setup-id').hidden=false;
          info.textContent='Nhập Client ID công khai và PIN để hoàn tất thiết lập.';
          return;
        }
        info.textContent='Đang tải Google…';
        await library();
        clientId=data.client_id; remaining=data.remaining;
        deadline=Date.now()+890000;
        timer=setTimeout(()=>{forget();info.textContent='Đã hết phiên. Nhập lại PIN.';sync();},890000);
        info.textContent='Chọn tài khoản Gmail gửi thư. Ứng dụng chỉ xin quyền gửi.';
        sync();
      }catch(err){info.textContent=err.message;}
      finally{btn.disabled=false;}
    };
    connect.onclick=()=>{
      const current=epoch;
      google.accounts.oauth2.initTokenClient({
        client_id:clientId,scope:'https://www.googleapis.com/auth/gmail.send',
        include_granted_scopes:false,
        callback:reply=>{
          if (current!==epoch) return;
          if (!reply.access_token) {info.textContent='Google chưa cấp quyền gửi.';return;}
          token=reply.access_token;
          sync();
        },
        error_callback:()=>{info.textContent='Không kết nối được. Kiểm tra cửa sổ bật lên của Google.';}
      }).requestAccessToken({prompt:'select_account'});
    };
    get('#lock-mail').onclick=async()=>{
      forget();
      info.textContent='Đã khóa trên trình duyệt.';
      sync();
      try {await post('/mail/lock',{});} catch {info.textContent='Máy chủ chưa xác nhận khóa. Phiên tự hết hạn sau 15 phút.';}
    };
    if (active()) get('#gmail-admin').open=true;
    return {active, sync, left:()=>remaining, async send(endpoint,body) {
      if (!active()) throw new Error('Phiên gửi đã hết hạn. Vui lòng mở khóa lại.');
      const data=await api(endpoint+'/gmail',{method:'POST',headers:{Authorization:'Bearer '+token},body:JSON.stringify(body)});
      remaining=data.remaining;
      sync();
      return data.rows;
    }};
  };
})();
