# Gửi email từ bản demo Nhóm 10

## Thiết lập một lần

1. Đăng nhập Gmail sẽ dùng để demo. [Tạo dự án Google Cloud](https://console.cloud.google.com/projectcreate), ví dụ Nhom10 Demo. Chọn đúng dự án đó. Giữ Standard Tier, không đăng ký thanh toán.
2. Mở [Gmail API](https://console.cloud.google.com/apis/library/gmail.googleapis.com) và chọn **Enable**.
3. Trong [Google Auth Platform](https://console.cloud.google.com/auth/branding), chọn **Get started** nếu được hỏi. Điền tên ứng dụng, email hỗ trợ, chọn **External**, nhập email liên hệ và hoàn tất. Để chế độ Testing.
4. Trong [Audience](https://console.cloud.google.com/auth/audience), chọn **Test users → Add users**, thêm Gmail gửi thư của bạn và lưu. Người nhận không cần nằm trong danh sách này.
5. Trong [Data Access](https://console.cloud.google.com/auth/scopes), thêm quyền `https://www.googleapis.com/auth/gmail.send` và lưu. Không cần quyền đọc thư.
6. Trong [Clients](https://console.cloud.google.com/auth/clients), chọn **Create client → Web application**. Đặt tên Nhom10 Web. Trong **Authorized JavaScript origins**, chọn **Add URI** rồi dán chính xác dòng sau. Không thêm dấu gạch chéo cuối, đường dẫn hay phần sau dấu #.

   ```text
   https://web-production-0891993f.up.railway.app
   ```

7. Bấm **Create** và sao chép **Client ID** kết thúc bằng `.apps.googleusercontent.com`. Không dùng Client Secret. Không cần nhập redirect URI cho cách kết nối bằng cửa sổ bật lên này.
8. Mở [Khách hàng](https://web-production-0891993f.up.railway.app/#/customers), chọn một hồ sơ, **Soạn email → Gửi email thật · Quản trị viên**. Dùng PIN tại dòng MAIL_ADMIN_PIN trong .env trên máy. Lần đầu điền Client ID vào ô hiện ra và nhập lại PIN để lưu. Không chiếu tệp .env lên màn hình lớp.
9. Bấm **Kết nối Gmail**, chọn tài khoản đã thêm ở bước 4, kiểm tra đúng ứng dụng và quyền gửi thư. Chỉ cấp quyền nếu đúng ứng dụng của bạn. Nếu gặp origin_mismatch, kiểm tra bước 6 và chờ Google cập nhật. Nếu bị từ chối, kiểm tra tài khoản thử nghiệm và trạng thái API.

## Khi demo

Mở khóa bằng PIN và kết nối Gmail. Dùng địa chỉ của chính bạn cho lần thử đầu. Kiểm tra người nhận, nội dung và xác nhận. Bấm **Khóa lại** khi xong. Quản trị viên được mở khóa tối đa 15 phút. Năm lần nhập sai trong 10 phút tạm chặn đăng nhập cho toàn trang.

Toàn website dùng chung 10 lượt mỗi ngày theo giờ Việt Nam. Thư trùng người nhận, tiêu đề và nội dung bị chặn trong ngày. Google từ chối với mã 4xx sẽ trả lại lượt. Nếu mất kết nối hoặc chưa xác định được kết quả, hệ thống giữ lượt để tránh gửi quá hạn mức. Kiểm tra thư đã gửi trước khi thử lại.

PIN gốc nằm trên máy, Railway chỉ có MAIL_PIN_DIGEST. Ổ đĩa /maildata lưu bộ đếm, dấu kiểm tra trùng, thời điểm nhập sai và Client ID. Không xóa ổ đĩa khi cập nhật. Token Google nằm tạm trong bộ nhớ trang, gửi qua HTTPS khi bạn xác nhận gửi. Phiên liên hệ vẫn là dữ liệu tạm.
