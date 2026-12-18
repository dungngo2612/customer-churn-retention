# Dự báo rời bỏ và tối ưu chiến dịch giữ chân khách hàng

**Customer Churn Prediction & Retention Optimization**<br>
Nhóm 10 · Khoa học Dịch vụ · Trường Đại học Công nghệ, ĐHQGHN

**[Mở web demo trên Railway](https://web-production-0891993f.up.railway.app/#/overview)** · [Danh sách khách hàng](https://web-production-0891993f.up.railway.app/#/customers) · [So sánh phương án](https://web-production-0891993f.up.railway.app/#/budget) · [Thử dữ liệu CSV](https://web-production-0891993f.up.railway.app/#/data)

**Với ngân sách 15.000 USD, nhà mạng nên liên hệ với ai và đề xuất gói nào?** Hệ thống dự báo rủi ro rời bỏ của từng thuê bao, ước tính lợi ích của các gói phù hợp và lập danh sách chăm sóc trong giới hạn ngân sách. Người quản lý có thể đổi mục tiêu, lưu chiến dịch và xuất danh sách CSV.

[![Tổng quan chiến dịch trên 5.163 thuê bao đủ điều kiện, với ngân sách 15.000 USD](docs/images/tong-quan.png)](https://web-production-0891993f.up.railway.app/#/overview)

## Hai phương án cho cùng ngân sách

Trên bộ **IBM Telco Customer Churn** gồm 7.043 hồ sơ, nhóm xét 5.163 thuê bao còn hoạt động và đã sử dụng dịch vụ trên 0 tháng. Hai phương án cùng dùng kỳ tính 12 tháng, biên lợi nhuận 50% và các tham số gói mặc định.

| Chỉ số mô phỏng | Ưu tiên giá trị ròng | Ưu tiên giữ thêm khách |
|:---|---:|---:|
| Khách được chọn chăm sóc | 1.288 | 1.451 |
| Khách giữ thêm kỳ vọng | 89,23 | **93,90** |
| Chi phí kỳ vọng | 15.000 USD | 14.996 USD |
| Giá trị ròng kỳ vọng | **29.865 USD** | 27.628 USD |
| ROI kỳ vọng | 199,1% | 184,2% |

Khi ưu tiên số khách giữ thêm, doanh nghiệp có thể giữ thêm khoảng **4,67 khách** so với phương án đầu, với mức giảm khoảng **2.237 USD** giá trị ròng kỳ vọng. [Xem bảng phân bổ theo gói](docs/images/hai-muc-tieu.png)

> **Cách đọc kết quả**<br>
> 1.288 là số người dự kiến được chăm sóc. 89,23 là tổng mức giảm xác suất rời bỏ của những người đó so với kịch bản không can thiệp. Tỷ lệ chấp nhận và hiệu quả của từng gói là giả định mô phỏng. Để đo tác động thực tế, doanh nghiệp cần triển khai thử và theo dõi một nhóm đối chứng.

## Thử với một thuê bao

1. Vào **Khách hàng**, tìm `4132-KALRO` và mở hồ sơ. Với kịch bản ưu tiên giá trị ròng ở trên, CatBoost ước tính rủi ro rời bỏ là **84,6%**.
2. Mở **Phân tích rủi ro chi tiết (SHAP)**. Thời gian sử dụng 4 tháng, cước 100,85 USD/tháng và hợp đồng theo tháng đều góp phần làm tăng điểm rủi ro. Nhân viên có thể hỏi khách về mức cước và nhu cầu cam kết dài hạn.
3. Xem **gói A3** được phân bổ. Theo giả định của gói, rủi ro sau can thiệp còn **67,7%**. Lợi ích gộp 102,40 USD trừ chi phí 19 USD cho giá trị ròng kỳ vọng **83,40 USD**.
4. Trong **Liên hệ khách hàng**, mở **Soạn email** để xem trước nội dung tư vấn hoặc chọn **Kịch bản gọi**. Sau khi trao đổi, nhân viên có thể ghi nhận phản hồi vào lịch sử liên hệ.
5. Vào **Ngân sách & chiến dịch → So sánh hai chế độ ILP** để xem việc đổi mục tiêu ảnh hưởng thế nào đến cả danh sách. Chọn **Lưu chiến dịch**, sau đó mở chiến dịch đã lưu và xuất CSV.

| Gói A3 trong kế hoạch | Các yếu tố đóng góp vào dự báo |
|:---:|:---:|
| [![Chi tiết chi phí và lợi ích của A3](docs/images/ho-so.png)](docs/images/ho-so.png) | [![Giải thích bằng TreeSHAP cho thuê bao 4132-KALRO](docs/images/shap.png)](docs/images/shap.png) |

## Dùng thử trên web

Bản 08 chạy trên [Railway](https://web-production-0891993f.up.railway.app/#/overview). Mở link để thử ngay với bộ dữ liệu gốc. Mỗi trình duyệt có một phiên riêng.

- **Thay đổi ngân sách** trong **Kịch bản kinh tế**, bấm **Áp dụng kịch bản** rồi đối chiếu số khách được chọn và giá trị ròng mới.
- **Thử tệp khác** tại [Dữ liệu & thiết lập](https://web-production-0891993f.up.railway.app/#/data). Tải mẫu 100 hồ sơ, chọn tệp rồi bấm **Kiểm tra và áp dụng dữ liệu**. Web nhận CSV Telco UTF-8 tối đa 1 MB và 1.000 hồ sơ. Bấm **Khôi phục dữ liệu gốc** để trở về 7.043 hồ sơ.
- **Lưu kết quả** bằng cách xuất CSV trước khi rời trang. Phiên có thể kết thúc sau 60 phút không hoạt động hoặc khi máy chủ khởi động lại. Chỉ dùng dữ liệu giả lập.
- **Gửi email** qua Gmail API yêu cầu mở khóa bằng PIN và cấp quyền Google. Bản demo giới hạn tổng cộng 10 thư mỗi ngày.

## Từ dữ liệu đến quyết định

`Python` · `CatBoost` · `TreeSHAP` · `SciPy / HiGHS` · `FastAPI` · `Tabler` · `Docker` · `Railway`

```mermaid
flowchart LR
    A["Hồ sơ Telco"] --> B["CatBoost"]
    B --> C["Xác suất rời bỏ"]
    B --> D["TreeSHAP"]
    C --> E["Chi phí và lợi ích từng gói"]
    E --> F["Phân bổ ILP"]
    D --> G["Hồ sơ tư vấn"]
    F --> G
    F --> H["Chiến dịch và CSV"]
```

<details>
<summary><strong>Dữ liệu và chất lượng dự báo</strong></summary>

Mỗi dòng trong [tệp Telco](data/telco_churn.csv) tương ứng với một thuê bao. Mô hình dùng 19 đặc trưng, gồm 4 biến số và 15 biến phân loại. `customerID` dùng để đối chiếu hồ sơ, còn `Churn` là nhãn cần dự báo.

Nhóm huấn luyện CatBoost trên 4.930 hồ sơ và đánh giá trên tập xác thực riêng gồm 1.056 hồ sơ. [Cấu hình và chỉ số đã lưu](artifacts/bundles/catboost-20261018T130222-seed42/metadata.json)

| Chỉ số | Kết quả | Ý nghĩa |
|---|---:|---|
| ROC-AUC | 0,8476 | Khả năng xếp khách rời bỏ cao hơn khách ở lại về mức rủi ro |
| Average Precision | 0,6535 | Độ chính xác trung bình khi mở rộng danh sách khách có nguy cơ rời bỏ |
| Brier Score | 0,1344 | Sai số bình phương trung bình của xác suất dự báo |
| Log Loss | 0,4147 | Mức phạt tăng khi mô hình dự báo sai với độ tự tin cao |

TreeSHAP phân rã điểm dự báo trên thang log-odds cho từng hồ sơ. Các đóng góp này giải thích cách mô hình chấm điểm. Muốn biết lý do khách rời mạng, đội chăm sóc cần xác minh với khách.

</details>

<details>
<summary><strong>Cách tính giá trị khách hàng và chọn gói</strong></summary>

Với thuê bao $i$, nhóm ước tính giá trị trong kỳ bằng cước tháng $M_i$, biên lợi nhuận $m$ và số tháng $H$. Đây là cách tính gần đúng giá trị vòng đời khách hàng (CLV) trong kỳ đã chọn.

$$V_i = M_i \times m \times H$$

Gọi $p_i$ là xác suất rời bỏ. Với gói $a$, $u_a$ là tỷ lệ nhận lời, $e_a$ là mức giảm rủi ro tương đối khi nhận lời, $c_a$ là chi phí liên hệ và $f_a$ là chi phí ưu đãi khi khách đồng ý.

$$\Delta p_{ia}=p_i u_a e_a, \qquad C_{ia}=c_a+u_a f_a$$

$$\Delta EV_{ia}=V_i\Delta p_{ia}-C_{ia}$$

| Gói | Phương án | Chi phí kỳ vọng mỗi khách |
|---|---|---:|
| A0 | Chăm sóc tiêu chuẩn, chưa cấp gói trả phí | 0 USD |
| A1 | Hỗ trợ kỹ thuật và bảo mật | 8 USD |
| A2 | Tư vấn hợp đồng và thanh toán tự động | 9 USD |
| A3 | Giảm cước khi cam kết dài hạn | 19 USD |

Bộ giải HiGHS qua SciPy chọn tối đa một gói trả phí hợp lệ cho mỗi khách. Tổng chi phí kỳ vọng phải nằm trong ngân sách. Mục tiêu thứ nhất tối đa hóa tổng giá trị ròng. Mục tiêu thứ hai tối đa hóa tổng mức giảm xác suất rời bỏ, với điều kiện giá trị ròng của cả kế hoạch từ 0 trở lên.

[Quy tắc gói và công thức](src/churn_retention/modules/retention/policy.py) · [Bộ giải phân bổ](src/churn_retention/modules/retention/budget.py) · [Kiểm thử hai mục tiêu](tests/test_budget_objectives.py)

</details>

## Cài đặt và kiểm thử

<details>
<summary><strong>Chạy bản web trên máy cá nhân</strong></summary>

Dùng Python 3.12–3.14. Kho mã đã có dữ liệu mẫu, mô hình CatBoost và các tài nguyên giao diện. Tải mã nguồn bằng Git.

```bash
git clone https://github.com/dungngo2612/customer-churn-retention.git
cd customer-churn-retention
```

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe app-cua-toi/run-web.py --port 8507
```

**macOS và Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python app-cua-toi/run-web.py --port 8507
```

Sau khi khởi động, mở [ứng dụng trên máy cá nhân](http://127.0.0.1:8507). Cổng mặc định là `8507`. Dùng `Ctrl+C` để dừng máy chủ.

Ứng dụng dùng SQLite tích hợp trong Python. Khi bạn lưu chiến dịch hoặc ghi nhận phản hồi, ứng dụng tạo các tệp tương ứng trên máy.

| Dữ liệu | Tệp SQLite | Mã xử lý |
|---|---|---|
| Chiến dịch | `data/campaigns.db` | [Lưu và truy xuất chiến dịch](src/churn_retention/entrypoints/tabler/service.py) |
| Lịch sử liên hệ | `data/outreach.db` | [Ghi nhận phản hồi](src/churn_retention/entrypoints/tabler/outreach.py) |

</details>

<details>
<summary><strong>Kiểm thử và cấu trúc mã nguồn</strong></summary>

Trong môi trường Python đã cài dự án, chạy các kiểm thử cho bộ giải và web.

```bash
python -m pip install pytest httpx
python -m pytest -q tests/test_budget_ilp.py tests/test_budget_objectives.py tests/test_tabler_workbench.py
```

| Thư mục | Vai trò |
|---|---|
| [app-cua-toi/web](app-cua-toi/web) | Giao diện Tabler, bảng khách hàng và biểu đồ Plotly |
| [src/churn_retention/entrypoints/tabler](src/churn_retention/entrypoints/tabler) | API FastAPI và xử lý thao tác trên web |
| [src/churn_retention/ml](src/churn_retention/ml) | Chuẩn bị đặc trưng, huấn luyện, dự báo và giải thích |
| [src/churn_retention/modules/retention](src/churn_retention/modules/retention) | Điều kiện áp dụng gói, tính giá trị và tối ưu ngân sách |
| [artifacts/bundles](artifacts/bundles) | Mô hình, cấu hình và kết quả đánh giá |
| [tests](tests) | Kiểm thử dữ liệu, mô hình, phân bổ và giao diện ứng dụng |

[Cấu hình triển khai Railway](docker/railway/README.md) · [Nguồn và giấy phép giao diện](app-cua-toi/THAM-KHAO.md)

</details>

## Nhóm thực hiện

**Nhóm 10 · Khoa Công nghệ Thông tin, Trường Đại học Công nghệ, ĐHQGHN**

| Thành viên | Phần việc chính |
|---|---|
| Phí Quốc Cường | Tích hợp hệ thống, mô hình kinh tế, tối ưu ngân sách, giao diện web và triển khai Railway |
| Ngô Quang Dũng | Huấn luyện mô hình, dự báo rủi ro và giải thích kết quả bằng SHAP |
| Trần Minh Hiếu | Xử lý dữ liệu, kiểm tra chất lượng và phân tích sai số |
