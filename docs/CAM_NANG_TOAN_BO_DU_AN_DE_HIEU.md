# Cẩm nang toàn bộ dự án dự báo rời bỏ và giữ chân khách hàng

**Dự án:** `customer-churn-retention`  
**Đối chiếu mã nguồn:** nền `demo-06_02`; bổ sung hai mục tiêu trên `demo-06_04`
**Ngày biên soạn:** 03/12/2026  
**Cách đọc:** đọc phần 1–3 để hiểu bài toán, phần 4–7 để hiểu AI, phần 8–13 để hiểu quyết định kinh tế, phần 14 trở đi để vận hành và thuyết trình.

Tài liệu này diễn giải theo mã nguồn và dữ liệu đang có trên máy. Các con số mô hình lấy từ metadata của bundle, không phải kết quả huấn luyện lại trong lần viết tài liệu. Những ví dụ mang tên “minh họa” là số tự đặt để giải thích công thức. Trạng thái giao diện và dữ liệu có thể thay đổi sau ngày trên.

> **Cập nhật demo-06_04:** mô tả tối đa ΔEV bên dưới là chế độ **profit**. Bản thử còn chế độ **retention** tối đa Σ(p×u×e), cho phép âm riêng khách nhưng tổng ΔEV không âm; gap chứng nhận tối đa 0,1% được hiển thị rõ. Đọc hướng dẫn đầy đủ ở `docs/hai-muc-tieu-ilp-demo-06_04.md` trước khi trình bày bản hai chế độ.

## Mục lục

1. [Dự án giải quyết việc gì?](#1-dự-án-giải-quyết-việc-gì)
2. [Mục tiêu và phạm vi](#2-mục-tiêu-và-phạm-vi)
3. [Luồng từ dữ liệu đến quyết định](#3-luồng-từ-dữ-liệu-đến-quyết-định)
4. [Dữ liệu và toàn bộ 21 cột](#4-dữ-liệu-và-toàn-bộ-21-cột)
5. [CatBoost và huấn luyện](#5-catboost-và-huấn-luyện)
6. [Đánh giá mô hình](#6-đánh-giá-mô-hình)
7. [SHAP và cách đọc giải thích](#7-shap-và-cách-đọc-giải-thích)
8. [CLV và giá trị bảo vệ](#8-clv-và-giá-trị-bảo-vệ)
9. [Các phương án A0–A3](#9-các-phương-án-a0a3)
10. [Công thức kinh tế](#10-công-thức-kinh-tế)
11. [Ví dụ tính từ đầu đến cuối](#11-ví-dụ-tính-từ-đầu-đến-cuối)
12. [Phân bổ ngân sách](#12-phân-bổ-ngân-sách)
13. [Phân tích độ nhạy](#13-phân-tích-độ-nhạy)
14. [Các màn hình và quy trình sử dụng](#14-các-màn-hình-và-quy-trình-sử-dụng)
15. [Kiến trúc và lưu trữ](#15-kiến-trúc-và-lưu-trữ)
16. [Chạy dự án và kiểm tra](#16-chạy-dự-án-và-kiểm-tra)
17. [Giới hạn và hướng phát triển](#17-giới-hạn-và-hướng-phát-triển)
18. [Câu hỏi thường gặp và bảo vệ đề tài](#18-câu-hỏi-thường-gặp-và-bảo-vệ-đề-tài)
19. [Từ điển thuật ngữ](#19-từ-điển-thuật-ngữ)
20. [Bản đồ mã nguồn và tài liệu tham khảo](#20-bản-đồ-mã-nguồn-và-tài-liệu-tham-khảo)

## 1. Dự án giải quyết việc gì?

Một doanh nghiệp dịch vụ thuê bao có nhiều khách hàng. Một số người có thể ngừng dùng dịch vụ. Doanh nghiệp muốn chăm sóc sớm, nhưng không thể tặng ưu đãi cho tất cả mọi người.

Dự án trả lời lần lượt năm câu hỏi:

1. Khách nào có dấu hiệu dễ rời bỏ? → Mô hình dự báo xác suất.
2. Mô hình đang dựa vào thông tin nào ở hồ sơ này? → Giải thích SHAP.
3. Nếu giữ được khách, giá trị kinh tế ước tính là bao nhiêu? → Proxy CLV.
4. Gói chăm sóc nào phù hợp và có giá trị kỳ vọng dương? → Luật áp dụng gói và công thức kinh tế.
5. Khi ngân sách có hạn, chọn những khách nào và gói nào? → Phân bổ ngân sách.

**Ví dụ đời thường:** khách có rủi ro cao nhưng cước rất thấp có thể không đáng nhận một voucher đắt. Khách khác có rủi ro vừa phải nhưng giá trị lớn và chỉ cần một gói chăm sóc rẻ có thể đáng ưu tiên hơn.

Vì vậy, hệ thống không chỉ xếp hạng “ai dễ bỏ đi”, mà còn hỗ trợ “nên dùng nguồn lực chăm sóc vào đâu”. Quyết định cuối cùng vẫn cần người phụ trách xem xét thực tế.

## 2. Mục tiêu và phạm vi

### 2.1. Mục tiêu

| Nhóm mục tiêu | Đầu ra cần có |
|---|---|
| Dự báo | Xác suất rời bỏ của từng hồ sơ |
| Giải thích | Các yếu tố góp phần vào dự đoán của hồ sơ |
| Kinh tế | Chi phí, lợi ích gộp, giá trị ròng và ngưỡng hòa vốn |
| Phân bổ | Mỗi khách tối đa một gói, tổng chi phí kỳ vọng không vượt ngân sách |
| Vận hành | Tra cứu, duyệt trong phiên, lưu chiến dịch, xuất CSV, lưu vết chấm điểm |
| Trình bày | Giao diện tiếng Việt, biểu đồ dễ đọc, chế độ sáng/tối |

### 2.2. Phân biệt ba tầng thông tin

| Tầng | Ví dụ | Nguồn |
|---|---|---|
| Quan sát | Khách đang có hợp đồng theo tháng; trong file có 266 người đã rời bỏ | CSV |
| Dự báo | Mô hình ước tính một hồ sơ có rủi ro 80% | CatBoost đã huấn luyện |
| Mô phỏng quyết định | Nếu áp dụng gói A2 với giả định hiện tại, giá trị ròng tăng thêm là 51,48 USD | Công thức + tham số giả định |

Ba tầng này không thay thế nhau. Một dự đoán đúng chưa đủ chứng minh ưu đãi sẽ hiệu quả. Một khoản lợi ích kỳ vọng cũng chưa phải tiền đã thu về.

### 2.3. Phạm vi hiện tại

Dự án có thể trình diễn chuỗi hỗ trợ quyết định tương đối đầy đủ trên dữ liệu Telco. Tuy nhiên, nó chưa tự gọi điện, gửi voucher, chuyển hợp đồng, thu tiền hay xác nhận đã cứu được khách. Không có bằng chứng trong mã hiện tại cho thấy hiệu quả A1–A3 đã được đo bằng thử nghiệm thực tế.

## 3. Luồng từ dữ liệu đến quyết định

```mermaid
flowchart TD
    A[CSV hồ sơ Telco] --> B[Kiểm tra dữ liệu và schema]
    B --> C[Model bundle CatBoost]
    C --> D[Xác suất rời bỏ p]
    B --> E[Lọc khách chưa rời bỏ, tenure lớn hơn 0]
    D --> F[Đánh giá các gói hợp lệ]
    E --> F
    G[Cước, kỳ hạn, biên lợi nhuận] --> H[Proxy CLV V]
    H --> F
    I[Chi phí, tỷ lệ chấp nhận, hiệu quả giả định] --> F
    F --> J[ILP tối đa hóa tổng giá trị ròng]
    J --> K[Kế hoạch hiện tại]
    K --> L[Danh sách, hồ sơ, duyệt, CSV, chiến dịch]
    C --> M[SHAP của một hồ sơ]
    M --> L
```

Có hai luồng tách biệt:

- **Huấn luyện:** dùng dữ liệu có nhãn để tạo mô hình. Việc này làm khi phát triển/cập nhật model.
- **Chấm điểm và lập kế hoạch:** nạp model có sẵn, tính xác suất cho CSV, rồi đánh giá gói. Đây là luồng người dùng web đang sử dụng.

Đổi ngân sách hoặc biên lợi nhuận không đồng nghĩa huấn luyện lại CatBoost. Đổi CSV cũng không tự huấn luyện lại: app dùng bundle đang có để chấm điểm tệp mới.

## 4. Dữ liệu và toàn bộ 21 cột

### 4.1. Các tệp đang có

Đã đếm trực tiếp từ CSV trên máy:

| Tệp | Tổng hồ sơ | `Churn=Yes` | `Churn=No` | Đủ điều kiện giữ chân |
|---|---:|---:|---:|---:|
| `data/telco_churn.csv` | 7.043 | 1.869 | 5.174 | 5.163 |
| `data/demo_telco_test_1000.csv` | 1.000 | 266 | 734 | 732 |

Điều kiện giữ chân trong mã là **`Churn=No` và `tenure>0`**. Vì thế số khách đủ điều kiện không bằng tổng hồ sơ, cũng có thể nhỏ hơn số `Churn=No`.

Tệp gốc có 11 ô `TotalCharges` là chuỗi trống. Tệp demo 1.000 dòng không có chuỗi trống ở cột này. Tên “test_1000” chỉ là tên tệp demo; không đủ bằng chứng để khẳng định đây là tập test độc lập chưa từng được mô hình nhìn thấy.

Dữ liệu có cấu trúc bộ Telco Customer Churn thường dùng trong các bài toán thuê bao. Muốn trích dẫn nguồn phát hành và giấy phép dữ liệu trong báo cáo chính thức, cần kiểm tra thêm nguồn tải gốc; tên tệp không tự chứng minh nguồn hoặc quyền sử dụng.

### 4.2. Từ điển 21 cột

| Cột | Ý nghĩa dễ hiểu | Vai trò |
|---|---|---|
| `customerID` | Mã khách hàng duy nhất | Dùng nối hồ sơ, không cho model học |
| `gender` | Giới tính trong dữ liệu | Đặc trưng phân loại |
| `SeniorCitizen` | Cờ nhóm khách cao tuổi, 0/1 | Được cấu hình là đặc trưng số |
| `Partner` | Có bạn đời hay không | Phân loại |
| `Dependents` | Có người phụ thuộc hay không | Phân loại |
| `tenure` | Số tháng đã sử dụng dịch vụ | Số; còn dùng lọc điều kiện giữ chân |
| `PhoneService` | Có dịch vụ điện thoại hay không | Phân loại |
| `MultipleLines` | Có nhiều đường dây điện thoại hay không | Phân loại |
| `InternetService` | Loại Internet: DSL, cáp quang hoặc không có | Phân loại; điều kiện A1 |
| `OnlineSecurity` | Có bảo mật trực tuyến hay không | Phân loại; điều kiện A1 |
| `OnlineBackup` | Có sao lưu trực tuyến hay không | Phân loại |
| `DeviceProtection` | Có bảo vệ thiết bị hay không | Phân loại |
| `TechSupport` | Có hỗ trợ kỹ thuật hay không | Phân loại; điều kiện A1 |
| `StreamingTV` | Có dịch vụ truyền hình trực tuyến hay không | Phân loại |
| `StreamingMovies` | Có dịch vụ phim trực tuyến hay không | Phân loại |
| `Contract` | Hợp đồng theo tháng, một năm hoặc hai năm | Phân loại; điều kiện A2/A3 |
| `PaperlessBilling` | Có hóa đơn điện tử hay không | Phân loại |
| `PaymentMethod` | Phương thức thanh toán | Phân loại; điều kiện A2 |
| `MonthlyCharges` | Cước hàng tháng | Số; dùng tính CLV và điều kiện A3 |
| `TotalCharges` | Tổng cước tích lũy đến thời điểm ghi nhận | Số; không phải CLV tương lai |
| `Churn` | Nhãn khách đã rời bỏ hay chưa, Yes/No | Nhãn học và thống kê; không là đặc trưng đầu vào |

Tổng cộng: **19 đặc trưng model = 4 cột số + 15 cột phân loại**, cùng 1 cột định danh và 1 nhãn.

Các giá trị `No` và `No internet service` khác nhau: một bên là không đăng ký tiện ích, một bên là không có Internet nên tiện ích không áp dụng. Không nên tùy tiện gộp chúng khi chuẩn bị dữ liệu.

### 4.3. Kiểm tra và chuẩn hóa dữ liệu

App đọc CSV UTF-8, kiểm tra cấu trúc, mã khách rỗng/trùng, cột số âm/rỗng/không hợp lệ và nhãn rời bỏ. Bundle kiểm tra thêm các đặc trưng model cần.

Hàm validator tối thiểu kiểm tra 5 cột nền; **điều đó không có nghĩa chỉ cần 5 cột là model chạy được**. Muốn chấm điểm CatBoost phải đủ 19 đặc trưng, còn luồng giao diện hiện tại cần cả ID và `Churn`.

Với `TotalCharges` trống và `tenure=0`, giao diện mới quy về 0. Giá trị hỏng tùy ý không được âm thầm đổi thành 0. Dữ liệu số không hữu hạn bị từ chối. Tệp upload tối đa 8 MB.

Kết quả dự báo được ghép theo mã khách, không dựa vào việc hai bảng tình cờ có cùng thứ tự. Đây là yêu cầu quan trọng: gán nhầm xác suất cho người khác sẽ làm sai toàn bộ CLV/gói và phân bổ.

### 4.4. Lưu ý khi áp dụng cho khách thật

Trong vận hành, khách cần dự báo thường chưa biết kết quả tương lai. Nhưng app demo hiện vẫn yêu cầu cột `Churn` và dùng nó để lọc. Nếu triển khai thật cần tách **trạng thái hiện tại** khỏi **nhãn kết quả tương lai**, cùng định nghĩa thời điểm quan sát và cửa sổ dự báo. Không tự điền nhãn tương lai giả rồi coi đó là dữ liệu đã được xác thực.

## 5. CatBoost và huấn luyện

### 5.1. CatBoost là gì?

Tên đúng là **CatBoost**, không phải “calboost”. Đây là mô hình học máy dựa trên nhiều cây quyết định được huấn luyện nối tiếp. Các bước sau bổ sung để cải thiện kết quả của tổ hợp trước. Với dữ liệu nhiều trường dạng chữ như hợp đồng và loại Internet, CatBoost có cơ chế xử lý đặc trưng phân loại phù hợp.

Một cây có thể chia hồ sơ theo thời gian gắn bó và hợp đồng; tổ hợp nhiều cây nhận ra quan hệ phức tạp hơn một quy tắc đơn lẻ. Đầu ra của bài toán này là xác suất thuộc lớp `Churn=Yes`. Xem khái niệm thuật toán tại [bài báo CatBoost](https://arxiv.org/abs/1706.09516).

Không nên nói model chỉ là bảng luật “hợp đồng tháng thì chắc chắn bỏ đi”. Người có cùng loại hợp đồng vẫn có thể nhận dự đoán khác vì nhiều đặc trưng cùng tham gia.

### 5.2. Tại sao có cả Logistic Regression?

Logistic Regression là mô hình đối chiếu đơn giản hơn. Pipeline của nó xử lý thiếu số bằng trung vị, chuẩn hóa số, mã hóa one-hot các trường chữ, rồi huấn luyện phân loại.

CatBoost dùng pipeline riêng: lấy đúng cột/thứ tự và đưa cột phân loại về chuỗi trước khi huấn luyện. Không cần dùng pipeline one-hot của Logistic cho CatBoost.

Việc có hai mô hình giúp so sánh; chưa đủ để nói CatBoost đã thắng mọi tiêu chí. Bundle đang có là CatBoost, nhưng tài liệu này không tìm thấy bảng kết quả Logistic tương ứng để khẳng định mức hơn kém bằng số.

### 5.3. Các bước huấn luyện đang được mã hóa

1. Đọc YAML cấu hình đặc trưng và tham số.
2. Đọc CSV train và validation riêng.
3. Kiểm tra cột, nhãn, số và nhóm cột chồng lấn.
4. Tạo `X` gồm 19 đặc trưng; `y=1` nếu `Churn=Yes`, ngược lại 0.
5. Huấn luyện pipeline trên train.
6. Tính xác suất trên validation và các chỉ số.
7. Lưu model bundle, metadata, schema, cấu hình hiệu lực và thông tin chạy.
8. Gọi adapter ghi log MLflow; mức tích hợp thực tế phải xem môi trường/adapter, không suy ra máy đang có MLflow server chạy.

`scripts/make_splits.py` đọc bảng gán split có sẵn rồi xuất train/val. Script này không tự chứng minh cách chia có phân tầng hay theo thời gian. Không được mặc định báo cáo “đã stratified split” nếu chưa kiểm tra nguồn tạo bảng split.

### 5.4. Bundle thực tế trên máy

Nguồn: `artifacts/bundles/catboost-20261018T130222-seed42/metadata.json`.

| Thuộc tính | Giá trị được ghi |
|---|---|
| Phiên bản | `catboost-20261018T130222-seed42` |
| Số mẫu train | 4.930 |
| Số mẫu validation | 1.056 |
| Số vòng cây | 200 |
| Độ sâu | 6 |
| Learning rate | 0,05 |
| Seed | 42 |
| Balanced class weights | Không bật trong bundle này |
| Ngưỡng tính precision/recall/F1 | 0,5; metadata ghi ngưỡng còn tạm |

200 vòng không có nghĩa 200 lần nạp web. Depth 6 nói về độ phức tạp cây, learning rate nói mức đóng góp của từng bước, seed hỗ trợ tái lập ngẫu nhiên.

Trong tổng 7.043 hồ sơ, số train và validation ghi trên chỉ cộng thành 5.986. Phần còn lại không được tự gọi là “test đã đánh giá” nếu chưa có kết quả kiểm chứng. Metadata hiện chỉ cung cấp chỉ số validation.

### 5.5. Bundle chứa gì?

- `model.pkl`: pipeline đã học, gồm tiền xử lý và model.
- `feature_schema.json`: tên, loại và thứ tự đặc trưng.
- `metadata.json`: phiên bản, cấu hình, nhãn, số mẫu, chỉ số, phiên bản thư viện và Git.
- Có thể kèm `effective_config.yaml`: cấu hình thực tế của lần chạy.

App nạp bundle thay vì train mỗi lần mở. Nếu có nhiều bundle, mã hiện chọn model theo đường dẫn đã sắp xếp; không nên mặc định đó là model mới nhất hoặc tốt nhất. Muốn đưa vào vận hành cần cơ chế chọn phiên bản rõ ràng.

## 6. Đánh giá mô hình

### 6.1. Kết quả validation được lưu

| Chỉ số | Giá trị | Cách hiểu |
|---|---:|---|
| ROC-AUC | 0,8476 | Khả năng xếp người rời bỏ cao hơn người không rời bỏ |
| Average Precision | 0,6535 | Chất lượng xếp hạng qua các mức precision–recall |
| Precision | 0,6667 | Trong nhóm báo rời bỏ ở ngưỡng 0,5, khoảng 66,7% có nhãn rời bỏ |
| Recall | 0,5286 | Bắt được khoảng 52,9% người có nhãn rời bỏ ở ngưỡng 0,5 |
| F1 | 0,5896 | Trung bình điều hòa precision và recall |
| Brier score | 0,1344 | Sai số bình phương của xác suất; nhỏ hơn thường tốt hơn |
| Log loss | 0,4147 | Phạt dự đoán sai và quá tự tin; nhỏ hơn thường tốt hơn |

Đây không phải “độ chính xác 84,76%”. ROC-AUC và accuracy là hai thứ khác nhau. AP trong mã là `average_precision_score`, không mặc nhiên bằng diện tích tính theo hình thang của một đường PR.

### 6.2. Precision và recall qua ví dụ minh họa

Giả sử model báo 100 khách có nguy cơ và 70 người thực sự rời bỏ: precision là 70/100 = 70%. Nếu thực tế có 140 người rời bỏ nhưng chỉ bắt được 70: recall là 70/140 = 50%.

Chọn ngưỡng thấp hơn thường làm danh sách cảnh báo dài hơn, bắt được thêm người nhưng cũng có thêm cảnh báo nhầm. Không có ngưỡng duy nhất đúng cho mọi ngân sách và mục tiêu.

### 6.3. Ba ngưỡng khác nhau trong dự án

| Ngưỡng | Dùng để làm gì? |
|---|---|
| 0,5 | Chuyển xác suất thành nhãn khi tính một số metric validation |
| 40% và 70% | Chia nhóm rủi ro ở bộ lọc UI |
| `p* = C/(rV)` | Đánh giá hòa vốn của một gói cho một khách |

Khách dưới 50% vẫn có thể đáng giữ theo kinh tế. Khách trên 70% cũng không đương nhiên nhận gói nếu gói không phù hợp hoặc giá trị kỳ vọng không dương.

### 6.4. Độ tin cậy xác suất

Con số 80% là ước tính từ mô hình, không là kết quả chắc chắn của riêng một người. Muốn dùng trực tiếp trong công thức tiền tệ nên kiểm tra hiệu chuẩn: trong nhóm dự đoán khoảng 80%, tỷ lệ thực tế có gần 80% không?

Mã có Brier/log loss nhưng chưa có bằng chứng ở đây về một bước hiệu chuẩn xác suất riêng. Cần đánh giá thêm trên dữ liệu ngoài mẫu và theo thời gian trước khi áp dụng ngân sách thật.

## 7. SHAP và cách đọc giải thích

### 7.1. SHAP giải thích điều gì?

SHAP phân chia đóng góp của các đặc trưng vào dự đoán. Với một hồ sơ, nó giúp trả lời: thông tin nào đang kéo dự đoán lên hoặc xuống so với mức nền của model?

Trong dự án, hàm `explain_single_customer_shap()` tiền xử lý một hồ sơ, tạo `catboost.Pool`, rồi gọi `get_feature_importance(type="ShapValues")`. Đây là API native của CatBoost; không phải gọi một mô hình ngôn ngữ để đoán nguyên nhân.

### 7.2. SHAP dương và âm

- Giá trị dương: đóng góp đẩy điểm dự đoán về phía rời bỏ.
- Giá trị âm: đóng góp kéo điểm về phía không rời bỏ.
- Độ lớn tuyệt đối: mức đóng góp mạnh/yếu trong cách phân rã đó.

Với đầu ra phân loại nhị phân raw hiện dùng, các đóng góp cộng trên thang điểm raw/log-odds. **SHAP +0,5 không có nghĩa xác suất tăng 50 điểm phần trăm.** Tổng raw score mới được biến đổi sang xác suất.

```text
raw score = base value + tổng SHAP của các đặc trưng
p = 1 / (1 + exp(-raw score))
```

Ví dụ minh họa: raw score 0 cho p=50%; raw score 1 cho p≈73,1%. Chênh lệch 1 đơn vị raw vì thế không bằng 100% xác suất. Nếu muốn diễn giải một waterfall đầy đủ phải có cả base value và toàn bộ đóng góp; top vài yếu tố không cộng thành toàn bộ dự đoán.

API CatBoost trả một cột cuối là giá trị nền; hàm hiện tại tách cột đó nhưng không trả về trong bảng SHAP cho UI. Do đó bảng hiện chủ yếu dùng xếp đóng góp, không là bản tái dựng đầy đủ raw score. [Tài liệu SHAP của CatBoost](https://catboost.ai/docs/en/concepts/shap-values).

### 7.3. Phân biệt ba loại biểu đồ

| Loại | Câu hỏi trả lời | Dữ liệu/thuật toán |
|---|---|---|
| Tỷ lệ rời bỏ theo hợp đồng/Internet… | Trong dữ liệu đã ghi nhận, nhóm nào có tỷ lệ rời bỏ cao? | Thống kê nhãn CSV |
| Độ quan trọng model toàn cục | Model nhìn chung dựa nhiều vào yếu tố nào? | `clf.feature_importances_` |
| SHAP cá nhân | Hồ sơ cụ thể này bị đẩy dự đoán lên/xuống bởi yếu tố nào? | Native CatBoost ShapValues |

**Điểm cần nói đúng:** biểu đồ toàn cục hiện tại không phải trung bình trị tuyệt đối SHAP của cả tệp upload. Nó lấy độ quan trọng sẵn từ model; với bài toán phân loại này thường là PredictionValuesChange. Đổi CSV không đồng nghĩa model importance sẽ thay đổi. [Tài liệu feature importance](https://catboost.ai/docs/en/concepts/fstr).

### 7.4. Không suy diễn thành nguyên nhân

Nếu hợp đồng theo tháng đi kèm dự đoán cao, chưa thể kết luận chỉ cần đổi hợp đồng sẽ làm rủi ro giảm đúng một lượng bằng SHAP. Có thể tồn tại yếu tố chưa đo và khác biệt giữa các nhóm khách.

SHAP dùng để gợi ý nhân viên kiểm tra hồ sơ và hỏi đúng vấn đề. Hiệu quả gói ưu đãi phải đo bằng dữ liệu can thiệp thực tế. UI đã bỏ chữ “Local TreeSHAP” khỏi giải thích chính để dễ hiểu; thuật toán bên dưới vẫn còn.

Nếu không tính được SHAP, code có thể trả không có kết quả. Không có giải thích không có nghĩa mọi đóng góp đều bằng 0; cần kiểm tra model và dữ liệu tương thích.

## 8. CLV và giá trị bảo vệ

### 8.1. CLV là gì?

CLV thường chỉ giá trị kinh tế kỳ vọng khách hàng đem lại trong quan hệ với doanh nghiệp. Tính đầy đủ có thể cần thời gian tồn tại, dòng tiền, chi phí, chiết khấu và hành vi tương lai.

Trong dự án này dùng **Proxy CLV**, tức đại lượng thay thế đơn giản:

```text
V = MonthlyCharges × H × m
```

- `V`: giá trị đóng góp ước tính có thể bảo vệ, đơn vị USD.
- `H`: kỳ hạn giả định, số tháng.
- `m`: tỷ lệ lợi nhuận đóng góp trên doanh thu, ví dụ 0,5.

Ví dụ cước 90 USD/tháng, 12 tháng, biên lợi nhuận 50%: V = 90 × 12 × 0,5 = 540 USD.

540 USD không phải số tiền khách đã thanh toán, cũng chưa phải lợi ích do chăm sóc. Nó là nền giá trị để tính phần rủi ro có thể giảm.

### 8.2. Những điều công thức chưa mô hình hóa

Chưa xét chiết khấu tiền theo thời gian, thời điểm khách rời bỏ trong kỳ, tăng/giảm cước, chi phí từng loại khách hoặc mô hình sống sót theo tháng. H=12 là kỳ hạn tính kinh tế, **không tự chứng minh p là xác suất rời bỏ trong đúng 12 tháng**.

Đây là giả định đơn giản hóa quan trọng khi thuyết trình. Muốn kết hợp xác suất và giá trị thật chặt cần căn chỉnh cùng cửa sổ thời gian hoặc chuyển sang mô hình survival theo tháng.

### 8.3. Tránh trừ ưu đãi hai lần

Code dùng cước ban đầu để tính V; chi phí ưu đãi được trừ ở công thức chi phí gói. Nếu đã giảm cước khi tính V lại trừ toàn bộ ưu đãi vào chi phí có thể trừ trùng. Tài liệu và giao diện cần nhất quán cùng quy ước.

## 9. Các phương án A0–A3

Tham số dưới đây là **mặc định trong mã**, có thể chỉnh ở Kịch bản kinh tế. Chúng là giả định, không được CatBoost học từ CSV.

| Gói | Nội dung | Chi phí liên hệ c | Ưu đãi f | Chấp nhận u | Hiệu quả khi chấp nhận e | Chi phí kỳ vọng C | Giảm rủi ro tương đối r |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | Không chọn gói trả phí | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | Hỗ trợ kỹ thuật và bảo mật chủ động | 2 | 15 | 40% | 25% | 8 USD | 10% |
| A2 | Tư vấn hợp đồng và thanh toán tự động | 2 | 20 | 35% | 40% | 9 USD | 14% |
| A3 | Ưu đãi giảm cước với cam kết dài hạn | 3 | 40 | 40% | 50% | 19 USD | 20% |

### 9.1. Điều kiện áp dụng thực tế trong code

| Gói | Điều kiện |
|---|---|
| A0 | Có cho mọi khách đủ điều kiện giữ chân |
| A1 | Có Internet **và** thiếu hỗ trợ kỹ thuật **hoặc** thiếu bảo mật trực tuyến |
| A2 | Hợp đồng theo tháng **hoặc** thanh toán bằng Electronic check/Mailed check |
| A3 | Hợp đồng theo tháng **và** cước tháng từ 50 USD trở lên |

Viết A1 chính xác theo ngoặc: `InternetService != No AND (TechSupport == No OR OnlineSecurity == No)`.

Khách có thể đủ điều kiện nhiều gói. Hệ thống tính từng gói hợp lệ; không gán tất cả cùng lúc. Nếu chưa đáp ứng luật, gói không được xem là lựa chọn hợp lệ dù xét tiền có vẻ hấp dẫn.

### 9.2. Tại sao tách u và e?

Ví dụ A3: dự kiến 40% người nhận đồng ý; trong nhóm đồng ý, rủi ro giảm tương đối 50%. Trên toàn bộ nhóm được chào gói, mức giảm tương đối bình quân được giả định là 40% × 50% = 20%.

Đó không phải “40% số khách chắc chắn được cứu”, cũng không phải giảm 50 điểm phần trăm trên mọi khách.

## 10. Công thức kinh tế

### 10.1. Bảng ký hiệu

| Ký hiệu | Nghĩa | Đơn vị |
|---|---|---|
| p | Rủi ro do model ước tính trước can thiệp | Tỷ lệ 0–1 |
| V | Proxy CLV | USD |
| c | Chi phí liên hệ cho một người được chào gói | USD |
| f | Chi phí ưu đãi nếu người đó chấp nhận | USD |
| u | Xác suất chấp nhận | Tỷ lệ |
| e | Mức giảm rủi ro tương đối khi chấp nhận | Tỷ lệ |
| r | Mức giảm rủi ro tương đối hiệu quả, u×e | Tỷ lệ |
| C | Chi phí kỳ vọng gói, c+u×f | USD |
| B | Lợi ích gộp kỳ vọng tăng thêm | USD |
| ΔEV | Giá trị ròng kỳ vọng tăng thêm | USD |
| p* | Ngưỡng rủi ro hòa vốn của gói | Tỷ lệ |
| Budget | Trần tổng chi phí kỳ vọng | USD |

Để tránh nhầm, trong phần này **B là lợi ích**, còn trần tiền ghi là **Budget**.

### 10.2. Chi phí kỳ vọng

```text
C = c + u × f
```

A3: C = 3 + 0,4 × 40 = 19 USD. Nếu mời 100 người: liên hệ dự kiến 300 USD, ưu đãi dự kiến 40 người × 40 USD = 1.600 USD, tổng 1.900 USD.

Chi phí thực tế có thể cao hơn/thấp hơn vì số người đồng ý thực tế khác dự kiến. Nếu phải đảm bảo một trần chi tiền cứng, chỉ khống chế chi phí kỳ vọng chưa đủ; cần dự phòng hoặc ràng buộc theo trường hợp xấu hơn.

### 10.3. Rủi ro sau gói

```text
r = u × e
p_after = p × (1-r)
Giảm xác suất tuyệt đối = p-p_after = p×r
```

Nếu p=80%, r=20% thì p_after=64%: giảm 16 điểm phần trăm, tương đương giảm tương đối 20%. Không được lấy 80%-20%=60%.

`p_after` là kết quả mô phỏng công thức; code không đổi vài trường hồ sơ rồi gọi CatBoost để chứng minh can thiệp thành công.

### 10.4. Lợi ích gộp và giá trị ròng

```text
B = p × r × V
ΔEV = B-C
```

Có thể hiểu qua hai kịch bản:

```text
Giá trị kỳ vọng không làm gì = (1-p)×V
Giá trị kỳ vọng sau gói = (1-p_after)×V-C
Chênh lệch = (p-p_after)×V-C = p×r×V-C
```

Đây là **giá trị tăng thêm so với A0**, không phải toàn bộ doanh thu của khách. Không cần nhân thêm `(1-p)` một lần nữa vào B; như vậy sẽ thay đổi mô hình đã định nghĩa.

Chọn gói có ΔEV>0 mới có lợi theo giả định. Nếu mọi gói hợp lệ có ΔEV≤0, chọn A0 với ΔEV=0. Trường hợp bằng 0 không được coi là lợi ích dương.

### 10.5. Ngưỡng hòa vốn

```text
p* = C/(r×V), nếu r×V>0
```

p>p* thì gói có ΔEV dương; p=p* hòa vốn; p<p* thì âm. Nếu p*>1, gói không có giá trị dương trong miền xác suất 0–1 theo cấu hình đó. Nếu mẫu số bằng 0, ngưỡng không xác định; UI nên hiện dấu gạch thay vì báo 0%.

### 10.6. ROI

```text
ROI = tổng ΔEV / tổng C
```

Nếu chi phí 100 USD và giá trị ròng 150 USD, ROI=150%, lợi ích gộp là 250 USD. Chưa thể nói đã thực thu 150 USD. Nếu tổng chi phí bằng 0 thì tỷ lệ này không xác định, không nên chia cho 0 hoặc hiện 0% tùy tiện.

## 11. Ví dụ tính từ đầu đến cuối

**Ví dụ minh họa**, không phải hồ sơ khách thật: một khách chưa rời bỏ, tenure>0, hợp đồng theo tháng, cước 90 USD, có Internet và chưa có TechSupport. Model cho p=80%. Chọn H=12, m=50%, nên V=540 USD. Khách này hợp lệ cả A1, A2, A3.

| Phương án | C | r | p_after | B=p×r×540 | ΔEV=B-C | ΔEV/C |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 0 | 0 | 80% | 0 | 0 | Không áp dụng |
| A1 | 8 | 10% | 72% | 43,20 | 35,20 | 4,40 |
| A2 | 9 | 14% | 68,8% | 60,48 | 51,48 | 5,72 |
| A3 | 19 | 20% | 64% | 86,40 | 67,40 | 3,55 |

Đơn vị các cột tiền là USD. Nếu xét riêng khách và muốn giá trị ròng lớn nhất, A3 tốt nhất trong ví dụ: 67,40>51,48>35,20.

A2 có tỷ số giá trị/chi phí cao nhất, nhưng ILP không tối đa hóa tỷ số. Nếu chỉ có khách này và đủ 19 USD, nó chọn A3. Trên nhiều khách, nó có thể chọn A2 nếu khoản tiết kiệm tạo thêm giá trị lớn hơn ở người khác.

Ngưỡng hòa vốn cho ví dụ:

- A1: 8/(0,1×540) ≈ 14,81%.
- A2: 9/(0,14×540) ≈ 11,90%.
- A3: 19/(0,2×540) ≈ 17,59%.

Với một khách khác có p=10% và cùng V, cả ba gói đều âm theo giả định. Không tặng ưu đãi không có nghĩa bỏ mặc; A0 chỉ nói hệ thống chưa đề xuất gói trả phí trong mô hình này.

## 12. Phân bổ ngân sách

### 12.1. Bài toán muốn giải

Với mỗi khách i và gói k, đặt x(i,k)=1 nếu chọn. Mục tiêu kinh tế là:

```text
Tối đa hóa tổng x(i,k) × ΔEV(i,k)
với tổng x(i,k) × C(i,k) ≤ Budget
và mỗi khách có tối đa một gói trả phí hợp lệ.
```

Đây là dạng ba-lô đa lựa chọn. Giữa hai kế hoạch, phương án có nhiều khách hơn chưa chắc có giá trị ròng lớn hơn. Ngược lại, ROI cao chưa chắc đồng nghĩa tổng giá trị ròng lớn nhất.

### 12.2. Bộ giải ILP / HiGHS

Bản demo-06_02 thay hoàn toàn Greedy bằng `scipy.optimize.milp` (HiGHS). Mỗi cặp khách–gói hợp lệ có ΔEV dương là một biến nhị phân. Tối thiểu hóa -ΔEV tương đương tối đa hóa tổng ΔEV. Ma trận thưa có một hàng trần tổng chi phí kỳ vọng và các hàng giới hạn mỗi khách tối đa một gói.

Đặt `mip_rel_gap=0`, giới hạn 30 giây mỗi lần giải. Chỉ công bố khi status=0 và kiểm tra lại tính nguyên, ngân sách, không trùng khách, mục tiêu và gap. Người không được chọn có A0. Không có Greedy hoặc fallback gần đúng. Hết thời gian/chưa chứng nhận tối ưu thì app báo lỗi, không áp dụng kịch bản mới.

Tối ưu ở đây nằm trong mô hình đã khai báo và sai số số học, không là cam kết lợi nhuận thực tế, không tối đa hóa số người hay ROI. Nhiều kế hoạch có thể cùng giá trị tối ưu.

### 12.3. Vì sao có thể còn dư tiền?

Ngân sách là trần, không bắt buộc chi hết. Có thể mọi lựa chọn có lợi nhất đã được chọn, hoặc khoản dư không đủ cho một thay đổi hợp lệ cải thiện tổng giá trị. ILP xét đồng thời lựa chọn gói và phân phối ngân sách cho cả tệp, không bị khóa vào gói đã chọn ở một lượt duyệt tỷ số.

### 12.4. Xét riêng và xét cả chiến dịch

Xét riêng chọn gói hợp lệ có ΔEV dương lớn nhất, không có trần ngân sách chung. ILP chọn tổ hợp cho cả chiến dịch. Một người có thể nhận A2 thay A3 nếu tiền tiết kiệm tạo lợi ích lớn hơn ở người khác. Không chọn một gói vừa đắt hơn vừa kém giá trị hơn một gói khác của cùng khách nếu không có ràng buộc bổ sung. Phần chính của hồ sơ, danh sách, nút duyệt, CSV và snapshot đều dùng cùng kế hoạch ILP.

### 12.5. Đối chiếu và số liệu thực nghiệm

Bộ vét cạn vẫn làm oracle độc lập trên mẫu nhỏ (không quá 12 người), không phải fallback vận hành. `compare_ilp_vs_optimal` đối chiếu ILP với vét cạn; chênh lệch phải gần 0 trong sai số số học.

Đo với 7.043 hồ sơ, 5.163 khách đủ điều kiện, model catboost-20261018T130222-seed42, kỳ hạn 12 tháng, biên lợi nhuận 50%, ngân sách 15.000 USD:

| Phiên bản | Chi phí | Giá trị ròng kỳ vọng | ROI | Khách được chọn | A3 |
|---|---:|---:|---:|---:|---:|
| demo-06_01 từ lịch sử Git | 15.000 | 27.503,41 | 183,36% | 1.679 | 0 |
| ILP demo-06_02 | 15.000 | 29.864,86 | 199,10% | 1.288 | 345 |

ILP tăng 2.361,45 USD giá trị ròng kỳ vọng, lần đo khoảng 1,69 giây và gap=0. Thời gian thay đổi theo máy/lần chạy. Chi tiết ở `docs/ket-qua-doi-chieu-ilp.json`. Bản cũ chỉ đọc từ lịch sử Git để đo, không giữ lại thuật toán trong ứng dụng.

## 13. Phân tích độ nhạy

Mục đích: xem kết luận kinh tế thay đổi thế nào khi giả định thay đổi. Ví dụ nếu lợi nhuận trên doanh thu chỉ 20% thay vì 50%, các ưu đãi còn đáng chi không?

Phần mặc định trên trang ngân sách thử các mức 20%, 30%, 40%, 50% và mức đang chọn nếu khác; giữ nguyên ngân sách, kỳ hạn và tham số gói. Ở mỗi mức, hệ thống tính lại V, các lựa chọn và phân bổ. Nó không ghi đè kịch bản hiện tại.

Khi m giảm, V giảm, nên lợi ích gộp của cùng một khách–gói giảm. Một số gói có thể mất lợi ích dương; số khách và cách chia gói có thể đổi. Khi tăng biên lợi nhuận với cùng ngân sách và điều kiện, giá trị tối ưu không giảm; số người và loại gói vẫn có thể thay đổi theo bậc.

Ví dụ H=12, cước 90: V=216 USD ở m=20%, thay vì 540 USD ở m=50%. Rủi ro p của CatBoost vẫn giữ nguyên nếu chỉ đổi m. Đây là phân tích kinh tế, không phải một lần huấn luyện AI mới.

API vẫn có chế độ tham khảo không giới hạn ngân sách; phải ghi đúng phạm vi khi trình bày, không trộn số của nó với kế hoạch đang dùng.

## 14. Các màn hình và quy trình sử dụng

### 14.1. Tổng quan

Xem khách đủ điều kiện, khách được chọn, chi phí, lợi ích ròng, ROI, phân bổ gói và lợi ích–chi phí. Các phần phân tích sâu và danh sách ưu tiên có thể mở rộng khi cần. Đây là bức tranh kế hoạch, không phải báo cáo doanh thu đã thu.

### 14.2. Phân tích rời bỏ

Các biểu đồ theo hợp đồng, Internet, hỗ trợ kỹ thuật và thanh toán thống kê nhãn thật trong CSV. Mỗi tỷ lệ cần đọc cùng số người của nhóm. Một nhóm nhỏ có tỷ lệ cao chưa chắc đáng kết luận mạnh. Phần độ quan trọng toàn cục nằm trong mục mở rộng.

### 14.3. Khách hàng

Mở từ menu sẽ tra cứu toàn bộ khách **đủ điều kiện**, không phải toàn bộ dòng CSV. Có tìm mã, lọc đã/chưa được chọn, từng gói, rủi ro và hợp đồng; chọn 10/25/50 dòng mỗi trang.

Mở hồ sơ để xem gói hiện tại, chi phí, giá trị kỳ vọng, yếu tố từ hồ sơ và nút duyệt đúng gói. So sánh phương án, thông tin model và kịch bản trao đổi nằm trong phần mở rộng.

### 14.4. Phân bổ ngân sách và chiến dịch đã lưu

Trang ngân sách tập trung vào tiền và phương án. Danh sách xem nhanh đóng mặc định, tối đa 10 người. “Xem toàn bộ khách được chọn” dẫn sang trang Khách hàng với bộ lọc đã chọn, xóa các bộ lọc cũ để không che mất người trong kế hoạch.

**Hai bảng không dùng hai model khác nhau:** cùng khách trong cùng kế hoạch phải có gói và số tiền giống nhau. Khác biệt là mục đích và phạm vi hiển thị.

Tab Đã lưu mở snapshot của lần lưu trước. Thay kịch bản hiện tại không tự thay số của chiến dịch cũ. Vì vậy khác số giữa một chiến dịch cũ và màn hình hiện tại có thể là đúng.

### 14.5. Dữ liệu và thiết lập

Chọn tệp CSV, kiểm tra và áp dụng: app đọc cấu trúc, chuẩn hóa dữ liệu, chấm điểm bằng model hiện tại rồi tính lại kế hoạch. Chưa chọn tệp thì không gửi được. Tệp sai không được coi là đã áp dụng thành công.

Trang này còn có thông tin nguồn dữ liệu, kịch bản và lịch sử tác vụ dự báo. Không dùng thao tác upload như một cách huấn luyện model.

### 14.6. Duyệt và lưu khác nhau thế nào?

| Thao tác | Tác dụng |
|---|---|
| Duyệt gói trong hồ sơ | Ghi nhận xem xét của nhân viên trong phiên backend |
| Lưu chiến dịch | Lưu snapshot phân bổ và giả định vào DB |
| Xuất CSV | Tạo danh sách cho bước triển khai tiếp theo |
| Gửi ưu đãi/gọi khách | Chưa được ứng dụng tự thực hiện |

Nút duyệt kiểm tra đúng mã gói và phiên bản kế hoạch. Khi kịch bản thay đổi, yêu cầu cũ bị từ chối để tránh duyệt nhầm dữ liệu cũ. Lưu chiến dịch giữ toàn bộ phân bổ và ghi thêm mã khách đã duyệt trong giả định; không chỉ lưu mỗi nhóm đã bấm duyệt.

### 14.7. Một lần sử dụng đề xuất

1. Chọn và kiểm tra CSV.
2. Kiểm tra model và kỳ hạn/biên lợi nhuận.
3. Xem dữ liệu quan sát và rủi ro.
4. Chỉnh ngân sách/giả định rồi áp dụng.
5. Xem kết quả theo gói và độ nhạy.
6. Mở nhóm được chọn, đọc hồ sơ và duyệt khi phù hợp.
7. Lưu chiến dịch có tên dễ nhận biết.
8. Xuất CSV, chuyển cho quy trình chăm sóc thực tế.
9. Sau triển khai, thu kết quả thật để đánh giá; bước thu và học lại hiệu quả can thiệp là hướng cần bổ sung.

## 15. Kiến trúc và lưu trữ

### 15.1. Các lớp phần mềm

| Lớp | Thành phần | Việc làm |
|---|---|---|
| Giao diện | HTML/JS, Tabler, Ocean Depths, Plotly | Hiển thị và nhận thao tác |
| HTTP | FastAPI trong `entrypoints/tabler` | Kết nối UI với nghiệp vụ |
| Điều phối | `Workbench` | Nạp dữ liệu/model, tính kế hoạch, bảo vệ phiên bản |
| Nghiệp vụ | `modules/retention`, `campaigns`, `datasets` | Luật gói, công thức, kiểm tra và chiến dịch |
| ML | `ml/training`, `explainability`, predictor adapter | Train, nạp bundle, dự báo và SHAP |
| Lưu trữ/tác vụ | SQLite repositories, task queue, worker | Snapshot, kết quả chấm điểm và trạng thái job |
| Desktop | Electron wrapper | Mở giao diện local như cửa sổ ứng dụng |

UI không tự tính một phiên bản công thức tiền tệ riêng trong JavaScript. Mục tiêu là dùng chung lớp Python để tránh hai màn hình cho hai số khác nhau.

### 15.2. File lưu cái gì?

| Đường dẫn trong dự án | Nội dung |
|---|---|
| `data/telco_churn.csv` | Dữ liệu nền |
| `data/tabler-ui-state.json` | Kịch bản và tham chiếu tệp đang chọn |
| `data/tabler-uploads/` | CSV được nạp vào app |
| `data/campaigns.db` | Chiến dịch, giả định và snapshot kết quả |
| `data/predictions.db` | Kết quả chấm điểm theo hạ tầng scoring |
| `data/task_queue.db` | Tác vụ và trạng thái xử lý |
| `artifacts/bundles/` | Model, schema, metadata |

Hạ tầng có adapter/cấu hình khác nhưng không nên nói bản demo hiện bắt buộc PostgreSQL hoặc một dịch vụ cloud. Luồng đang mô tả dùng file và SQLite trên máy.

### 15.3. Job, worker và chống chạy trùng

Job là một yêu cầu công việc, ví dụ chấm điểm hàng loạt. Queue giữ yêu cầu và trạng thái. Worker lấy job, gọi predictor và lưu kết quả.

Khóa idempotency giúp cùng yêu cầu không vô tình tạo nhiều job giống nhau. Lỗi tạm thời có thể được thử lại có giới hạn; lỗi dữ liệu/schema cần sửa đầu vào. Đây là khả năng của hạ tầng queue/worker; không nên suy ra chỉ mở web là đã có một đội worker phân tán chạy liên tục.

Lưu chiến dịch cũng có kiểm tra request và version ở lớp workbench. Đọc lịch sử không tự tạo chiến dịch hay chuyển trạng thái xuất. Bấm xuất là thao tác riêng. Nhiều mục cũ trong danh sách có thể là lịch sử thật, không nên tự xóa vì nghĩ là bản trùng.

### 15.4. Giao diện, font và giấy phép

Bản mới dùng Tabler, màu Ocean Depths và font Inter có tiếng Việt; Plotly dùng cho biểu đồ. Bản Streamlit cũ vẫn còn để đối chiếu. Mẫu Frappe từng được xem xét nhưng không phải nền giao diện đã chốt.

Giữ file LICENSE/ghi công của các thư viện được phân phối; không lấy giấy phép MIT của Tabler để suy ra mọi thư viện đi kèm đều cùng giấy phép. Xem các LICENSE trong thư mục vendor và tài liệu app trước khi phát hành.

## 16. Chạy dự án và kiểm tra

### 16.1. Mở bản web hiện tại trên Windows

Trong PowerShell tại thư mục dự án:

```powershell
.venv\Scripts\python.exe -X utf8 app-cua-toi/run-web.py --port 8507
```

Mở trình duyệt tại `http://127.0.0.1:8507/`. Dùng Ctrl+C ở cửa sổ chạy để dừng server. Nếu cổng đã có server hoạt động, kiểm tra trước thay vì mở nhiều tiến trình cùng cổng.

### 16.2. Kiểm tra

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest tests -q
cd app-cua-toi
npm run check
```

Lần kiểm tra toàn bộ trước lần viết này có 83 test qua. Sau thay đổi thu gọn bảng gần nhất, đã kiểm tra cú pháp JavaScript và các luồng chuyển trang/bộ lọc trực tiếp; không tuyên bố đã chạy lại toàn bộ test cho lần viết tài liệu này.

Test bao phủ các nhóm: công thức giữ chân, điều kiện gói, ngân sách và so sánh tối ưu nhỏ, bundle, dữ liệu, scoring/job, snapshot chiến dịch, API và sự nhất quán danh sách–hồ sơ–duyệt–CSV. Test dùng dữ liệu/DB tạm để tránh làm hỏng lịch sử người dùng.

### 16.3. Huấn luyện lại khi nào?

Chỉ khi cần cập nhật mô hình với dữ liệu/thiết kế đánh giá phù hợp. Một lệnh minh họa cho CLI đã có là:

```powershell
.venv\Scripts\python.exe -m churn_retention.entrypoints.cli.train --config configs/train_config.yaml --model-type catboost --train-path data/processed/train.csv --val-path data/processed/val.csv --out-dir artifacts/bundles --seed 42
```

Hai tệp train/val phải được chuẩn bị trước; đây không phải xác nhận chúng đang có trên máy. Không train lại chỉ để đổi màu giao diện hoặc đổi ngân sách. Giữ bundle cũ và đánh giá bundle mới trước khi thay model đang dùng.

### 16.4. Desktop và đóng gói

`app-cua-toi` có Electron wrapper và script đóng gói trong package.json. Xem README của app để chạy đúng môi trường. Bản wrapper hiện cần backend Python/repo; có lệnh tạo installer không đồng nghĩa đã có ứng dụng Windows độc lập mang sang máy khác là chạy ngay. Muốn phát hành cần đóng gói backend và kiểm tra trên máy Windows sạch.

## 17. Giới hạn và hướng phát triển

### 17.1. Những điểm phải nói thẳng

1. **p là dự báo**, không phải kết quả chắc chắn và chưa gắn chắc với kỳ hạn CLV.
2. **SHAP giải thích model**, không chứng minh nguyên nhân hay hiệu quả hành động.
3. **CLV là proxy**, chưa là CLV chiết khấu/survival đầy đủ.
4. **u và e là giả định**, chưa học hiệu quả can thiệp từ dữ liệu thực nghiệm.
5. **Ngân sách khống chế chi phí kỳ vọng**, chưa bảo đảm chi thực tế không vượt trần.
6. **ILP tối ưu trong mô hình**, phụ thuộc giả định và sai số số học; hết thời gian thì không công bố nghiệm chưa chứng nhận.
7. **Chỉ số đã nêu là validation**, chưa chứng minh tổng quát hóa trên dữ liệu tương lai.
8. **Schema demo cần Churn**, cần tách lại khi đưa vào scoring vận hành thật.
9. **Duyệt không gửi**, snapshot không chứng minh chiến dịch đã triển khai.
10. **Bản desktop chưa độc lập hoàn toàn**, cần kiểm tra phân phối và phụ thuộc.

### 17.2. Hướng cải tiến theo thứ tự có ích

| Hướng | Lợi ích |
|---|---|
| Chốt định nghĩa churn và cửa sổ thời gian | Xác suất và CLV cùng ý nghĩa thời gian |
| Chia theo thời gian, kiểm tra leakage và hiệu chuẩn | Tin được xác suất khi quy đổi ra tiền |
| Có nhóm đối chứng và ghi nhận chấp nhận/kết quả | Ước lượng u/e bằng dữ liệu thay vì đoán |
| Uplift/causal modeling | Chọn người được lợi nhờ can thiệp, không chỉ người có rủi ro cao |
| Tối ưu thời gian giải và thêm ràng buộc | Mở rộng ILP cho quy mô/chính sách phức tạp |
| Chi phí dự phòng, năng lực tổng đài và hạn mức voucher | Kế hoạch sát vận hành hơn |
| Theo dõi drift, hiệu quả thực và lịch model | Biết khi nào phải huấn luyện/cấu hình lại |
| Phân quyền, nhật ký, bảo vệ hồ sơ và backup | Dùng dữ liệu khách thật có kiểm soát |

Đặc biệt, người có nguy cơ cao có thể là người vẫn bỏ đi dù nhận ưu đãi. Dữ liệu kết quả can thiệp giúp phân biệt người “có thể thuyết phục” với người chỉ đơn giản là “rủi ro cao”.

## 18. Câu hỏi thường gặp và bảo vệ đề tài

**Dự án là dự đoán hay quản lý chiến dịch?**  
Là hệ thống hỗ trợ quyết định: dự báo là đầu vào, sau đó giải thích và đánh giá kinh tế để lập kế hoạch chiến dịch.

**Vì sao không gọi cho tất cả người trên 70%?**  
Vì còn giá trị khách, điều kiện gói, chi phí, hiệu quả giả định và ngân sách. Chỉ dùng p bỏ qua các yếu tố này.

**CatBoost có tự nghĩ ra A1–A3 không?**  
Không. Người xây hệ thống định nghĩa gói và điều kiện; model chỉ cung cấp p. Lớp kinh tế tính giá trị từng gói.

**SHAP bảo thiếu TechSupport gây rời bỏ, vậy cấp là xong?**  
Không thể kết luận như vậy. SHAP chỉ cho thấy đóng góp trong dự đoán; cần hỏi thực tế và đo hiệu quả can thiệp.

**Rủi ro sau gói 64% có phải CatBoost vừa dự đoán lại?**  
Không. Đó là 80%×(1-20%) trong ví dụ mô phỏng.

**Giá trị ròng 3.911 USD có phải lãi đã thu?**  
Không. Đó là ước tính theo giả định của kế hoạch. Phải có kết quả chiến dịch thật mới đánh giá thực thu.

**Sao A3 giá trị ròng lớn hơn nhưng kế hoạch chọn A2?**  
Vì ILP chọn tổ hợp cho cả chiến dịch. Phần tiết kiệm từ A2 có thể tạo thêm giá trị lớn hơn ở người khác. Nếu chỉ xét một người và đủ ngân sách, ILP chọn gói có ΔEV lớn nhất.

**Sao mở Khách hàng thấy nhiều hơn bên ngân sách?**  
Khách hàng mặc định gồm cả A0 trong nhóm đủ điều kiện; ngân sách xem nhanh chỉ người có A1–A3. Bấm “Xem toàn bộ khách được chọn” thì bộ lọc sẽ khớp.

**A0 có nghĩa khách đã rời bỏ không?**  
Không. A0 là người đủ điều kiện nhưng chưa nhận gói trả phí trong kế hoạch. Người đã rời bỏ bị loại từ bước chọn đối tượng giữ chân.

**Nếu tăng ngân sách thì tất cả khách sẽ được chọn không?**  
Không. Chỉ cặp hợp lệ có ΔEV dương mới được xét. Không buộc tiêu hết tiền hoặc chọn người không có lợi theo giả định.

**Có thể dùng dữ liệu của một cửa hàng hoàn toàn khác không?**  
Không chỉ bằng cách đổi tên cột. Model đã học đặc trưng Telco; lĩnh vực khác cần thiết kế lại nhãn, đặc trưng, huấn luyện, CLV và gói.

**Nếu sửa e từ 50% lên 90%, model tốt hơn chưa?**  
Chưa. Bạn chỉ thay giả định mô phỏng hiệu quả gói; chất lượng dự báo CatBoost không tự tăng.

**Nói ngắn trong một phút như thế nào?**  
“Dự án sử dụng dữ liệu khách hàng thuê bao để dự báo rủi ro rời bỏ bằng CatBoost. SHAP giúp giải thích các yếu tố trong từng hồ sơ. Từ cước, kỳ hạn và biên lợi nhuận, hệ thống ước tính giá trị khách hàng; kết hợp chi phí và hiệu quả giả định để tính lợi ích tăng thêm của các gói chăm sóc. Sau đó ILP chọn tổ hợp khách và gói tối đa tổng giá trị ròng trong ngân sách. Người dùng xem xét hồ sơ, lưu kế hoạch và xuất danh sách. Kết quả là hỗ trợ quyết định và mô phỏng, chưa phải bằng chứng lợi nhuận thực tế hay hiệu quả nhân quả.”

## 19. Từ điển thuật ngữ

| Thuật ngữ | Nghĩa trong dự án |
|---|---|
| Churn | Rời bỏ/ngừng dịch vụ theo nhãn của dữ liệu |
| Retention | Hoạt động giữ chân khách |
| Feature | Thông tin đầu vào model |
| Target/label | Nhãn cần dự đoán, ở đây là Churn |
| Training | Quá trình học model từ dữ liệu có nhãn |
| Inference/scoring | Dùng model đã học để tính dự đoán |
| Bundle | Gói model + tiền xử lý + schema + metadata |
| Baseline | Phương án/mô hình để đối chiếu; A0 là baseline không làm gói |
| SHAP | Cách quy đóng góp đặc trưng vào dự đoán |
| CLV | Giá trị khách hàng; bản hiện tại dùng proxy theo kỳ hạn |
| Contribution margin | Tỷ lệ đóng góp còn lại trên doanh thu theo giả định |
| Expected value | Trung bình kỳ vọng theo xác suất, không là bảo đảm |
| Breakeven | Hòa vốn: lợi ích bằng chi phí |
| ILP | Quy hoạch tuyến tính nguyên; trong dự án lựa chọn là biến nhị phân |
| Snapshot | Bản chụp dữ liệu/kết quả ở thời điểm lưu |
| Idempotency | Gửi lại cùng yêu cầu không vô tình tạo thêm cùng công việc |
| Calibration | Mức khớp giữa xác suất dự báo và tần suất thực tế |
| Leakage | Đưa thông tin không được phép biết tại lúc dự báo vào quá trình học/đánh giá |
| Drift | Dữ liệu hoặc quan hệ dự báo thay đổi theo thời gian |
| Uplift | Mức thay đổi kết quả do can thiệp so với không can thiệp |

## 20. Bản đồ mã nguồn và tài liệu tham khảo

Các đường dẫn dưới đây tính từ thư mục gốc dự án. Có thể tìm tên hàm để kiểm tra lại khi code thay đổi.

| Muốn kiểm chứng | Đọc |
|---|---|
| Danh sách đặc trưng và tham số | `configs/train_config.yaml` |
| Huấn luyện, nhãn và metric validation | `src/churn_retention/workflows/train_model.py` |
| Chia tệp từ split có sẵn | `scripts/make_splits.py` |
| CatBoost/Logistic pipeline | `src/churn_retention/ml/training/catboost_model.py`, `baseline.py` |
| Metric chính xác trong code | `src/churn_retention/ml/training/metrics.py` |
| Nạp/lưu bundle | `src/churn_retention/ml/training/bundle.py` |
| Chấm điểm | `src/churn_retention/adapters/predictor/bundle_predictor.py` |
| SHAP và importance | `src/churn_retention/ml/explainability/shap_explainer.py` |
| Công thức đơn lẻ | `src/churn_retention/modules/retention/policy.py` |
| Điều kiện gói, tính toàn bộ lựa chọn | `src/churn_retention/modules/retention/use_cases.py` |
| ILP và oracle vét cạn | `src/churn_retention/modules/retention/budget.py` |
| Diễn giải/tư vấn | `src/churn_retention/modules/retention/service_advisor.py` |
| API và kế hoạch hiện tại | `src/churn_retention/entrypoints/tabler/app.py`, `service.py` |
| Kiểm tra CSV | `src/churn_retention/modules/datasets/validate.py` |
| Snapshot, CSV, DB | `src/churn_retention/modules/campaigns/`, `adapters/database/campaigns/` |
| Tác vụ | `src/churn_retention/adapters/task_queue/`, `entrypoints/worker/` |
| UI và luồng lọc | `app-cua-toi/web/app.js`, `views.js`, `profile.js` |
| Màu/font/bố cục | `app-cua-toi/web/ocean.css` |
| Khởi chạy và thay đổi UI | `app-cua-toi/README.md`, `docs/kiem-tra-giao-dien-tabler.md` |

Tài liệu kinh tế chuyên biệt: `docs/retention_economic_spec.md`. Các tài liệu cũ mang tên nhánh demo-04/demo-05 hoặc mô tả Streamlit cần đọc như lịch sử; phần đường đi màn hình phải đối chiếu bản Tabler hiện tại. README gốc dự án còn dòng “chưa có logic ứng dụng”, đã lỗi thời so với mã hiện nay.

Nguồn thuật toán để đọc thêm:

- [CatBoost: bài báo thuật toán](https://arxiv.org/abs/1706.09516).
- [Tham số CatBoost](https://catboost.ai/docs/en/references/training-parameters/common).
- [CatBoost ShapValues](https://catboost.ai/docs/en/concepts/shap-values).
- [CatBoost feature importance](https://catboost.ai/docs/en/concepts/fstr).
- [SHAP TreeExplainer: phân biệt raw và probability](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html).

**Checklist khi dùng tài liệu để trình bày:** gọi đúng CatBoost; phân biệt nhãn với dự báo; ghi đúng validation; nói CLV là proxy; nói u/e là giả định; phân biệt giảm tương đối với điểm phần trăm; không coi SHAP là nhân quả; chỉ gọi ILP tối ưu khi bộ giải chứng nhận trong mô hình và sai số số học; không gọi lợi ích kỳ vọng là tiền thực thu; không nhầm duyệt/lưu với gửi ưu đãi.
