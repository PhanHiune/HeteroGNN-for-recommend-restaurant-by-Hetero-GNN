# 🗺️ HGT Food Map - Hệ thống Gợi ý Quán ăn Đa tiêu chí (Heterogeneous Graph Transformer & TOPSIS)

Ứng dụng Web Full-stack hoàn chỉnh với giao diện phong cách **Google Maps** để trải nghiệm và demo hệ thống gợi ý quán ăn đa tiêu chí theo thời gian thực (Real-time Multi-Criteria Recommender System) được hỗ trợ bởi mô hình **HGT (Heterogeneous Graph Transformer)** và thuật toán ra quyết định đa tiêu chí **Entropy - TOPSIS**.

---

## 🌟 Tính năng nổi bật

1. **Giao diện Google Maps toàn màn hình (Leaflet.js + OpenStreetMap):**
   - Bản đồ Philadelphia tương tác mượt mà, không cần API Key.
   - Marker Top 10 đề xuất nổi bật (đánh số thứ tự 1-10 kèm hiệu ứng pulse).
   - Tự động `flyTo` phóng to mượt và bung Popup thông tin chi tiết khi click vào thẻ quán ăn hoặc marker.
   - Hiển thị 300+ điểm nền quán ăn và lịch sử các quán người dùng đã từng ghé thăm.

2. **Bảng điều khiển nổi (Floating Sidebar UI/UX):**
   - **Giả lập đăng nhập User:** Dropdown chọn `user_id` nhanh, nút `🎲 Ngẫu nhiên User`, hiển thị avatar, số quán đã từng ăn và xem lịch sử ghé quán.
   - **Thanh tìm kiếm món ăn / loại quán:** Tìm theo từ khóa (*"Pizza", "Sushi", "Coffee", "Burgers", "Vietnamese", "Italian"...*) kèm các tag gợi ý nhanh 1-click.
   - **Tùy chỉnh trọng số 4 tiêu chí:**
     - ⚡ **Chế độ tự động (Shannon Entropy Weights):** Đo lường lượng thông tin và độ đa dạng của tập ứng viên để sinh trọng số tối ưu.
     - 🎛️ **Chế độ thủ công:** 4 thanh trượt tùy biến tỷ trọng cho 4 tiêu chí: **Đồ ăn (Food)**, **Dịch vụ (Service)**, **Giá cả (Price)**, **Không gian (Ambience)**.

3. **Pipeline suy luận mô hình HGTRecommender:**
   - **Candidate Filtering:** Loại trừ các quán ăn user đã tương tác trong lịch sử; lọc danh sách quán khớp từ khóa tìm kiếm (kèm cơ chế mở rộng tự động nếu số ứng viên quá ít).
   - **HGT Multi-Criteria Scoring:** Đưa embedding của user ($z_u$) và quán ăn ($z_i$) qua mạng `MultiCriteriaHead` (Linear 192 $\to$ 64 $\to$ 4, kích hoạt Tanh) để dự đoán điểm 4 tiêu chí chuẩn hóa về thang điểm $[1.0, 5.0]$.
   - **MCDM Ranking (TOPSIS):** Áp dụng trọng số tiêu chí, chuẩn hóa vector Euclidean, tính khoảng cách đến nghiệm lý tưởng (Ideal Best $A^+$ và Ideal Worst $A^-$) để tính độ tương đồng tương đối (Closeness Coefficient) và xếp hạng Top 10 quán xuất sắc nhất.

---

## 🏗️ Cấu trúc thư mục dự án

```text
result-heteroGNN/
├── backend/
│   ├── __init__.py
│   ├── app.py                # FastAPI server (RESTful APIs & phục vụ static files)
│   └── model_loader.py       # Engine suy luận HGT, Entropy & TOPSIS ranking
├── frontend/
│   ├── index.html            # Giao diện chính (Full-screen Leaflet & Floating Sidebar)
│   ├── style.css             # CSS Material / Google Maps phong cách hiện đại
│   └── app.js                # Logic tương tác bản đồ, gọi API, cập nhật trực quan
├── artifacts/                # Thư mục chứa mô hình & dữ liệu đầu vào
│   ├── hgt_best.pt           # Checkpoint mô hình HGT đã huấn luyện
│   ├── id_mappings.json      # Bảng ánh xạ ID (users, items, categories)
│   ├── businesses.json       # Metadata 2,563 quán ăn Philadelphia (tọa độ, sao, danh mục)
│   └── user_history.json     # Lịch sử đánh giá của 3,687 users
├── requirements.txt          # Các thư viện phụ thuộc Python
├── run.py                    # Script khởi chạy ứng dụng 1-click
└── README.md                 # Hướng dẫn chi tiết
```

---

## 🚀 Hướng dẫn cài đặt và Chạy Demo

### Bước 1: Cài đặt môi trường Python
Yêu cầu Python $\ge 3.8$. Cài đặt các gói thư viện cần thiết:
```bash
pip install -r requirements.txt
```
*(Các thư viện chính gồm: `fastapi`, `uvicorn`, `numpy`, `pandas`, `pydantic`).*

### Bước 2: Kiểm tra dữ liệu và Checkpoint
Hệ thống đã tự động liên kết các tệp cần thiết vào thư mục `./artifacts/`:
- `hgt_best.pt`: Checkpoint PyTorch chứa `model_state_dict` và `config`.
- `id_mappings.json`: Ánh xạ `user_ids`, `item_ids`, `category_list`.
- `businesses.json`: Danh sách quán ăn có tọa độ `[latitude, longitude]` tại Philadelphia.

> **Lưu ý Fallback:** Nếu chạy trên máy mới và thiếu bất kỳ file nào, `backend/model_loader.py` đã tích hợp sẵn cơ chế fallback thông minh: tự động tìm file ở thư mục gốc hoặc tự động sinh tọa độ hợp lý quanh trung tâm Philadelphia `[39.9526, -75.1652]` để bản đồ luôn hoạt động trơn tru.

### Bước 3: Khởi chạy máy chủ Web
Chỉ cần chạy lệnh sau:
```bash
python run.py
```
Hoặc dùng trực tiếp `uvicorn`:
```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Sau khi server khởi động, ứng dụng sẽ tự động mở trình duyệt tại địa chỉ:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 🧭 Hướng dẫn trải nghiệm trên Giao diện

1. **Chọn hoặc đổi Người dùng:**
   - Tại mục **"Người dùng (Giả lập)"**, bạn có thể bấm nút **"🎲 Ngẫu nhiên"** để hệ thống đổi ngẫu nhiên sang một người dùng có lịch sử đánh giá phong phú.
   - Bấm **"Xem lịch sử đánh giá"** để xem danh sách các quán ăn và số sao người dùng này từng trải nghiệm.
2. **Tìm kiếm theo Khẩu vị & Món ăn:**
   - Nhập từ khóa món ăn bạn thèm vào ô tìm kiếm: ví dụ *"Pizza"*, *"Sushi"*, *"Coffee"*, *"Vietnamese"*, *"Burgers"*, *"Mexican"*... hoặc click vào các thẻ gợi ý nhanh.
   - Nhấn `Enter` hoặc bấm nút **"Gợi ý Top 10 Quán ăn"**.
3. **Thử nghiệm Trọng số Đa tiêu chí:**
   - **Mặc định:** Hệ thống bật **Entropy tự động**, tự động đánh giá độ biến thiên thông tin của từng tiêu chí để tạo bộ trọng số khách quan.
   - **Tùy biến:** Tắt công tắc Entropy, bạn sẽ thấy 4 thanh trượt cho *Food*, *Service*, *Price*, *Ambience*. Hãy thử kéo tăng vọt 🍔 **Food (80%)** hoặc ✨ **Ambience (80%)** để quan sát danh sách quán ăn và thứ hạng TOPSIS thay đổi theo sở thích cá nhân.
4. **Khám phá trên Bản đồ:**
   - Click vào bất kỳ thẻ quán ăn nào trong danh sách Top 10 bên trái $\to$ Bản đồ sẽ thực hiện hiệu ứng `flyTo` mượt mà đến đúng vị trí quán và mở Popup thông tin chi tiết.
   - Click vào các Marker số 1-10 trên bản đồ $\to$ Thẻ quán ăn tương ứng ở danh sách bên trái sẽ tự động được cuộn đến và làm sáng.

---

## 📡 Chi tiết các API Endpoints (Backend)

| Method | Endpoint | Mô tả |
| :--- | :--- | :--- |
| `GET` | `/api/config` | Lấy thông tin cấu hình mô hình HGT và trạng thái hệ thống |
| `GET` | `/api/users` | Lấy danh sách mẫu người dùng để đưa vào dropdown giả lập |
| `GET` | `/api/users/random` | Lấy ngẫu nhiên 1 người dùng kèm danh sách lịch sử đánh giá |
| `GET` | `/api/user/{user_id}/history` | Xem chi tiết các quán ăn mà một người dùng đã từng ghé thăm |
| `GET` | `/api/businesses` | Danh sách 300+ quán ăn mẫu để vẽ các điểm nền trên bản đồ |
| `POST` | `/api/recommend` | API cốt lõi: Lọc ứng viên $\to$ HGT Scoring $\to$ TOPSIS Ranking |
