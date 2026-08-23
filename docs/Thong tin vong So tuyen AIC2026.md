# 🏆 HỘI THI THỬ THÁCH TRÍ TUỆ NHÂN TẠO TP. HỒ CHÍ MINH 2026 (AIC 2026)
## 📌 THÔNG TIN VÒNG SƠ TUYỂN

---

## 1. 🔍 CÁC DẠNG TRUY VẤN (QUERY TYPES)

Vòng sơ tuyển gồm **3 dạng truy vấn chính**:

```mermaid
graph LR
    A[Các dạng truy vấn AIC 2026] --> B["1. Textual KIS<br>(Tìm kiếm theo mô tả)"]
    A --> C["2. Q&A<br>(Hỏi - Đáp thị giác)"]
    A --> D["3. TRAKE<br>(Truy xuất & Căn chỉnh chuỗi sự kiện)"]
```

---

### 1.1. Dạng 1: Tìm kiếm chính xác theo văn bản (Textual KIS – Textual Known Item Search)
* **Mục tiêu:** Định vị đoạn video chứa sự kiện dựa trên mô tả ngôn ngữ tự nhiên.
* **Cách thực hiện:** Xác định chính xác đoạn video bằng cách trả về **1 khung hình bất kỳ** thuộc đoạn đó. Ở vòng sơ tuyển, nội dung đoạn mô tả được cung cấp sẵn và trọn vẹn.
* **Định dạng kết quả nộp:**
  $$\langle \text{video\_id} \rangle, \langle \text{frame\_id} \rangle$$
* **Ví dụ:**
  * *Truy vấn:* `"Tìm video về một diễn giả mặc áo đỏ phát biểu tại một cuộc họp báo ngoài trời, phía sau có nhiều cây xanh."`
  * *Kết quả nộp:* `video_abc(.mp4), 1500`

---

### 1.2. Dạng 2: Truy vấn dạng Hỏi – Đáp (Q&A / Visual Question Answering)
* **Mục tiêu:** Tìm kiếm sự kiện và trích xuất thông tin cụ thể từ video để trả lời câu hỏi.
* **Cách thực hiện:** Tìm chính xác khoảnh khắc liên quan trong video và đưa ra câu trả lời (bằng **tiếng Việt** hoặc **tiếng Anh**).
* **Định dạng kết quả nộp:**
  $$\langle \text{video\_id} \rangle, \langle \text{frame\_id} \rangle, \langle \text{answer} \rangle$$
* **Ví dụ:**
  * *Truy vấn:* `"Trong video về lễ trao giải thưởng âm nhạc, có bao nhiêu người lên sân khấu để nhận giải thưởng lớn nhất?"`
  * *Kết quả nộp:* `video_xyz(.mp4), 3450, "5"` *(hoặc `"Năm"`)*

---

### 1.3. Dạng 3: Truy xuất & Căn chỉnh sự kiện video theo thời gian (TRAKE – Temporal Retrieval and Alignment of Key Events)
* **Mục tiêu:** Nhiệm vụ phức hợp đòi hỏi độ chính xác cao trong việc hiểu video toàn diện (từ bối cảnh chung đến từng khoảnh khắc chi tiết), tìm kiếm video phù hợp từ kho dữ liệu lớn và xác định chính xác các khoảnh khắc ngữ nghĩa (*semantic keyframe*) của một chuỗi sự kiện có cấu trúc.
* **Gồm 2 giai đoạn thực thi:**
  1. **Giai đoạn 1 – Truy xuất (Retrieval):** Từ một thư viện video lớn, tìm ra **1 video duy nhất** chứa chuỗi sự kiện khớp nhất với truy vấn.
  2. **Giai đoạn 2 – Căn chỉnh (Alignment):** Đối với video đã truy xuất, xác định chính xác **1 khung hình ngữ nghĩa (*semantic keyframe*) duy nhất** cho mỗi giai đoạn của chuỗi sự kiện.

> [!NOTE]
> **"Khung hình ngữ nghĩa" (semantic keyframe)** trong truy vấn này là khoảnh khắc mang ý nghĩa về nội dung, khác với **"I-Frame"** là khung hình kỹ thuật trong các thuật toán nén video đã được cung cấp cho các đội thi.

* **Định dạng kết quả nộp:**
  $$\langle \text{video\_id} \rangle, \langle \text{frame\_id}_1 \rangle, \langle \text{frame\_id}_2 \rangle, \dots, \langle \text{frame\_id}_n \rangle$$
* **Ví dụ minh họa (Hành động "Nhảy cao" gồm chuỗi 4 khoảnh khắc):**
  * **Event 1 – Chạy đà (Approach):** Khoảnh khắc bàn chân đầu tiên chạm đất và bước qua khỏi vạch xuất phát.
  * **Event 2 – Giậm nhảy (Take-off):** Khoảnh khắc đầu tiên bàn chân của chân giậm nhảy rời hoàn toàn khỏi mặt đất.
  * **Event 3 – Bay qua xà (Clearance):** Khoảnh khắc phần hông của vận động viên ở vị trí cao nhất so với xà ngang.
  * **Event 4 – Tiếp đất (Landing):** Khoảnh khắc đầu tiên bất kỳ bộ phận nào của lưng (từ vai đến hông) bắt đầu chạm vào đệm.

---

## 2. 📊 PHƯƠNG PHÁP ĐÁNH GIÁ & CHẤM ĐIỂM

* Đối với mỗi truy vấn, đội thi được gửi **tối đa 100 câu trả lời**.
* Mỗi câu trả lời $r_i$ được chấm một **Điểm Tương Quan ($R\text{-Score}$)** trong thang đo $[0, 1]$ ($1$: hoàn toàn chính xác; $0$: không chính xác; giá trị trung gian như $0.7$: chính xác một phần).
* **Điểm Cuối Cùng ($Final\ Score$)** không chỉ dựa trên một câu trả lời duy nhất, mà là trung bình của những câu trả lời tốt nhất ở các mốc xếp hạng khác nhau (Top 1, 5, 20, 50, 100).

---

### 2.1. Điểm Tương Quan ($R\text{-Score}$)

#### 2.1.1. Truy vấn Textual KIS
* **Định dạng trả lời ($r_i$):** `<video_id>, <frame_id>`
* **Điều kiện:** Chính xác nếu khớp video ($v_i = GT_v$) và `frame_id` nằm trong khoảng đáp án đúng ($id_i \in [s, e]$).
  $$R\text{-Score}(r_i) = \mathbb{I}(v_i = GT_v \land id_i \in [s, e])$$
  *(Trong đó $\mathbb{I}(\cdot)$ là hàm chỉ thị, trả về 1 nếu điều kiện đúng và 0 nếu sai).*
* **Ví dụ:** Câu hỏi *"Tìm cảnh một người đang mở laptop trong kho video."* Đáp án BTC: `L01_V001`, khung hình $[500, 510]$:
  * `L01_V001, 505` $\to$ **Đúng!** $R\text{-Score} = 1$
  * `L01_V001, 600` $\to$ **Sai!** Khung hình không nằm trong khoảng cho phép $\to R\text{-Score} = 0$
  * `L02_V003, 505` $\to$ **Sai!** Sai video $\to R\text{-Score} = 0$

#### 2.1.2. Truy vấn Q&A (Visual Question Answering)
* **Định dạng trả lời ($r_i$):** `<video_id>, <frame_id>, <answer>`
* **Điều kiện:** Chính xác nếu khớp video ($v_i = GT_v$), `frame_id` nằm trong khoảng đáp án ($id_i \in [s, e]$), và câu trả lời khớp ngữ nghĩa ($a_i = GT_a$).
  $$R\text{-Score}(r_i) = \mathbb{I}(v_i = GT_v \land id_i \in [s, e] \land a_i = GT_a)$$
* **Ví dụ:** Câu hỏi *"Trong video quay cảnh bữa tiệc, người phụ nữ mặc váy đỏ đang cầm ly màu gì?"* Đáp án BTC: `L05_V005`, khung hình $[800, 900]$, answer: `"màu xanh"`:
  * `L05_V005, 888, màu xanh` $\to$ **Hoàn hảo!** $R\text{-Score} = 1$
  * `L05_V005, 888, màu trắng` $\to$ **Sai answer!** $R\text{-Score} = 0$
  * `L06_V007, 888, màu xanh` $\to$ **Sai video!** $R\text{-Score} = 0$

#### 2.1.3. Truy vấn TRAKE (Temporal-alignment)
* **Định dạng trả lời ($r_i$):** `<video_id>, <frame_id_1>, ..., <frame_id_n>`
* **Điều kiện tiên quyết:** Nếu `video_id` nộp không khớp với đáp án ($v_i \neq GT_v$), truy vấn nhận **0 điểm ngay lập tức**. Nếu đúng video, điểm được tính bằng tỉ lệ khung hình khớp với đáp án ($N$ là tổng số khoảnh khắc trong truy vấn):
  $$R\text{-Score}(r_i) = \begin{cases} \frac{1}{N}\sum_{j=1}^{N}\mathbb{I}(id_{i,j} \in [s_j, e_j]) & \text{nếu } v_i = GT_v \\ 0 & \text{nếu } v_i \neq GT_v \end{cases}$$
* *Lưu ý:* Mỗi khoảnh khắc thứ $j$ có đoạn khung hình đáp án $[s_j, e_j]$ thường rất ngắn (dưới 10 frame).
* **Ví dụ:** Câu hỏi *"Tìm 4 khoảnh khắc chính khi VĐV thực hiện cú nhảy: (1) giậm nhảy [95, 105], (2) bay qua xà [145, 155], (3) tiếp đất [195, 205], (4) đứng dậy [245, 255]."* Đáp án video: `L10_V010`.
  * Đội thi nộp: `L10_V010, 101, 156, 203, 251`
  * Đánh giá: Đúng video; Khớp khoảnh khắc 1 ($101 \in [95, 105]$), 3 ($203 \in [195, 205]$), 4 ($251 \in [245, 255]$); Sai khoảnh khắc 2 ($156 \notin [145, 155]$).
  * Kết quả: Khớp 3/4 khoảnh khắc $\implies R\text{-Score} = 3/4 = 0.75$.

---

### 2.2. Điểm Cuối Cùng (Final Score)

Với mỗi ngưỡng $k \in \{1, 5, 20, 50, 100\}$, hệ thống xác định **Top-k R-Score ($R@k$)** là điểm $R\text{-Score}$ cao nhất trong $k$ câu trả lời đầu tiên:

$$R@k = \max_{1 \le i \le k} \{ R\text{-Score}(r_i) \}$$

Điểm Cuối Cùng là trung bình cộng của 5 giá trị $R@k$:

$$Final\ Score = \frac{1}{5} \sum_{k \in \{1, 5, 20, 50, 100\}} R@k$$

* **Ví dụ:** Đội thi nộp 100 câu trả lời. Câu #1 có $R\text{-Score} = 0.5$; câu #3 có $R\text{-Score} = 0.8$ (cao nhất trong 100 câu); câu #15 có $R\text{-Score} = 0.6$; các câu còn lại thấp hơn:
  * $Top\ 1 = 0.5$ (câu trả lời đầu tiên)
  * $Top\ 5 = Top\ 20 = Top\ 50 = Top\ 100 = 0.8$ (câu số 3 cao nhất trong các ngưỡng từ 5 trở lên)
  * $\implies Final\ Score = \frac{0.5 + 0.8 + 0.8 + 0.8 + 0.8}{5} = \mathbf{0.74}$ điểm.

> [!TIP]
> **Chiến lược:** Cách tính điểm này khuyến khích đội thi không chỉ tìm ra câu trả lời đúng, mà còn phải **xếp nó ở những vị trí đầu tiên** trong danh sách gửi về!

---

## 3. 📦 THÔNG TIN DỮ LIỆU VÒNG SƠ TUYỂN – ĐỢT 1

Dữ liệu cung cấp cho các đội thi để làm quen với bài toán gồm các thành phần:

| Thành phần | Định dạng | Mô tả chi tiết |
| :--- | :--- | :--- |
| **🎬 Videos** | `.mp4` | Chứa video được cung cấp. |
| **🖼️ Keyframes** | `.jpg` | Chứa tất cả keyframe được trích xuất từ video, lưu trong thư mục theo tên video (ví dụ: `L01_V001/0000.jpg`). Tên file đánh số tăng dần; vị trí frame index tương ứng được ghi trong file metadata. |
| **📦 Objects** | `.json` | Liệt kê tất cả vật thể phát hiện được từ mô hình **Faster R-CNN** (pretrained trên *OpenImages V4*). Tên file JSON tương ứng tên file keyframe (ví dụ: `L01_V001/0000.json`). |
| **🧠 CLIP features** | `.npy` | CLIP features (trích xuất từ mô hình **`clip-ViT-B-32`**) của tất cả khung hình trong thư mục Keyframes. Lưu trong **1 file `.npy` duy nhất**, thứ tự vector tăng dần theo chỉ số keyframe. |
| **📄 Metadata** | `.json` | Thông tin metadata của video lấy từ YouTube. Tên file JSON tương ứng tên video (ví dụ: `L01_V001.json`). *(Lưu ý: Một số video có thể không có file metadata tương ứng).* |

### 🔗 Link tải dữ liệu:
👉 [Google Sheets - Link tải dữ liệu AIC 2026](https://docs.google.com/spreadsheets/d/1rfn1fieTThS_Ki3SIoJ6uXOx2AhMq7wGCak6W4jZyZM/edit?usp=sharing)

---

> [!IMPORTANT]
> **Lưu ý quan trọng:**
> 1. **Dữ liệu thi chính thức là Video**; các thành phần còn lại (*Keyframes, Objects, CLIP features, Metadata*) chỉ nhằm mục đích cung cấp thêm thông tin hoặc hỗ trợ xây dựng giải pháp mẫu.
> 2. Đây là dữ liệu **batch 1** (tương đương batch 1 của AIC 2025). Dữ liệu đầy đủ của vòng sơ tuyển AIC 2026 sẽ bao gồm thêm **batch 2**, dự kiến được thông báo sau.
