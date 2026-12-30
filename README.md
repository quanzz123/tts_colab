# tts_prj

Dự án Text-to-Speech (TTS) hỗ trợ phát triển trên máy local và chạy suy luận / huấn luyện trên GPU Google Colab.

---

## 1. Cấu trúc thư mục

```text
tts_prj/
├── api/                    # Lớp phục vụ qua HTTP / Web UI (FastAPI / Gradio)
│   └── server.py
├── configs/                # File cấu hình hệ thống (YAML)
│   └── default.yaml
├── data/                   # Dữ liệu huấn luyện & đánh giá
│   ├── raw/                # Audio & transcript gốc
│   └── processed/          # Dữ liệu đã tiền xử lý
├── scripts/                # Các script CLI tiện ích
│   ├── prepare_data.py     # Chuẩn bị dataset
│   └── eval.py             # Đánh giá chất lượng (RTF, WER/CER)
├── src/                    # Mã nguồn lõi
│   ├── frontend/           # Tiền xử lý văn bản (chuẩn hóa, tách câu, G2P)
│   │   ├── normalizer.py
│   │   └── chunker.py
│   ├── models/             # Wrapper load model & inference engine
│   │   └── tts_engine.py
│   ├── audio/              # Hậu xử lý audio (cắt khoảng lặng, chuẩn hóa âm lượng, ghép đoạn)
│   │   └── processor.py
│   └── training/           # Pipeline train / fine-tune
│       └── trainer.py
├── tests/                  # Unit tests
│   └── test_frontend.py
├── infer.py                # Script chạy thử nghiệm nhanh (MMS-TTS tiếng Việt)
├── requirements.txt        # Danh sách thư viện Python
└── .gitignore
```

---

## 2. Cài đặt & Chạy thử nghiệm nhanh

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy inference
Mặc định `infer.py` sử dụng mô hình `facebook/mms-tts-vie`, tự động chọn `cuda` nếu có GPU (hoặc `cpu` nếu không có GPU), và lưu kết quả vào `outputs/output.wav`. Nếu file trùng tên đã tồn tại, hệ thống tự động tăng hậu tố (`output_1.wav`, `output_2.wav`, ...).

```bash
# Chạy với văn bản mặc định
python3 infer.py

# Tùy chỉnh văn bản và đường dẫn output
python3 infer.py --text "Hôm nay trời đẹp quá." --output outputs/demo.wav

# Ép chạy trên CPU hoặc GPU
python3 infer.py --device cpu
```

---

## 3. Làm việc với Google Colab

### Cách 1: Đồng bộ qua GitHub (khuyên dùng)
Trên máy local:
```bash
git add .
git commit -m "Update code"
git push
```

Trên terminal Google Colab (qua SSH):
```bash
cd /content
git clone https://github.com/quanzz123/tts_colab.git
cd tts_colab
pip install -q -r requirements.txt
python3 infer.py
```
*(Những lần sau chỉ cần vào `/content/tts_colab` và chạy `git pull`).*

### Cách 2: Đồng bộ trực tiếp bằng `rsync` (khi chưa muốn commit)
Thay `<host>` và `<port>` theo tunnel SSH đang chạy trên Colab:
```bash
rsync -avz -e "ssh -p <port>" --exclude '.git' --exclude '__pycache__' --exclude 'outputs' \
  /home/quan/Workspaces/AI-ML/tts_prj root@<host>:/content/
```

Tải file `.wav` kết quả về máy local:
```bash
mkdir -p outputs
scp -P <port> root@<host>:/content/tts_colab/outputs/output.wav ./outputs/
```

---

## 4. Lộ trình phát triển
- [ ] **Text Frontend (`src/frontend/`)**: Chuẩn hóa số, ngày tháng, đơn vị, từ viết tắt tiếng Việt và tách câu theo ngữ nghĩa.
- [ ] **TTS Engine (`src/models/`)**: Giữ model trong RAM/VRAM để phục vụ nhiều request, hỗ trợ thêm các mô hình khác (F5-TTS, XTTS-v2, ...).
- [ ] **Audio Post-processing (`src/audio/`)**: Trim silence, loudness normalization, ghép nối audio dài mượt mà.
- [ ] **API / UI (`api/server.py`)**: Dựng FastAPI / Gradio server để gọi inference từ bên ngoài.
- [ ] **Evaluation (`scripts/eval.py`)**: Đo tốc độ (RTF) và độ chính xác phát âm (WER/CER).
