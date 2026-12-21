# Hướng dẫn chạy Tourism Review AI (Windows)

Web phân tích review du lịch (khách sạn, điểm tham quan, tour; tiếng Việt và tiếng Anh, kèm ảnh) là Positive, Neutral hay Negative. AI chạy ngay trên máy bạn, không cần API key.

## Bước 1: Cài Docker Desktop (chỉ làm một lần)

1. Tải Docker Desktop tại https://www.docker.com/products/docker-desktop/ và cài đặt.
2. Nếu Docker yêu cầu cài WSL hoặc khởi động lại máy, làm theo hướng dẫn của Docker.
3. Mở **Docker Desktop**, chờ góc dưới bên trái hiện **Engine running** (màu xanh).

## Bước 2: Giải nén

1. Bấm chuột phải vào file `tourism-review-ai.zip` và chọn **Extract All...**, rồi bấm **Extract**.
2. Mở thư mục vừa giải nén, đi vào trong cho tới khi thấy các file `compose.yaml`, `Dockerfile`, `app.py`.

## Bước 3: Mở PowerShell đúng thư mục

1. Trong thư mục có file `compose.yaml`, bấm vào thanh địa chỉ ở trên cùng của File Explorer.
2. Xóa chữ trong đó, gõ `powershell` rồi bấm Enter.
3. Cửa sổ PowerShell mở ra, đã ở đúng thư mục.

## Bước 4: Chạy web

Gõ lệnh sau vào PowerShell rồi bấm Enter:

```
docker compose up --build
```

- Lần đầu sẽ mất khoảng **5 đến 10 phút**, vì máy phải tải thư viện và 3 model AI (cần internet, khoảng 2 GB dung lượng ổ đĩa).
- Chờ tới khi thấy dòng `You can now view your Streamlit app in your browser.`
- **Không tắt** cửa sổ PowerShell này trong lúc dùng web.

## Bước 5: Vào web

1. Mở trình duyệt, vào **http://localhost:8002**
2. Gõ review vào ô **Review text** (tiếng Việt hoặc tiếng Anh), ví dụ: `Biển đẹp, khách sạn sạch sẽ!`
3. Nếu muốn, bấm **Browse files** để thêm ảnh chuyến đi (JPG, PNG, WEBP).
4. Bấm **Analyze review** để xem kết quả.

## (Không bắt buộc) Bật AI Claude cho chính xác hơn

Mặc định web dùng các model chạy trên máy (miễn phí, không cần mạng). Muốn dùng Claude (hiểu tiếng Việt, mỉa mai, đọc chữ trong ảnh tốt hơn nhiều, nhưng tốn phí theo lượt):

1. Tạo API key tại https://console.anthropic.com (mục **API Keys**).
2. Trong thư mục có `compose.yaml`, tạo file tên `.env` với một dòng: `ANTHROPIC_API_KEY=` rồi dán key ngay sau dấu `=`.
3. Chạy lại `docker compose up --build`, rồi chọn **Claude (online, most accurate)** trên web.

Không gửi file `.env` cho ai, vì key đó tính tiền vào tài khoản của bạn.

## Tắt web

1. Trong cửa sổ PowerShell, bấm `Ctrl + C`.
2. Gõ lệnh sau rồi bấm Enter:

```
docker compose down
```

Lần sau muốn chạy lại, làm lại Bước 3 và Bước 4. Lần này chỉ mất vài giây vì không phải tải lại.

## Gặp lỗi?

| Lỗi | Cách sửa |
|---|---|
| `no configuration file provided: not found` | PowerShell đang ở sai thư mục. Làm lại Bước 3, đúng thư mục có `compose.yaml`. |
| `docker` không được nhận ra, hoặc báo lỗi kết nối Docker | Docker Desktop chưa chạy. Mở Docker Desktop, chờ **Engine running** rồi chạy lại lệnh. |
| `port is already allocated` | Cổng 8002 đang bị chương trình khác dùng. Mở `compose.yaml`, đổi `8002` thành số khác (ví dụ `8005`), rồi vào `http://localhost:8005`. |
| Trang web không mở được | Chờ tới khi PowerShell hiện `You can now view your Streamlit app`, rồi tải lại trang. |
